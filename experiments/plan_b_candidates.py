"""Lock Plan B improved candidates on validation and export blind test predictions."""

import argparse
import json
import os
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from threadpoolctl import threadpool_limits

from experiments.tfidf_feature_ablation import _verify_variant_vocabulary, fit_tfidf_variant
from export_tfidf import read_test_texts
from minilm_features import DIMENSION, encode_inputs
from prepare_data import BUDGETS, CACHE_DIR, DATA_DIR, MODEL, REVISION, ROOT, SAMPLE_SEEDS, sha256
from run_minilm import EMBEDDINGS, VALIDATION_FILES, conditions_at, protocol, read_json, training_ids_at
from run_validation import BATCH_SIZE, THREADS, cpu_model, input_rows, write_json
from validation_models import C_GRID, LR_OPTIONS, TFIDF_OPTIONS, fit_lr_candidate, fit_lr_grid, fit_tfidf
from verify_tfidf import KEYS, check_grid, close, keyed_records, reference_data, require, scores_from_predictions


CAP = 192
METHODS = ("tfidf_sublinear", "tfidf_minilm_l6")
SUBLINEAR_TFIDF_OPTIONS = {**TFIDF_OPTIONS, "sublinear_tf": True}
CONDITIONS = conditions_at(CAP)
CONDITION_SET = set(CONDITIONS)
LR_CONFIG = {**LR_OPTIONS, "C_grid": list(C_GRID)}


def _dirs_for(method):
    return (
        ROOT / "outputs" / f"{method}_validation",
        ROOT / "outputs" / f"{method}_test_predictions",
    )


def _run_config(method, split):
    return {
        "method": method,
        "split": split,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "cpu": cpu_model(),
        "cpu_threads": THREADS,
        "batch_size": BATCH_SIZE,
        "versions": {
            name: version(name)
            for name in ("numpy", "scipy", "pandas", "scikit-learn", "torch", "transformers", "tokenizers")
        },
    }


def _group_conditions(path, split, method):
    frame = pd.read_csv(path, float_precision="round_trip")
    require(frame["method"].eq(method).all() and frame["split"].eq(split).all(),
            f"Unexpected method or split in {path.name}.")
    groups = {key: rows for key, rows in frame.groupby(KEYS, dropna=False)}
    require(set(groups) == CONDITION_SET, f"Unexpected condition coverage in {path.name}.")
    return groups


def _minilm_train_val_vectors(members, pool, validation, cache_dir, offline):
    train_ids = training_ids_at(members, CAP)
    texts = pd.concat([pool.loc[train_ids, "text_192"], validation["text_192"]], verify_integrity=True)
    vectors, encoding = encode_inputs(
        texts,
        cap=CAP,
        cache_dir=cache_dir,
        model_cache=CACHE_DIR / "huggingface",
        batch_size=BATCH_SIZE,
        offline=offline,
    )
    return pd.DataFrame(vectors, index=texts.index), encoding


def _combine_features(dense_df, ids, lex_matrix):
    dense = csr_matrix(dense_df.loc[ids].to_numpy())
    return hstack([dense, lex_matrix], format="csr")


def validate_method(method, stage, data_dir, cache_dir, offline):
    require(method in METHODS, f"Unknown Plan B method: {method}")
    locked_protocol = protocol(data_dir)
    members, pool, validation = reference_data(data_dir)
    pool_text = pool.rename(columns={"text_192": "text"})
    valid_text = validation.rename(columns={"text_192": "text"})

    report = {"config": _run_config(method, "validation"), "conditions": []}
    if method == "tfidf_minilm_l6":
        vectors_df, encoding = _minilm_train_val_vectors(members, pool, validation, cache_dir, offline)
        report["encoding_by_cap"] = {str(CAP): encoding}
    else:
        vectors_df = None

    training_rows, predictions, metrics, choices = [], [], [], []
    for seed, budget, cap in CONDITIONS:
        condition = {"seed": seed, "budget": budget, "cap": cap}
        train = pool_text.loc[members[seed, budget]]
        if method == "tfidf_sublinear":
            _, x_train, x_val, feat_audit = fit_tfidf_variant(train, valid_text, SUBLINEAR_TFIDF_OPTIONS)
        else:
            _, lex_train, lex_val, feat_audit = fit_tfidf(train, valid_text)
            start = perf_counter()
            x_train = _combine_features(vectors_df, train.index, lex_train)
            x_val = _combine_features(vectors_df, validation.index, lex_val)
            feat_audit["hstack_seconds"] = perf_counter() - start
            feat_audit["combined_dimension"] = int(x_train.shape[1])

        prediction, grid = fit_lr_grid(x_train, train["label"], x_val, validation["label"])
        best_c = grid["selected_C"]
        macro_f1 = grid["validation_macro_f1"]

        training_rows.append(input_rows(train, "train_pool", method, **condition))
        rows = input_rows(valid_text, "validation", method, **condition)
        predictions.append(rows.assign(y_true=validation["label"].to_numpy(), y_pred=prediction))
        metrics.append({
            "method": method, "split": "validation", **condition,
            "n_train": len(train), "n_validation": len(validation),
            "vocabulary_size": feat_audit["vocabulary_size"],
            "best_C": best_c, "macro_f1": macro_f1, "accuracy": grid["validation_accuracy"],
            "tfidf_seconds": feat_audit["tfidf_fit_transform_seconds"],
            "lr_grid_seconds": grid["lr_grid_fit_seconds"],
        })
        choices.append({**condition, "best_C": best_c})
        report["conditions"].append({**condition, "features": feat_audit, "logistic_regression": grid})
        print(f"[validate:{method}] {budget:3d}%, seed {seed}: C={best_c:g}, "
              f"validation Macro-F1={macro_f1:.6f}", flush=True)

    pd.concat(training_rows).to_csv(stage / "train_inputs.csv", index=False, lineterminator="\n")
    pd.concat(predictions).to_csv(stage / "predictions.csv", index=False, lineterminator="\n")
    pd.DataFrame(metrics).to_csv(stage / "conditions.csv", index=False, lineterminator="\n")
    report["config"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(stage / "run.json", report)
    write_json(stage / "lock.json", {
        "method": method,
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        **locked_protocol,
        "cap": CAP,
        "tfidf_config": SUBLINEAR_TFIDF_OPTIONS if method == "tfidf_sublinear" else TFIDF_OPTIONS,
        "selection_rule": "Highest validation Macro-F1, smallest C on an exact tie",
        "selection": choices,
        "artifacts_sha256": {name: sha256(stage / name) for name in VALIDATION_FILES},
    })
    write_json(stage / "audit.json", verify_validation(method, stage, data_dir))


def verify_validation(method, directory, data_dir=DATA_DIR):
    require(method in METHODS, f"Unknown Plan B method: {method}")
    directory, data_dir = Path(directory), Path(data_dir)
    locked_protocol = protocol(data_dir)
    lock = read_json(directory / "lock.json")
    require(lock["method"] == method and lock["cap"] == CAP
            and all(lock[k] == v for k, v in locked_protocol.items()),
            "Plan B validation lock differs from the shared protocol.")
    expected_tfidf = SUBLINEAR_TFIDF_OPTIONS if method == "tfidf_sublinear" else TFIDF_OPTIONS
    require(lock["tfidf_config"] == json.loads(json.dumps(expected_tfidf)),
            "Locked TF-IDF settings differ.")
    require(lock["artifacts_sha256"] == {name: sha256(directory / name) for name in VALIDATION_FILES},
            "Validation artifacts differ from the lock.")

    members, pool, validation = reference_data(data_dir)
    training = _group_conditions(directory / "train_inputs.csv", "train_pool", method)
    predictions = _group_conditions(directory / "predictions.csv", "validation", method)
    metrics = _group_conditions(directory / "conditions.csv", "validation", method)
    report = read_json(directory / "run.json")
    choices = keyed_records(lock["selection"], CONDITION_SET)
    runs = keyed_records(report["conditions"], CONDITION_SET)

    if method == "tfidf_minilm_l6":
        encoding = report["encoding_by_cap"][str(CAP)]
        expected_posts = len(training_ids_at(members, CAP)) + len(validation)
        require((encoding["cap"], encoding["model"], encoding["revision"], encoding["embedding_dim"])
                == (CAP, MODEL, REVISION, DIMENSION), "Incorrect MiniLM encoding settings.")
        require(encoding["posts_requested"] == expected_posts
                == encoding["cache_hits"] + encoding["posts_encoded"]
                == sum(row["posts_used"] for row in encoding["original_encoding_passes"]),
                "Incorrect MiniLM encoding coverage.")

    # Cross-check tfidf_sublinear against Step 2 ablation CSV on shared budgets (10, 25, 100) and original C grid.
    ablation_lookup = None
    ablation_grid = ROOT / "outputs" / "tfidf_feature_ablation" / "grid_results.csv"
    if method == "tfidf_sublinear" and ablation_grid.is_file():
        df_ab = pd.read_csv(ablation_grid, float_precision="round_trip")
        df_ab = df_ab[(df_ab["variant"] == "sublinear_tf") & (df_ab["in_original_grid"])]
        ablation_lookup = {
            (int(r["seed"]), int(r["budget"]), int(r["cap"]), float(r["C"])): r
            for _, r in df_ab.iterrows()
        }

    for key in CONDITIONS:
        seed, budget, cap = key
        train = pool.loc[members[seed, budget]]
        saved = training[key].set_index("post_id", verify_integrity=True).sort_index()
        require(saved["text_sha256"].equals(train["hash_192"]),
                f"Incorrect training IDs or text hashes at {key}.")
        _verify_variant_vocabulary(runs[key]["features"], train, expected_tfidf, cap, len(validation))
        f1, accuracy = scores_from_predictions(predictions[key], validation, cap)
        grid = runs[key]["logistic_regression"]
        best_c = check_grid(grid, f1, accuracy)
        require(len(metrics[key]) == 1, f"Duplicate metric rows at {key}.")
        row = metrics[key].iloc[0]
        require((row["best_C"], row["n_train"], row["n_validation"], row["vocabulary_size"])
                == (best_c, len(train), len(validation), runs[key]["features"]["vocabulary_size"])
                and choices[key]["best_C"] == best_c,
                f"Incorrect selection or counts at {key}.")
        close(row["macro_f1"], f1, f"Macro-F1 differs at {key}.")
        close(row["accuracy"], accuracy, f"Accuracy differs at {key}.")
        close(row["tfidf_seconds"], runs[key]["features"]["tfidf_fit_transform_seconds"],
              f"TF-IDF timing differs at {key}.")
        close(row["lr_grid_seconds"], grid["lr_grid_fit_seconds"], f"LR timing differs at {key}.")

        if ablation_lookup is not None and budget in (10, 25, 100):
            for cand in grid["grid"]:
                ab_row = ablation_lookup[(seed, budget, cap, float(cand["C"]))]
                close(cand["validation_macro_f1"], float(ab_row["validation_macro_f1"]),
                      f"Mismatch vs Step-2 ablation at {key}, C={cand['C']}.")
                close(cand["validation_accuracy"], float(ab_row["validation_accuracy"]),
                      f"Accuracy mismatch vs Step-2 ablation at {key}, C={cand['C']}.")

    return {
        "method": method, "split": "validation", "cap": CAP,
        "conditions_verified": len(CONDITIONS), "selected_C_verified": len(choices),
        "predictions_verified": sum(map(len, predictions.values())),
        "training_memberships_verified": sum(map(len, training.values())),
        "training_only_vocabularies_and_idfs_verified": len(CONDITIONS),
        "target_macro_f1": lock["target_macro_f1"],
    }


def verify_export(method, output, validation_dir, data_dir=DATA_DIR):
    require(method in METHODS, f"Unknown Plan B method: {method}")
    output, validation_dir, data_dir = Path(output), Path(validation_dir), Path(data_dir)
    report = read_json(output / "run.json")
    lock_path = validation_dir / "lock.json"
    require(report["validation_lock_sha256"] == sha256(lock_path),
            "Validation lock differs from the one used for export.")
    lock = read_json(lock_path)
    require(datetime.fromisoformat(report["config"]["started_utc"]) >= datetime.fromisoformat(lock["locked_utc"]),
            "Inference began before validation selection was locked.")
    summary_path = data_dir / "summary.json"
    require(sha256(summary_path) == lock["data_summary_sha256"],
            "The prepared data differs from the locked protocol.")
    summary = read_json(summary_path)
    require(sha256(data_dir / "splits.csv") == summary["sha256"]["splits.csv"],
            "Held-out split manifest failed its checksum.")
    texts = read_test_texts(data_dir, summary)
    pred_path = output / "predictions.csv"
    require(sha256(pred_path) == report["predictions_sha256"],
            "Held-out prediction checksum mismatch.")
    frame = pd.read_csv(pred_path)
    require(set(frame) == {"post_id", "method", "split", *KEYS, "text_sha256", "y_pred"},
            "Unexpected held-out prediction columns.")
    require((frame["method"].eq(method) & frame["split"].eq("test") & frame["y_pred"].isin(range(20))).all(),
            "Incorrect method, split or class in held-out predictions.")
    groups = frame.groupby(KEYS, dropna=False)
    require(set(groups.groups) == CONDITION_SET and len(frame) == report["prediction_count"],
            "Missing or extra held-out conditions or rows.")
    for (_, _, cap), rows in groups:
        rows = rows.set_index("post_id", verify_integrity=True).sort_index()
        require(rows["text_sha256"].equals(texts[f"hash_{cap}"]),
                "Held-out IDs or text hashes differ from the published prefixes.")
    return {
        "method": method, "conditions_verified": groups.ngroups,
        "test_posts_per_condition": len(texts), "predictions_verified": len(frame),
        "validation_lock_sha256": report["validation_lock_sha256"],
        "predictions_sha256": report["predictions_sha256"],
    }


def export_method(method, stage, validation_dir, data_dir, cache_dir, offline):
    require(method in METHODS, f"Unknown Plan B method: {method}")
    validation_audit = verify_validation(method, validation_dir, data_dir)
    config = _run_config(method, "test")
    lock_path = validation_dir / "lock.json"
    lock = read_json(lock_path)
    val_report = read_json(validation_dir / "run.json")
    recorded = keyed_records(val_report["conditions"], CONDITION_SET)
    choices = keyed_records(lock["selection"], CONDITION_SET)
    val_preds = _group_conditions(validation_dir / "predictions.csv", "validation", method)
    members, pool, validation = reference_data(data_dir)
    pool_text = pool.rename(columns={"text_192": "text"})
    valid_text = validation.rename(columns={"text_192": "text"})

    replay_encoding = {}
    if method == "tfidf_minilm_l6":
        val_vectors_df, enc = _minilm_train_val_vectors(members, pool, validation, cache_dir, offline)
        replay_encoding[str(CAP)] = enc
        val_dense = val_vectors_df.loc[validation.index].to_numpy()
    else:
        val_vectors_df = None
        val_dense = None

    models, refits = {}, {}
    for key in CONDITIONS:
        seed, budget, cap = key
        train = pool_text.loc[members[seed, budget]]
        strength = choices[key]["best_C"]
        if method == "tfidf_sublinear":
            vectorizer, x_train, x_val, feat_audit = fit_tfidf_variant(train, valid_text, SUBLINEAR_TFIDF_OPTIONS)
        else:
            vectorizer, lex_train, lex_val, feat_audit = fit_tfidf(train, valid_text)
            x_train = _combine_features(val_vectors_df, train.index, lex_train)
            x_val = hstack([csr_matrix(val_dense), lex_val], format="csr")

        for field in ("fit_post_ids_sha256", "vocabulary_sha256", "idf_sha256"):
            require(feat_audit[field] == recorded[key]["features"][field],
                    f"Locked training audit mismatch for {field} at {key}.")
        require(strength == recorded[key]["logistic_regression"]["selected_C"],
                f"Refit parameter differs from validation selection at {key}.")

        classifier, fit_seconds = fit_lr_candidate(x_train, train["label"], strength)
        expected = val_preds[key].set_index("post_id", verify_integrity=True).loc[validation.index, "y_pred"]
        predicted_val = classifier.predict(x_val)
        require(np.array_equal(predicted_val, expected.to_numpy()),
                f"Validation predictions could not be replayed at {key}.")

        models[key] = (vectorizer, classifier)
        refits[key] = {
            **dict(zip(KEYS, key)), "best_C": strength, "validation_replay_count": len(predicted_val),
            "fit_post_ids_sha256": feat_audit["fit_post_ids_sha256"],
            "vocabulary_sha256": feat_audit["vocabulary_sha256"],
            "idf_sha256": feat_audit["idf_sha256"],
            "vocabulary_size": feat_audit["vocabulary_size"],
            "refit_lr_seconds": fit_seconds,
            "refit_train_tfidf_seconds": feat_audit["train_fit_transform_seconds"],
            "validation_transform_seconds": feat_audit["validation_transform_seconds"],
        }

    # Only open held-out bodies after all 15 models reproduce their locked validation predictions.
    texts = read_test_texts(data_dir, read_json(data_dir / "summary.json"))
    test_encoding = {}
    if method == "tfidf_minilm_l6":
        print(f"Preparing {len(texts):,} held-out MiniLM L6 vectors at {CAP} tokens", flush=True)
        test_vectors, enc = encode_inputs(
            texts["text_192"],
            cap=CAP,
            cache_dir=cache_dir,
            model_cache=CACHE_DIR / "huggingface",
            batch_size=BATCH_SIZE,
            offline=offline,
        )
        test_encoding[str(CAP)] = enc
        test_dense = csr_matrix(test_vectors)
        print(f"Held-out encoding at {CAP} tokens: {enc['posts_encoded']} new, "
              f"{enc['cache_hits']} cached", flush=True)
    else:
        test_dense = None

    pred_path = stage / "predictions.csv"
    records = []
    with pred_path.open("w", newline="", encoding="utf-8") as stream:
        for key in CONDITIONS:
            seed, budget, cap = key
            vectorizer, classifier = models[key]
            start = perf_counter()
            lex_test = vectorizer.transform(texts["text_192"])
            if method == "tfidf_minilm_l6":
                x_test = hstack([test_dense, lex_test], format="csr")
            else:
                x_test = lex_test
            transform_seconds = perf_counter() - start
            start = perf_counter()
            predicted = classifier.predict(x_test)
            predict_seconds = perf_counter() - start
            rows = pd.DataFrame({
                "post_id": texts.index, "method": method, "split": "test",
                "budget": budget, "seed": seed, "cap": cap,
                "text_sha256": texts["hash_192"].to_numpy(), "y_pred": predicted,
            })
            rows.to_csv(stream, header=not records, index=False, lineterminator="\n")
            records.append({
                **refits[key],
                "test_transform_seconds": transform_seconds,
                "test_predict_seconds": predict_seconds,
            })

    config["finished_utc"] = datetime.now(timezone.utc).isoformat()
    report = {
        "config": config,
        "method": method,
        "split": "test",
        "validation_lock_sha256": sha256(lock_path),
        "target_macro_f1": lock["target_macro_f1"],
        "validation_audit": validation_audit,
        "validation_replay_encoding_by_cap": replay_encoding,
        "test_encoding_by_cap": test_encoding,
        "test_posts_per_condition": len(texts),
        "prediction_count": len(texts) * len(records),
        "predictions_sha256": sha256(pred_path),
        "conditions": records,
    }
    write_json(stage / "run.json", report)
    write_json(stage / "audit.json", verify_export(method, stage, validation_dir, data_dir))


def _atomic_run(output, worker):
    if output.exists():
        raise SystemExit(f"Results already exist at {output}. Remove or choose another run.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / output.name
        stage.mkdir()
        worker(stage)
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run-all", "verify-all"))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--embedding-cache", type=Path, default=EMBEDDINGS)
    parser.add_argument("--offline", action="store_true", help="Load only cached MiniLM files.")
    args = parser.parse_args()

    if args.action == "verify-all":
        summary = {}
        for method in METHODS:
            val_dir, test_dir = _dirs_for(method)
            summary[f"{method}_validation"] = verify_validation(method, val_dir, args.data_dir)
            summary[f"{method}_test"] = verify_export(method, test_dir, val_dir, args.data_dir)
        print(json.dumps(summary, indent=2))
        return

    import torch

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=THREADS):
        for method in METHODS:
            val_dir, test_dir = _dirs_for(method)
            _atomic_run(
                val_dir,
                lambda stage, m=method: validate_method(m, stage, args.data_dir, args.embedding_cache, args.offline),
            )
            _atomic_run(
                test_dir,
                lambda stage, m=method, vd=val_dir: export_method(
                    m, stage, vd, args.data_dir, args.embedding_cache, args.offline
                ),
            )
    print("Completed and verified all Plan B validation locks and blind test exports.", flush=True)


if __name__ == "__main__":
    main()
