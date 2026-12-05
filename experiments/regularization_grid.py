"""Compare TF-IDF and MiniLM L6 across an extended regularization C grid at 10% and 100% budgets."""

import argparse
import json
import os
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from minilm_features import DIMENSION, encode_inputs
from prepare_data import CACHE_DIR, DATA_DIR, MODEL, REVISION, ROOT, SAMPLE_SEEDS, sha256
from run_minilm import EMBEDDINGS, TFIDF_LOCK, conditions_at, protocol, read_json, training_ids_at
from run_validation import BATCH_SIZE, THREADS, cpu_model, input_rows, write_json
from validation_models import C_GRID, LR_OPTIONS, TFIDF_OPTIONS, fit_lr_candidate, tfidf_features
from verify_tfidf import (
    LABELS, check_grid, close, keyed_records, reference_data, require, scores_from_predictions,
    vocabulary_check,
)


METHODS = ("tfidf", "minilm")
BUDGETS = (10, 100)
CAP = 192
ORIGINAL_C_GRID = tuple(C_GRID)
EXTENDED_C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
CONDITIONS = [(seed, budget, CAP) for budget in BUDGETS for seed in SAMPLE_SEEDS]
KEYS = ["method", "seed", "budget", "cap"]
CONDITION_KEYS = {(method, seed, budget, cap) for method in METHODS for seed, budget, cap in CONDITIONS}
OUTPUT = ROOT / "outputs" / "regularization_grid_validation"
ARTIFACT_FILES = ("grid_results.csv", "conditions.csv", "predictions.csv", "train_inputs.csv", "run.json")
MINILM_LOCK = ROOT / "outputs" / "minilm_validation" / "lock.json"


def _macro_f1(truth, prediction):
    return float(f1_score(truth, prediction, labels=LABELS, average="macro", zero_division=0))


def _select_best(rows):
    return min(rows, key=lambda row: (-row["validation_macro_f1"], row["C"]))


def _evaluate_grid(x_train, y_train, x_val, y_val):
    """Fit every C in EXTENDED_C_GRID and track both train and validation metrics."""
    candidates = []
    predictions_by_c = {}
    for strength in EXTENDED_C_GRID:
        model, fit_seconds = fit_lr_candidate(x_train, y_train, strength)
        train_pred = model.predict(x_train)
        val_pred = model.predict(x_val)
        predictions_by_c[strength] = val_pred
        candidates.append({
            "C": float(strength),
            "in_original_grid": strength in ORIGINAL_C_GRID,
            "train_macro_f1": _macro_f1(y_train, train_pred),
            "train_accuracy": float(accuracy_score(y_train, train_pred)),
            "validation_macro_f1": _macro_f1(y_val, val_pred),
            "validation_accuracy": float(accuracy_score(y_val, val_pred)),
            "n_iter": int(model.n_iter_.max()),
            "fit_seconds": float(fit_seconds),
        })
    original_best = _select_best([row for row in candidates if row["in_original_grid"]])
    extended_best = _select_best(candidates)
    return candidates, original_best, extended_best, predictions_by_c[extended_best["C"]]


def _expected_minilm_ids(members):
    return sorted({post_id for budget in BUDGETS for seed in SAMPLE_SEEDS for post_id in members[seed, budget]})


def run(stage, data_dir, embedding_cache, offline):
    shared_protocol = protocol(data_dir)
    minilm_lock = read_json(MINILM_LOCK)
    require(minilm_lock["data_summary_sha256"] == shared_protocol["data_summary_sha256"]
            and minilm_lock["lr_config"] == shared_protocol["lr_config"],
            "MiniLM lock differs from the shared protocol.")
    members, pool, validation = reference_data(data_dir)
    config = {
        "experiment": "regularization_grid",
        "split": "validation",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "cpu": cpu_model(),
        "cpu_threads": THREADS,
        "batch_size": BATCH_SIZE,
        "python": platform.python_version(),
        "versions": {
            pkg: version(pkg)
            for pkg in ("numpy", "scipy", "pandas", "scikit-learn", "torch", "transformers", "tokenizers")
        },
        "tfidf_config": TFIDF_OPTIONS.copy(),
        "lr_config": {**LR_OPTIONS, "C_grid": list(EXTENDED_C_GRID)},
        "original_C_grid": list(ORIGINAL_C_GRID),
        "extended_C_grid": list(EXTENDED_C_GRID),
    }

    minilm_train_ids = _expected_minilm_ids(members)
    minilm_texts = pd.concat([pool.loc[minilm_train_ids, "text_192"], validation["text_192"]], verify_integrity=True)
    print(f"Loading or encoding {len(minilm_texts):,} MiniLM L6 vectors at {CAP} tokens", flush=True)
    encoded, minilm_encoding = encode_inputs(
        minilm_texts,
        cap=CAP,
        cache_dir=embedding_cache,
        model_cache=CACHE_DIR / "huggingface",
        batch_size=BATCH_SIZE,
        offline=offline,
    )
    vectors = pd.DataFrame(encoded, index=minilm_texts.index)
    val_vectors = vectors.loc[validation.index].to_numpy()

    valid_text = validation.rename(columns={"text_192": "text"})
    pool_text = pool.rename(columns={"text_192": "text"})

    grid_rows, condition_rows, training_rows, prediction_rows = [], [], [], []
    condition_details, selection = [], []

    for method in METHODS:
        for seed, budget, cap in CONDITIONS:
            condition = {"method": method, "split": "validation", "budget": budget, "seed": seed, "cap": cap}
            train = pool_text.loc[members[seed, budget]]
            if method == "tfidf":
                x_train, x_val, feature_audit = tfidf_features(train, valid_text)
            else:
                x_train = vectors.loc[train.index].to_numpy()
                x_val = val_vectors
                feature_audit = {"source": "minilm_l6_cached_vectors", "embedding_dim": DIMENSION}

            candidates, orig_best, ext_best, pred = _evaluate_grid(
                x_train, train["label"], x_val, validation["label"]
            )
            lr_grid_seconds = sum(row["fit_seconds"] for row in candidates)

            for cand in candidates:
                grid_rows.append({
                    **condition,
                    "n_train": len(train),
                    "n_validation": len(validation),
                    **cand,
                })

            condition_rows.append({
                **condition,
                "n_train": len(train),
                "n_validation": len(validation),
                "original_best_C": orig_best["C"],
                "original_train_macro_f1": orig_best["train_macro_f1"],
                "original_val_macro_f1": orig_best["validation_macro_f1"],
                "original_val_accuracy": orig_best["validation_accuracy"],
                "extended_best_C": ext_best["C"],
                "extended_train_macro_f1": ext_best["train_macro_f1"],
                "extended_train_accuracy": ext_best["train_accuracy"],
                "extended_val_macro_f1": ext_best["validation_macro_f1"],
                "extended_val_accuracy": ext_best["validation_accuracy"],
                "delta_val_macro_f1": ext_best["validation_macro_f1"] - orig_best["validation_macro_f1"],
                "delta_val_accuracy": ext_best["validation_accuracy"] - orig_best["validation_accuracy"],
                "lr_grid_seconds": lr_grid_seconds,
            })

            training_rows.append(input_rows(train, "train_pool", method, budget=budget, seed=seed, cap=cap))
            pred_df = input_rows(valid_text, "validation", method, budget=budget, seed=seed, cap=cap)
            pred_df["C"] = ext_best["C"]
            pred_df["y_true"] = validation["label"].to_numpy()
            pred_df["y_pred"] = pred
            prediction_rows.append(pred_df)

            selection.append({
                "method": method, "budget": budget, "seed": seed, "cap": cap,
                "original_best_C": orig_best["C"], "extended_best_C": ext_best["C"],
            })
            condition_details.append({
                **condition,
                "features": feature_audit,
                "logistic_regression": {
                    "config": {**LR_OPTIONS, "C_grid": list(EXTENDED_C_GRID)},
                    "selection_rule": "Maximum validation Macro-F1, smallest C on an exact tie",
                    "original_selected_C": orig_best["C"],
                    "selected_C": ext_best["C"],
                    "validation_macro_f1": ext_best["validation_macro_f1"],
                    "validation_accuracy": ext_best["validation_accuracy"],
                    "train_macro_f1": ext_best["train_macro_f1"],
                    "train_accuracy": ext_best["train_accuracy"],
                    "lr_grid_fit_seconds": lr_grid_seconds,
                    "grid": candidates,
                },
            })
            print(
                f"{method:6s} {budget:3d}% seed={seed}: "
                f"orig C={orig_best['C']:g} ({orig_best['validation_macro_f1']:.6f}) -> "
                f"ext C={ext_best['C']:g} (val={ext_best['validation_macro_f1']:.6f}, "
                f"train={ext_best['train_macro_f1']:.6f})",
                flush=True,
            )

    pd.DataFrame(grid_rows).to_csv(stage / "grid_results.csv", index=False, lineterminator="\n")
    pd.DataFrame(condition_rows).to_csv(stage / "conditions.csv", index=False, lineterminator="\n")
    pd.concat(prediction_rows).to_csv(stage / "predictions.csv", index=False, lineterminator="\n")
    pd.concat(training_rows).to_csv(stage / "train_inputs.csv", index=False, lineterminator="\n")
    config["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(stage / "run.json", {
        "config": config,
        "shared_protocol": shared_protocol,
        "minilm_encoding": minilm_encoding,
        "conditions": condition_details,
    })
    write_json(stage / "lock.json", {
        "experiment": "regularization_grid",
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "shared_protocol": shared_protocol,
        "methods": list(METHODS),
        "budgets": list(BUDGETS),
        "seeds": list(SAMPLE_SEEDS),
        "cap": CAP,
        "original_C_grid": list(ORIGINAL_C_GRID),
        "extended_C_grid": list(EXTENDED_C_GRID),
        "selection_rule": "Highest validation Macro-F1, smallest C on an exact tie",
        "selection": selection,
        "artifacts_sha256": {name: sha256(stage / name) for name in ARTIFACT_FILES},
    })
    write_json(stage / "audit.json", verify(stage, data_dir))


def _group_by_condition(path, split):
    frame = pd.read_csv(path, float_precision="round_trip")
    require(frame["method"].isin(METHODS).all() and frame["split"].eq(split).all(),
            f"Unexpected method or split in {path.name}.")
    groups = {key: rows for key, rows in frame.groupby(KEYS, dropna=False)}
    require(set(groups) == CONDITION_KEYS, f"Unexpected condition coverage in {path.name}.")
    return groups


def _formal_grid_lookup(path, method):
    report = read_json(path)
    result = {}
    for item in report["conditions"]:
        key = (method, item["seed"], item["budget"], item["cap"])
        if key in CONDITION_KEYS:
            result[key] = {float(row["C"]): row for row in item["logistic_regression"]["grid"]}
    require(len(result) == len(CONDITION_KEYS) // 2, f"Missing formal baseline records in {path}.")
    return result


def verify(directory, data_dir=DATA_DIR):
    """Independently check artifacts, data integrity, LR grids, and baseline consistency."""
    directory, data_dir = Path(directory), Path(data_dir)
    shared_protocol = protocol(data_dir)
    lock = read_json(directory / "lock.json")
    require(lock["experiment"] == "regularization_grid" and lock["shared_protocol"] == shared_protocol,
            "Diagnostic lock does not match the shared protocol.")
    require(lock["artifacts_sha256"] == {name: sha256(directory / name) for name in ARTIFACT_FILES},
            "Artifacts differ from the diagnostic lock.")
    require(tuple(lock["original_C_grid"]) == ORIGINAL_C_GRID
            and tuple(lock["extended_C_grid"]) == EXTENDED_C_GRID,
            "Unexpected C grids in diagnostic lock.")

    report = read_json(directory / "run.json")
    require(report["shared_protocol"] == shared_protocol, "Run does not match the shared protocol.")
    encoding = report["minilm_encoding"]
    members, pool, validation = reference_data(data_dir)
    expected_minilm_posts = len(_expected_minilm_ids(members)) + len(validation)
    require((encoding["model"], encoding["revision"], encoding["cap"], encoding["embedding_dim"])
            == (MODEL, REVISION, CAP, DIMENSION), "Incorrect MiniLM encoding settings.")
    require(encoding["posts_requested"] == expected_minilm_posts
            == encoding["posts_encoded"] + encoding["cache_hits"]
            == sum(row["posts_used"] for row in encoding["original_encoding_passes"]),
            "Incorrect MiniLM encoding coverage.")

    grid_groups = _group_by_condition(directory / "grid_results.csv", "validation")
    cond_groups = _group_by_condition(directory / "conditions.csv", "validation")
    pred_groups = _group_by_condition(directory / "predictions.csv", "validation")
    train_groups = _group_by_condition(directory / "train_inputs.csv", "train_pool")
    run_records = {
        (item["method"], item["seed"], item["budget"], item["cap"]): item
        for item in report["conditions"]
    }
    lock_selection = {
        (item["method"], item["seed"], item["budget"], item["cap"]): item
        for item in lock["selection"]
    }
    require(set(run_records) == CONDITION_KEYS and set(lock_selection) == CONDITION_KEYS,
            "Incomplete condition records in run.json or lock.json.")

    formal_baselines = {
        **_formal_grid_lookup(ROOT / "outputs" / "tfidf_validation" / "run.json", "tfidf"),
        **_formal_grid_lookup(ROOT / "outputs" / "minilm_validation" / "run.json", "minilm"),
    }

    for key in sorted(CONDITION_KEYS):
        method, seed, budget, cap = key
        train = pool.loc[members[seed, budget]]
        saved_train = train_groups[key].set_index("post_id", verify_integrity=True).sort_index()
        require(saved_train.index.equals(train.index)
                and saved_train["text_sha256"].eq(train[f"hash_{cap}"]).all(),
                f"Training membership or text hash mismatch at {key}.")

        if method == "tfidf":
            vocabulary_check(run_records[key]["features"], train, cap, len(validation))
        else:
            require(run_records[key]["features"]["embedding_dim"] == DIMENSION,
                    f"Unexpected MiniLM metadata at {key}.")

        f1, accuracy = scores_from_predictions(pred_groups[key], validation, cap)
        lr_report = run_records[key]["logistic_regression"]
        candidates = lr_report["grid"]
        require(sorted(row["C"] for row in candidates) == sorted(EXTENDED_C_GRID),
                f"Missing or duplicate C candidates in run.json at {key}.")
        for row in candidates:
            require(0 <= row["train_macro_f1"] <= 1 and 0 <= row["train_accuracy"] <= 1,
                    f"Invalid train metric at {key}.")
            require(0 <= row["validation_macro_f1"] <= 1 and 0 <= row["validation_accuracy"] <= 1,
                    f"Invalid validation metric at {key}.")
            require(0 < row["n_iter"] <= LR_OPTIONS["max_iter"] and row["fit_seconds"] >= 0,
                    f"Invalid iteration count or timing at {key}.")
            if row["C"] in ORIGINAL_C_GRID:
                formal_row = formal_baselines[key][float(row["C"])]
                close(row["validation_macro_f1"], formal_row["validation_macro_f1"],
                      f"Original-C Macro-F1 differs from formal run at {key}, C={row['C']}.")
                close(row["validation_accuracy"], formal_row["validation_accuracy"],
                      f"Original-C accuracy differs from formal run at {key}, C={row['C']}.")

        orig_best = _select_best([row for row in candidates if row["C"] in ORIGINAL_C_GRID])
        ext_best = _select_best(candidates)
        require(lr_report["original_selected_C"] == orig_best["C"]
                and lr_report["selected_C"] == ext_best["C"]
                and lock_selection[key]["original_best_C"] == orig_best["C"]
                and lock_selection[key]["extended_best_C"] == ext_best["C"],
                f"Inconsistent selected C at {key}.")
        close(ext_best["validation_macro_f1"], f1, f"Validation Macro-F1 differs from predictions at {key}.")
        close(ext_best["validation_accuracy"], accuracy, f"Validation accuracy differs from predictions at {key}.")
        require(pred_groups[key]["C"].eq(ext_best["C"]).all(), f"Prediction C mismatch at {key}.")

        grid_df = grid_groups[key].sort_values("C").reset_index(drop=True)
        require(len(grid_df) == len(EXTENDED_C_GRID), f"Unexpected grid_results row count at {key}.")
        for cand, (_, g_row) in zip(sorted(candidates, key=lambda r: r["C"]), grid_df.iterrows()):
            require(float(g_row["C"]) == cand["C"] and bool(g_row["in_original_grid"]) == cand["in_original_grid"],
                    f"Grid C metadata mismatch at {key}.")
            for col in ("train_macro_f1", "train_accuracy", "validation_macro_f1", "validation_accuracy"):
                close(float(g_row[col]), cand[col], f"grid_results {col} mismatch at {key}.")

        require(len(cond_groups[key]) == 1, f"Duplicate conditions row at {key}.")
        c_row = cond_groups[key].iloc[0]
        require(float(c_row["original_best_C"]) == orig_best["C"]
                and float(c_row["extended_best_C"]) == ext_best["C"],
                f"conditions.csv best C mismatch at {key}.")
        close(float(c_row["original_val_macro_f1"]), orig_best["validation_macro_f1"],
              f"conditions.csv original_val_macro_f1 mismatch at {key}.")
        close(float(c_row["extended_val_macro_f1"]), f1,
              f"conditions.csv extended_val_macro_f1 mismatch at {key}.")
        close(float(c_row["delta_val_macro_f1"]),
              ext_best["validation_macro_f1"] - orig_best["validation_macro_f1"],
              f"conditions.csv delta_val_macro_f1 mismatch at {key}.")

    return {
        "experiment": "regularization_grid",
        "split": "validation",
        "conditions_verified": len(CONDITION_KEYS),
        "grid_rows_verified": sum(map(len, grid_groups.values())),
        "predictions_verified": sum(map(len, pred_groups.values())),
        "training_memberships_verified": sum(map(len, train_groups.values())),
        "tfidf_vocabularies_and_idfs_verified": len(CONDITIONS),
        "formal_original_grid_matches_verified": len(CONDITION_KEYS) * len(ORIGINAL_C_GRID),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--embedding-cache", type=Path, default=EMBEDDINGS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--offline", action="store_true", help="Load only cached MiniLM files.")
    parser.add_argument("--verify-only", action="store_true", help="Verify saved diagnostic outputs.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.verify_only:
        print(json.dumps(verify(output, args.data_dir), indent=2))
        return
    if output.exists():
        parser.error(f"Results already exist at {output}. Choose a fresh --output-dir.")

    import torch

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch, threadpool_limits(limits=THREADS):
        stage = Path(scratch) / "regularization_grid"
        stage.mkdir()
        run(stage, args.data_dir, args.embedding_cache, args.offline)
        stage.rename(output)
    print(f"Saved verified extended C-grid results to {output}", flush=True)


if __name__ == "__main__":
    main()
