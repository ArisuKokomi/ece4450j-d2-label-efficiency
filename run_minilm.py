"""Select MiniLM classifiers on validation and export locked, blind test predictions."""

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
from threadpoolctl import threadpool_limits

from export_tfidf import read_test_texts, verify_export
from minilm_features import DIMENSION, encode_inputs
from prepare_data import CACHE_DIR, CAPS, DATA_DIR, MODEL, REVISION, ROOT, sha256
from run_validation import BATCH_SIZE, THREADS, cpu_model, input_rows, write_json
from validation_models import C_GRID, LR_OPTIONS, fit_lr_candidate, fit_lr_grid
from verify_tfidf import (
    CONDITIONS, KEYS, check_grid, close, keyed_records, output_groups, reference_data,
    require, scores_from_predictions,
)


METHOD = "minilm"
VALIDATION = ROOT / "outputs" / "minilm_validation"
TEST = ROOT / "outputs" / "minilm_test_predictions"
EMBEDDINGS = ROOT / "data" / "embeddings" / "formal"
TFIDF_LOCK = ROOT / "outputs" / "tfidf_validation" / "lock.json"
LR_CONFIG = {**LR_OPTIONS, "C_grid": list(C_GRID)}
VALIDATION_FILES = ("conditions.csv", "predictions.csv", "run.json", "train_inputs.csv")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def protocol(data_dir):
    """Check shared inputs and bind the MiniLM run to the existing comparison target."""
    manifest = data_dir / "summary.json"
    summary = read_json(manifest)
    tfidf_lock = read_json(TFIDF_LOCK)
    manifest_hash = sha256(manifest)
    require(summary["tokenizer"] == MODEL and summary["revision"] == REVISION
            and summary["caps_excluding_special_tokens"] == list(CAPS), "Changed tokenizer protocol.")
    require(tfidf_lock["data_summary_sha256"] == manifest_hash and tfidf_lock["lr_config"] == LR_CONFIG,
            "Data or classifier settings differ from the TF-IDF selection.")
    for name in ("samples.csv", "splits.csv", "prefixes_train_pool.jsonl.gz", "prefixes_validation.jsonl.gz"):
        path = data_dir / name
        require(path.is_file(), f"Missing {path}. Restore the shared inputs with prepare_data.py.")
        require(sha256(path) == summary["sha256"][name], f"Prepared input checksum mismatch: {name}")
    return {
        "model": MODEL, "revision": REVISION, "lr_config": LR_CONFIG,
        "data_summary_sha256": manifest_hash, "tfidf_lock_sha256": sha256(TFIDF_LOCK),
        "target_macro_f1": tfidf_lock["target_macro_f1"],
    }


def conditions_at(cap):
    return sorted((key for key in CONDITIONS if key[2] == cap), key=lambda key: (key[1], key[0]))


def training_ids_at(members, cap):
    return sorted({post_id for seed, budget, _ in conditions_at(cap) for post_id in members[seed, budget]})


def features(texts, cap, cache_dir, offline):
    vectors, encoding = encode_inputs(texts, cap=cap, cache_dir=cache_dir,
                                      model_cache=CACHE_DIR / "huggingface",
                                      batch_size=BATCH_SIZE, offline=offline)
    return pd.DataFrame(vectors, index=texts.index), encoding


def validation_features(members, pool, validation, cap, cache_dir, offline):
    column = f"text_{cap}"
    train = pool.loc[training_ids_at(members, cap), column]
    texts = pd.concat([train, validation[column]], verify_integrity=True)
    print(f"Preparing {len(texts):,} training and validation vectors at {cap} tokens", flush=True)
    return features(texts, cap, cache_dir, offline)


def run_config(split):
    return {
        "method": METHOD, "split": split, "started_utc": datetime.now(timezone.utc).isoformat(),
        "cpu": cpu_model(), "cpu_threads": THREADS, "batch_size": BATCH_SIZE,
        "versions": {name: version(name) for name in ("numpy", "scipy", "pandas", "scikit-learn",
                                                      "torch", "transformers", "tokenizers")},
    }


def validate(stage, data_dir, cache_dir, offline):
    locked_protocol = protocol(data_dir)
    members, pool, validation = reference_data(data_dir)
    report = {"config": run_config("validation"), "encoding_by_cap": {}, "conditions": []}
    training_rows, predictions, metrics, choices = [], [], [], []
    for cap in reversed(CAPS):
        vectors, encoding = validation_features(members, pool, validation, cap, cache_dir, offline)
        report["encoding_by_cap"][str(cap)] = encoding
        valid_vectors = vectors.loc[validation.index].to_numpy()
        valid_text = validation.rename(columns={f"text_{cap}": "text"})
        print(f"{cap} tokens: encoded {encoding['posts_encoded']} posts, "
              f"reused {encoding['cache_hits']} cached vectors", flush=True)
        for seed, budget, _ in conditions_at(cap):
            condition = {"seed": seed, "budget": budget, "cap": cap}
            train = pool.loc[members[seed, budget]].rename(columns={f"text_{cap}": "text"})
            prediction, grid = fit_lr_grid(vectors.loc[train.index].to_numpy(), train["label"],
                                           valid_vectors, validation["label"])
            best_c = grid["selected_C"]
            macro_f1 = grid["validation_macro_f1"]
            training_rows.append(input_rows(train, "train_pool", METHOD, **condition))
            rows = input_rows(valid_text, "validation", METHOD, **condition)
            predictions.append(rows.assign(y_true=validation["label"].to_numpy(), y_pred=prediction))
            metrics.append({"method": METHOD, "split": "validation", **condition,
                            "n_train": len(train), "n_validation": len(validation), "best_C": best_c,
                            "macro_f1": macro_f1, "accuracy": grid["validation_accuracy"],
                            "lr_grid_seconds": grid["lr_grid_fit_seconds"]})
            choices.append({**condition, "best_C": best_c})
            report["conditions"].append({**condition, "logistic_regression": grid})
            print(f"{cap} tokens, {budget}%, seed {seed}: C={best_c:g}, "
                  f"validation Macro-F1={macro_f1:.6f}", flush=True)

    for name, frames in (("train_inputs", training_rows), ("predictions", predictions)):
        pd.concat(frames).to_csv(stage / f"{name}.csv", index=False, lineterminator="\n")
    pd.DataFrame(metrics).to_csv(stage / "conditions.csv", index=False, lineterminator="\n")
    report["config"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(stage / "run.json", report)
    write_json(stage / "lock.json", {
        "method": METHOD, "locked_utc": datetime.now(timezone.utc).isoformat(), **locked_protocol,
        "selection_rule": "Highest validation Macro-F1, smallest C on an exact tie",
        "selection": choices, "artifacts_sha256": {name: sha256(stage / name) for name in VALIDATION_FILES},
    })
    write_json(stage / "audit.json", verify_selection(stage, data_dir))


def verify_selection(directory, data_dir):
    locked_protocol = protocol(data_dir)
    lock = read_json(directory / "lock.json")
    require(lock["method"] == METHOD and all(lock[key] == value for key, value in locked_protocol.items()),
            "Validation lock differs from the shared protocol.")
    require(lock["artifacts_sha256"] == {name: sha256(directory / name) for name in VALIDATION_FILES},
            "Validation artifacts differ from the lock.")
    members, pool, validation = reference_data(data_dir)
    training = output_groups(directory / "train_inputs.csv", "train_pool", method=METHOD)
    predictions = output_groups(directory / "predictions.csv", "validation", method=METHOD)
    metrics = output_groups(directory / "conditions.csv", "validation", method=METHOD)
    report = read_json(directory / "run.json")
    choices = keyed_records(lock["selection"], CONDITIONS)
    runs = keyed_records(report["conditions"], CONDITIONS)
    for cap in CAPS:
        encoding = report["encoding_by_cap"][str(cap)]
        expected = len(training_ids_at(members, cap)) + len(validation)
        require((encoding["cap"], encoding["model"], encoding["revision"], encoding["embedding_dim"])
                == (cap, MODEL, REVISION, DIMENSION), f"Incorrect encoding settings at {cap} tokens.")
        require(encoding["posts_requested"] == expected == encoding["cache_hits"] + encoding["posts_encoded"]
                == sum(row["posts_used"] for row in encoding["original_encoding_passes"]),
                f"Incorrect encoding coverage at {cap} tokens.")
    for key in sorted(CONDITIONS):
        seed, budget, cap = key
        allowed = pool.loc[members[seed, budget], f"hash_{cap}"]
        saved = training[key].set_index("post_id", verify_integrity=True).sort_index()
        require(saved["text_sha256"].equals(allowed), f"Incorrect training IDs or text hashes at {key}.")
        f1, accuracy = scores_from_predictions(predictions[key], validation, cap)
        grid = runs[key]["logistic_regression"]
        best_c = check_grid(grid, f1, accuracy)
        require(len(metrics[key]) == 1, f"Duplicate metric rows at {key}.")
        row = metrics[key].iloc[0]
        require((row["best_C"], row["n_train"], row["n_validation"]) == (best_c, len(allowed), len(validation))
                and choices[key]["best_C"] == best_c, f"Incorrect selection or counts at {key}.")
        close(row["macro_f1"], f1, f"Macro-F1 differs at {key}.")
        close(row["accuracy"], accuracy, f"Accuracy differs at {key}.")
        close(row["lr_grid_seconds"], grid["lr_grid_fit_seconds"], f"LR timing differs at {key}.")
    return {"method": METHOD, "conditions_verified": len(CONDITIONS), "selected_C_verified": len(choices),
            "predictions_verified": sum(map(len, predictions.values())),
            "training_memberships_verified": sum(map(len, training.values())),
            "target_macro_f1": lock["target_macro_f1"]}


def export(stage, validation_dir, data_dir, cache_dir, offline):
    validation_audit = verify_selection(validation_dir, data_dir)
    report = run_config("test")
    lock_path = validation_dir / "lock.json"
    lock = read_json(lock_path)
    choices = keyed_records(lock["selection"], CONDITIONS)
    members, pool, validation = reference_data(data_dir)
    predictions = output_groups(validation_dir / "predictions.csv", "validation", method=METHOD)
    models, refits, replay_encoding = {}, {}, {}
    for cap in reversed(CAPS):
        vectors, encoding = validation_features(members, pool, validation, cap, cache_dir, offline)
        replay_encoding[str(cap)] = encoding
        valid_vectors = vectors.loc[validation.index].to_numpy()
        for key in conditions_at(cap):
            seed, budget, _ = key
            ids = members[seed, budget]
            strength = choices[key]["best_C"]
            model, fit_seconds = fit_lr_candidate(vectors.loc[ids].to_numpy(), pool.loc[ids, "label"], strength)
            expected = predictions[key].set_index("post_id").loc[validation.index, "y_pred"]
            require(np.array_equal(model.predict(valid_vectors), expected.to_numpy()),
                    f"Locked validation predictions could not be replayed at {key}.")
            models[key] = model
            refits[key] = {**dict(zip(KEYS, key)), "best_C": strength, "refit_lr_seconds": fit_seconds,
                           "validation_replay_count": len(expected)}

    # Only open held-out bodies after every locked model reproduces its validation predictions.
    texts = read_test_texts(data_dir, read_json(data_dir / "summary.json"))
    path = stage / "predictions.csv"
    test_encoding, records = {}, []
    with path.open("w", newline="", encoding="utf-8") as stream:
        for cap in reversed(CAPS):
            print(f"Preparing {len(texts):,} held-out vectors at {cap} tokens", flush=True)
            vectors, encoding = features(texts[f"text_{cap}"], cap, cache_dir, offline)
            test_encoding[str(cap)] = encoding
            print(f"Held-out encoding at {cap} tokens: {encoding['posts_encoded']} new, "
                  f"{encoding['cache_hits']} cached", flush=True)
            for key in conditions_at(cap):
                seed, budget, _ = key
                start = perf_counter()
                prediction = models[key].predict(vectors.to_numpy())
                predict_seconds = perf_counter() - start
                rows = pd.DataFrame({"post_id": texts.index, "method": METHOD, "split": "test",
                                     "budget": budget, "seed": seed, "cap": cap,
                                     "text_sha256": texts[f"hash_{cap}"].to_numpy(), "y_pred": prediction})
                rows.to_csv(stream, header=not records, index=False, lineterminator="\n")
                records.append({**refits[key], "test_predict_seconds": predict_seconds})
    report.update({"finished_utc": datetime.now(timezone.utc).isoformat(),
                   "validation_lock_sha256": sha256(lock_path), "target_macro_f1": lock["target_macro_f1"],
                   "validation_audit": validation_audit, "validation_replay_encoding_by_cap": replay_encoding,
                   "test_encoding_by_cap": test_encoding, "conditions": records,
                   "test_posts_per_condition": len(texts), "prediction_count": len(texts) * len(records),
                   "predictions_sha256": sha256(path)})
    write_json(stage / "run.json", report)
    write_json(stage / "audit.json", verify_export(stage, validation_dir, data_dir, method=METHOD))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "export", "verify-validation", "verify-export"))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--validation-dir", type=Path, default=VALIDATION)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--embedding-cache", type=Path, default=EMBEDDINGS)
    parser.add_argument("--offline", action="store_true", help="Load only cached model files.")
    args = parser.parse_args()
    output = (args.output_dir or (args.validation_dir if args.action in {"validate", "verify-validation"}
                                  else TEST)).resolve()
    if args.action == "verify-validation":
        print(json.dumps(verify_selection(output, args.data_dir), indent=2))
        return
    if args.action == "verify-export":
        verify_selection(args.validation_dir, args.data_dir)
        print(json.dumps(verify_export(output, args.validation_dir, args.data_dir, method=METHOD), indent=2))
        return
    if output.exists():
        parser.error(f"Results already exist at {output}. Choose a fresh --output-dir.")

    import torch

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch, threadpool_limits(limits=THREADS):
        stage = Path(scratch) / "minilm"
        stage.mkdir()
        if args.action == "validate":
            validate(stage, args.data_dir, args.embedding_cache, args.offline)
        else:
            export(stage, args.validation_dir, args.data_dir, args.embedding_cache, args.offline)
        stage.rename(output)
    print(f"Saved verified MiniLM results to {output}", flush=True)


if __name__ == "__main__":
    main()
