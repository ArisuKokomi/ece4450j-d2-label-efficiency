"""Run the 192-token MiniLM-L12 validation comparison on the shared D2 split."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from threadpoolctl import threadpool_limits

from minilm_features import DIMENSION, encode_inputs
from prepare_data import CACHE_DIR, DATA_DIR, ROOT, sha256
from run_minilm import VALIDATION_FILES, conditions_at, protocol, read_json, run_config, training_ids_at
from run_validation import BATCH_SIZE, THREADS, input_rows, write_json
from validation_models import fit_lr_grid
from verify_tfidf import KEYS, check_grid, close, keyed_records, reference_data, require, scores_from_predictions


METHOD = "minilm_l12"
MODEL_NAME = "sentence-transformers/all-MiniLM-L12-v2"
MODEL_REVISION = "a50ef00143b4d5391434df20ae11632588ac25be"
CAP = 192
CONDITIONS = conditions_at(CAP)
OUTPUT = ROOT / "outputs" / "minilm_l12_validation"
EMBEDDING_CACHE = ROOT / "data" / "embeddings" / "minilm_l12"


def run(stage, data_dir, model_cache, embedding_cache, offline):
    shared_protocol = protocol(data_dir)
    members, pool, validation = reference_data(data_dir)
    config = {**run_config("validation"), "method": METHOD}
    train_ids = training_ids_at(members, CAP)
    texts = pd.concat([pool.loc[train_ids, "text_192"], validation["text_192"]], verify_integrity=True)
    print(f"Encoding or reusing {len(texts):,} L12 train and validation vectors", flush=True)
    vectors, encoding = encode_inputs(
        texts, cap=CAP, cache_dir=embedding_cache, model_cache=model_cache, batch_size=BATCH_SIZE,
        offline=offline, model_name=MODEL_NAME, model_revision=MODEL_REVISION,
    )
    vectors = pd.DataFrame(vectors, index=texts.index)
    valid_vectors = vectors.loc[validation.index].to_numpy()
    valid_text = validation.rename(columns={"text_192": "text"})

    train_inputs, predictions, metrics, grids = [], [], [], []
    for seed, budget, cap in CONDITIONS:
        condition = dict(seed=seed, budget=budget, cap=cap)
        train = pool.loc[members[seed, budget]].rename(columns={"text_192": "text"})
        predicted, grid = fit_lr_grid(vectors.loc[train.index].to_numpy(), train["label"],
                                      valid_vectors, validation["label"])
        train_inputs.append(input_rows(train, "train_pool", METHOD, **condition))
        rows = input_rows(valid_text, "validation", METHOD, **condition)
        predictions.append(rows.assign(y_true=validation["label"].to_numpy(), y_pred=predicted))
        grids.append({**condition, "logistic_regression": grid})
        best_c, f1 = grid["selected_C"], grid["validation_macro_f1"]
        metrics.append({"method": METHOD, "split": "validation", **condition,
                        "n_train": len(train), "n_validation": len(validation), "best_C": best_c,
                        "macro_f1": f1, "accuracy": grid["validation_accuracy"],
                        "lr_grid_seconds": grid["lr_grid_fit_seconds"]})
        print(f"{budget}%, seed {seed}: C={best_c:g}, validation Macro-F1={f1:.6f}", flush=True)

    pd.concat(train_inputs).to_csv(stage / "train_inputs.csv", index=False, lineterminator="\n")
    pd.concat(predictions).to_csv(stage / "predictions.csv", index=False, lineterminator="\n")
    pd.DataFrame(metrics).to_csv(stage / "conditions.csv", index=False, lineterminator="\n")
    config["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(stage / "run.json", {
        "config": config, "shared_protocol": shared_protocol, "encoding_by_cap": {str(CAP): encoding},
        "conditions": grids,
    })
    write_json(stage / "lock.json", {
        "method": METHOD, "model": MODEL_NAME, "revision": MODEL_REVISION, "cap": CAP,
        "artifacts_sha256": {name: sha256(stage / name) for name in VALIDATION_FILES},
    })
    write_json(stage / "audit.json", verify(stage, data_dir))


def read_conditions(path, split):
    frame = pd.read_csv(path, float_precision="round_trip")
    require(frame["method"].eq(METHOD).all() and frame["split"].eq(split).all(),
            f"Unexpected method or split in {path.name}.")
    groups = dict(tuple(frame.groupby(KEYS, dropna=False)))
    require(set(groups) == set(CONDITIONS), f"Unexpected condition coverage in {path.name}.")
    return groups


def verify(directory, data_dir):
    """Recompute metrics and independently check the frozen data and experiment coverage."""
    shared_protocol = protocol(data_dir)
    lock = read_json(directory / "lock.json")
    require((lock["method"], lock["model"], lock["revision"], lock["cap"])
            == (METHOD, MODEL_NAME, MODEL_REVISION, CAP), "Incorrect experimental model settings.")
    require(lock["artifacts_sha256"] == {name: sha256(directory / name) for name in VALIDATION_FILES},
            "Artifacts differ from the experiment lock.")
    report = read_json(directory / "run.json")
    require(report["shared_protocol"] == shared_protocol, "Run does not match the shared data protocol.")
    config = report["config"]
    require((config["method"], config["split"], config["cpu_threads"], config["batch_size"])
            == (METHOD, "validation", THREADS, BATCH_SIZE), "Run configuration differs from the experiment.")
    members, pool, validation = reference_data(data_dir)
    encoding = report["encoding_by_cap"][str(CAP)]
    require((encoding["model"], encoding["revision"], encoding["cap"], encoding["embedding_dim"])
            == (MODEL_NAME, MODEL_REVISION, CAP, DIMENSION), "Incorrect encoding settings.")
    expected = len(training_ids_at(members, CAP)) + len(validation)
    require(expected == encoding["posts_requested"] == encoding["posts_encoded"] + encoding["cache_hits"]
            == sum(row["posts_used"] for row in encoding["original_encoding_passes"]),
            "Incorrect encoding coverage.")

    training = read_conditions(directory / "train_inputs.csv", "train_pool")
    predictions = read_conditions(directory / "predictions.csv", "validation")
    metrics = read_conditions(directory / "conditions.csv", "validation")
    grids = keyed_records(report["conditions"], set(CONDITIONS))
    for key in CONDITIONS:
        seed, budget, cap = key
        allowed = pool.loc[members[seed, budget], "hash_192"]
        saved = training[key].set_index("post_id", verify_integrity=True).sort_index()
        require(saved["text_sha256"].equals(allowed), f"Incorrect training membership or text hashes at {key}.")
        f1, accuracy = scores_from_predictions(predictions[key], validation, cap)
        grid = grids[key]["logistic_regression"]
        best_c = check_grid(grid, f1, accuracy)
        require(len(metrics[key]) == 1, f"Duplicate metric rows at {key}.")
        row = metrics[key].iloc[0]
        require((row["best_C"], row["n_train"], row["n_validation"]) == (best_c, len(allowed), len(validation)),
                f"Incorrect selected C or counts at {key}.")
        close(row["macro_f1"], f1, f"Macro-F1 differs at {key}.")
        close(row["accuracy"], accuracy, f"Accuracy differs at {key}.")
        close(row["lr_grid_seconds"], grid["lr_grid_fit_seconds"], f"LR timing differs at {key}.")
    return {"method": METHOD, "split": "validation", "cap": CAP,
            "conditions_verified": len(CONDITIONS), "selected_C_verified": len(grids),
            "predictions_verified": sum(map(len, predictions.values())),
            "training_memberships_verified": sum(map(len, training.values())),
            "encoding_posts_verified": expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-cache", type=Path, default=CACHE_DIR / "huggingface")
    parser.add_argument("--embedding-cache", type=Path, default=EMBEDDING_CACHE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--offline", action="store_true", help="Load only cached model files.")
    parser.add_argument("--verify-only", action="store_true", help="Check saved outputs without encoding or fitting.")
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
        stage = Path(scratch) / METHOD
        stage.mkdir()
        run(stage, args.data_dir, args.model_cache, args.embedding_cache, args.offline)
        stage.rename(output)
    print(f"Saved verified L12 validation results to {output}", flush=True)


if __name__ == "__main__":
    main()
