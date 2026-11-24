"""Complete TF-IDF selection on the fixed validation set and lock the shared target."""

import argparse
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import pandas as pd
from threadpoolctl import threadpool_limits

from prepare_data import BUDGETS, DATA_DIR, ROOT, SAMPLE_SEEDS, load_inputs, sha256
from run_validation import THREADS, cpu_model, input_rows, write_json
from validation_models import C_GRID, LR_OPTIONS, TFIDF_OPTIONS, fit_lr_grid, tfidf_features
from verify_tfidf import verify


OUTPUT = ROOT / "outputs" / "tfidf_validation"


def run(stage, data_dir):
    summary_path = data_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for name in ("samples.csv", "splits.csv", "prefixes_train_pool.jsonl.gz", "prefixes_validation.jsonl.gz"):
        if sha256(data_dir / name) != summary["sha256"][name]:
            raise ValueError(f"Prepared input checksum mismatch: {name}")
    config = {
        "method": "tfidf", "split": "validation", "cpu": cpu_model(), "cpu_threads": THREADS,
        "started_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
        "versions": {p: version(p) for p in ("numpy", "scipy", "pandas", "scikit-learn", "threadpoolctl")},
    }
    scores, details, training_rows, prediction_rows = [], [], [], []
    selection, target_scores = [], []
    # Both experiments use the same 10% / 192-token records.
    for cap, budgets in ((192, BUDGETS), (48, (10,))):
        valid = load_inputs("validation", cap=cap, data_dir=data_dir)
        for budget in budgets:
            for seed in SAMPLE_SEEDS:
                condition = {"budget": budget, "seed": seed, "cap": cap}
                train = load_inputs("train_pool", **condition, data_dir=data_dir)
                x_train, x_valid, features = tfidf_features(train, valid)
                prediction, grid = fit_lr_grid(x_train, train["label"], x_valid, valid["label"])
                metrics = {"best_C": grid["selected_C"], "macro_f1": grid["validation_macro_f1"],
                           "accuracy": grid["validation_accuracy"]}
                scores.append({
                    "method": "tfidf", "split": "validation", **condition,
                    "n_train": len(train), "n_validation": len(valid), **metrics,
                    "vocabulary_size": features["vocabulary_size"],
                    "tfidf_seconds": features["tfidf_fit_transform_seconds"],
                    "lr_grid_seconds": grid["lr_grid_fit_seconds"],
                })
                details.append({**condition, "features": features, "logistic_regression": grid})
                training_rows.append(input_rows(train, "train_pool", "tfidf", **condition))
                rows = input_rows(valid, "validation", "tfidf", **condition)
                rows["y_true"] = valid["label"].to_numpy()
                rows["y_pred"] = prediction
                prediction_rows.append(rows)
                selection.append({**condition, "best_C": metrics["best_C"]})
                if budget == 25 and cap == 192:
                    target_scores.append({**condition, "macro_f1": metrics["macro_f1"]})
                print(f"{cap} tokens, {budget}%, seed {seed}: C={metrics['best_C']:g}, "
                      f"validation Macro-F1={metrics['macro_f1']:.6f}", flush=True)

    pd.concat(training_rows).to_csv(stage / "train_inputs.csv", index=False, lineterminator="\n")
    pd.concat(prediction_rows).to_csv(stage / "predictions.csv", index=False, lineterminator="\n")
    pd.DataFrame(scores).to_csv(stage / "conditions.csv", index=False, lineterminator="\n")
    config["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(stage / "run.json", {"config": config, "conditions": details})
    target = mean(record["macro_f1"] for record in target_scores)
    lock = {
        "method": "tfidf", "locked_utc": datetime.now(timezone.utc).isoformat(),
        "target_macro_f1": target, "target_scores": target_scores, "selection": selection,
        "tfidf_config": TFIDF_OPTIONS, "lr_config": {**LR_OPTIONS, "C_grid": list(C_GRID)},
        "selection_rule": "Highest validation Macro-F1, smallest C on an exact tie",
        "target_rule": "Mean of the three TF-IDF validation Macro-F1 scores at 25% / 192 tokens",
        "data_summary_sha256": sha256(summary_path),
        "artifacts_sha256": {p.name: sha256(p) for p in sorted(stage.iterdir())},
    }
    write_json(stage / "lock.json", lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Results already exist in {output}. Use a new --output-dir for a replay.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch, threadpool_limits(limits=THREADS):
        stage = Path(scratch) / "validation"
        stage.mkdir()
        run(stage, args.data_dir)
        write_json(stage / "audit.json", verify(stage, args.data_dir))
        stage.rename(output)
    print(f"Saved TF-IDF validation selection and target to {output}", flush=True)


if __name__ == "__main__":
    main()
