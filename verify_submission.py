"""Replay the saved D2 results without downloading data or fitting models."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from prepare_data import sha256
from score_test import DATA_DIR, KEY, METHODS, OUTPUTS, ROOT, read_json, require
from verify_tfidf import check_grid


def check_diagnostics():
    """Check the additional validation experiments and CPU timing records."""
    for name in ("regularization_grid_validation", "tfidf_feature_ablation",
                 "minilm_l12_validation", "same_machine_timing"):
        folder = OUTPUTS / name
        digests = read_json(folder / "lock.json")["artifacts_sha256"]
        require(digests, f"No artifacts listed in {name}")
        for file, digest in digests.items():
            require(sha256(folder / file) == digest, f"Changed artifact in {name}/{file}")


def check_selection():
    """Compare each fitted sample and selected C to its validation-only record."""
    splits = pd.read_csv(DATA_DIR / "splits.csv", usecols=["post_id", "split"])
    splits = splits.set_index("post_id", verify_integrity=True)["split"]
    samples = pd.read_csv(DATA_DIR / "samples.csv")
    require(splits.loc[samples.post_id].eq("train_pool").all(), "Non-training ID in samples")
    groups = samples.groupby(["budget", "seed"])
    members = {k: sorted(g.post_id) for k, g in groups}
    for seed in range(3):
        previous = set()
        for budget, count in [(5, 481), (10, 962), (25, 2404), (50, 4808), (100, 9616)]:
            ids = members[budget, seed]
            require(len(ids) == len(set(ids)) == count and previous < set(ids),
                    f"Invalid nested sample at {budget}% / seed {seed}")
            previous = set(ids)

    hashes = {}
    total = 0
    for method in METHODS:
        folder = OUTPUTS / f"{method}_validation"
        lock = read_json(folder / "lock.json")
        chosen = pd.DataFrame(lock["selection"]).set_index(KEY, verify_integrity=True)
        train = pd.read_csv(folder / "train_inputs.csv")
        require(train["split"].eq("train_pool").all() and train.method.eq(method).all(),
                f"Unexpected training records for {method}")
        inputs = train.groupby(KEY)
        preds = pd.read_csv(folder / "predictions.csv").groupby(KEY)
        runs = read_json(folder / "run.json")["conditions"]
        keys = {tuple(run[k] for k in KEY) for run in runs}
        require(len(keys) == len(runs) and keys == set(chosen.index) == set(inputs.groups) == set(preds.groups),
                f"Missing or duplicated condition for {method}")
        for run in runs:
            key = tuple(run[k] for k in KEY)
            where = f"{method} {key}"
            rows = inputs.get_group(key).sort_values("post_id")
            require(rows.post_id.tolist() == members[key[:2]], f"Training sample mismatch at {where}")
            digests = rows.text_sha256.tolist()
            require(hashes.setdefault(key, digests) == digests, f"Training text mismatch at {where}")
            val = preds.get_group(key)
            require(val["split"].eq("validation").all() and splits.loc[val.post_id].eq("validation").all(),
                    f"Unexpected selection rows at {where}")
            score = f1_score(val.y_true, val.y_pred, labels=range(20), average="macro", zero_division=0)
            best = check_grid(run["logistic_regression"], score, accuracy_score(val.y_true, val.y_pred))
            require(best == chosen.at[key, "best_C"], f"Locked C differs from validation at {where}")
            total += 1
    require(total == 66, "Expected 66 validation selections")
    print("Verified the training IDs for 66 conditions, validation scores and C selections.", flush=True)


def replay(folder, args, count):
    """Compare only machine-generated tables and JSON, excluding figures and prose."""
    subprocess.run([sys.executable, *args, "--output-dir", str(folder)], cwd=ROOT, check=True)
    tables = [f for f in folder.iterdir() if f.suffix in {".csv", ".json"}]
    require(len(tables) == count, f"Unexpected number of tables in {folder.name}")
    for table in tables:
        saved = OUTPUTS / folder.name / table.name
        require(saved.read_bytes() == table.read_bytes(), f"Replay differs from {saved.relative_to(ROOT)}")


def main():
    check_diagnostics()
    check_selection()
    with TemporaryDirectory(prefix="d2-check-") as scratch:
        root = Path(scratch)
        replay(root / "final_evaluation", ["score_test.py"], 8)
        replay(root / "validation_diagnostics", ["-m", "experiments.validation_diagnostics"], 9)
        audit = read_json(root / "final_evaluation" / "evaluation.json")
        require(audit["scored_rows"] == 497112, "Unexpected number of blind predictions")
        require(audit["main_comparison"]["training_labels_saved"] == 7212, "Label savings changed")
    print("PASS: 497,112 blind predictions scored. All 17 CSV/JSON files match byte for byte.")


if __name__ == "__main__":
    main()
