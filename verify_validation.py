"""Audit the seed-0 validation pilot from saved files without running a model."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from prepare_data import DATA_DIR, ROOT


RUN_DIR = ROOT / "outputs" / "validation_seed0_10pct_192"
CONDITION = {"seed": 0, "budget": 10, "cap": 192}
METHODS = ("tfidf", "minilm")


def reference_inputs(data_dir):
    """Read the published manifests and hash the UTF-8 text stored for the pilot."""
    splits = pd.read_csv(data_dir / "splits.csv", usecols=["post_id", "split", "label"])
    splits = splits.set_index("post_id", verify_integrity=True)
    samples = pd.read_csv(data_dir / "samples.csv")
    selected = samples.loc[(samples["seed"] == CONDITION["seed"])
                           & (samples["budget"] == CONDITION["budget"]), "post_id"]
    if selected.empty or not selected.is_unique or not splits.loc[selected, "split"].eq("train_pool").all():
        raise ValueError("Pilot membership must contain distinct training-pool IDs.")

    references = {}
    for split, labels in (("train_pool", splits.loc[selected, "label"]),
                          ("validation", splits.loc[splits["split"] == "validation", "label"])):
        expected_ids = set(labels.index)
        if not expected_ids or not all(post_id.startswith("train/") for post_id in expected_ids):
            raise ValueError(f"The {split} inputs must come from the official training set.")
        digests = {}
        with gzip.open(data_dir / f"prefixes_{split}.jsonl.gz", "rt", encoding="utf-8") as stream:
            for record in map(json.loads, stream):
                post_id = record["post_id"]
                if post_id in expected_ids:
                    if post_id in digests:
                        raise ValueError(f"Duplicate prepared text for {post_id}.")
                    text = record[f"text_{CONDITION['cap']}"]
                    digests[post_id] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if set(digests) != expected_ids:
            raise ValueError(f"Prepared {split} texts do not cover the expected IDs.")
        references[split] = pd.DataFrame({"label": labels, "text_sha256": pd.Series(digests)}).sort_index()
    return references


def checked_outputs(path, split, reference):
    frame = pd.read_csv(path)
    if set(frame["method"]) != set(METHODS) or not frame["split"].eq(split).all():
        raise ValueError(f"Unexpected method or split in {path.name}.")
    for key, value in CONDITION.items():
        if not frame[key].eq(value).all():
            raise ValueError(f"Unexpected {key} in {path.name}.")
    outputs = {}
    for method, rows in frame.groupby("method"):
        rows = rows.set_index("post_id", verify_integrity=True).sort_index()
        if not rows.index.equals(reference.index):
            raise ValueError(f"{method} has missing or extra {split} IDs.")
        matches = rows["text_sha256"].eq(reference["text_sha256"])
        if not matches.all():
            raise ValueError(f"{method} text differs from the prepared input for {matches[~matches].index[0]}.")
        outputs[method] = rows
    return outputs


def verify(run_dir, data_dir=DATA_DIR):
    """Raise on an inconsistency, otherwise return counts and independently rescored metrics."""
    run_dir = Path(run_dir)
    references = reference_inputs(Path(data_dir))
    train = references["train_pool"]
    validation = references["validation"]
    checked_outputs(run_dir / "train_inputs.csv", "train_pool", train)
    predictions = checked_outputs(run_dir / "predictions.csv", "validation", validation)
    reported = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    labels = list(range(20))
    if set(validation["label"]) != set(labels):
        raise ValueError("Expected all 20 topics in the shared validation set.")
    metrics = {}
    for method, rows in predictions.items():
        if not rows["y_true"].eq(validation["label"]).all() or not rows["y_pred"].isin(labels).all():
            raise ValueError(f"Incorrect ground truth or unknown predicted topic for {method}.")
        scores = {
            "macro_f1": float(f1_score(validation["label"], rows["y_pred"], labels=labels,
                                       average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(validation["label"], rows["y_pred"])),
        }
        for key, value in scores.items():
            if not math.isclose(value, reported[method][key], abs_tol=1e-12, rel_tol=0.0):
                raise ValueError(f"{method} {key} differs from its saved predictions.")
        metrics[method] = scores
    return {
        "condition": CONDITION.copy(), "train_posts_per_method": len(train),
        "validation_posts_per_method": len(validation), "metrics": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    print(json.dumps(verify(args.run_dir, args.data_dir), indent=2))
