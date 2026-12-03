"""Independently check the formal TF-IDF validation outputs against the shared data."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score

from prepare_data import BUDGETS, DATA_DIR, ROOT, SAMPLE_SEEDS
from validation_models import C_GRID, LR_OPTIONS, TFIDF_OPTIONS


KEYS = ["seed", "budget", "cap"]
CONDITIONS = {(seed, budget, 192) for seed in SAMPLE_SEEDS for budget in BUDGETS}
CONDITIONS.update((seed, 10, 48) for seed in SAMPLE_SEEDS)
LABELS = list(range(20))
RUN_DIR = ROOT / "outputs" / "tfidf_validation"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message):
    require(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12), message)


def digest_strings(values):
    encoded = json.dumps(list(values), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def reference_data(directory):
    split_file = directory / "splits.csv"
    partitions = pd.read_csv(split_file, usecols=["split"])["split"]
    skip = (partitions.index[partitions == "test"] + 1).tolist()
    splits = pd.read_csv(split_file, usecols=["post_id", "split", "label"], skiprows=skip)
    splits = splits.set_index("post_id", verify_integrity=True)
    samples = pd.read_csv(directory / "samples.csv")
    members = {}
    for key, frame in samples.groupby(["seed", "budget"]):
        ids = pd.Index(frame["post_id"]).sort_values()
        require(ids.is_unique and splits.loc[ids, "split"].eq("train_pool").all(),
                f"Invalid training membership for {key}.")
        members[key] = ids
    texts = {}
    for split in ("train_pool", "validation"):
        with gzip.open(directory / f"prefixes_{split}.jsonl.gz", "rt", encoding="utf-8") as stream:
            frame = pd.DataFrame.from_records(map(json.loads, stream)).set_index("post_id", verify_integrity=True)
        ids = splits.index[splits["split"] == split]
        require(set(frame.index) == set(ids) and ids.str.startswith("train/").all(),
                f"Unexpected {split} prefix IDs.")
        frame["label"] = splits.loc[frame.index, "label"]
        for cap in (48, 192):
            frame[f"hash_{cap}"] = frame[f"text_{cap}"].map(
                lambda body: hashlib.sha256(body.encode("utf-8")).hexdigest()
            )
        texts[split] = frame.sort_index()
    return members, texts["train_pool"], texts["validation"]


def vocabulary_check(fit, train, cap, validation_count):
    """Recount each corpus term once per allowed document, independent of the fitted transformer."""
    require(fit["config"] == json.loads(json.dumps(TFIDF_OPTIONS)), "Changed TF-IDF settings.")
    require(fit["fit_post_count"] == len(train) and fit["validation_transform_post_count"] == validation_count,
            "Incorrect TF-IDF fit or transform counts.")
    require(fit["fit_post_ids_sha256"] == digest_strings(sorted(train.index)), "Incorrect TF-IDF fit IDs.")
    analyze = TfidfVectorizer(**TFIDF_OPTIONS).build_analyzer()
    counts = Counter()
    for body in train[f"text_{cap}"]:
        counts.update(set(analyze(body)))
    terms = sorted(counts)
    df = np.array([counts[term] for term in terms], dtype=np.float64)
    idf = np.asarray(1.0 + np.log((len(train) + 1.0) / (1.0 + df)), dtype="<f8")
    require(fit["vocabulary_size"] == len(terms) and fit["vocabulary_sha256"] == digest_strings(terms),
            "The saved vocabulary differs from the training-only vocabulary.")
    require(fit["idf_sha256"] == hashlib.sha256(idf.tobytes()).hexdigest(),
            "The saved IDF differs from the training-only document frequencies.")
    require(fit["vocabulary_matches_training_terms"] is True, "Recorded vocabulary check failed.")
    close(fit["max_abs_training_idf_difference"], 0.0, "Recorded IDF check failed.")


def scores_from_predictions(rows, reference, cap):
    rows = rows.set_index("post_id", verify_integrity=True).sort_index()
    require(rows.index.equals(reference.index), "Missing or extra validation predictions.")
    require(rows["text_sha256"].eq(reference[f"hash_{cap}"]).all(), "Validation text hash mismatch.")
    require(rows["y_true"].eq(reference["label"]).all() and rows["y_pred"].isin(LABELS).all(),
            "Invalid validation ground truth or predicted class.")
    return (
        float(f1_score(reference["label"], rows["y_pred"], labels=LABELS, average="macro", zero_division=0)),
        float(accuracy_score(reference["label"], rows["y_pred"])),
    )


def check_grid(report, f1, accuracy):
    require(report["config"] == {**LR_OPTIONS, "C_grid": list(C_GRID)}, "Changed LR settings.")
    candidates = report["grid"]
    require(sorted(row["C"] for row in candidates) == list(C_GRID), "Missing or duplicate LR candidates.")
    for row in candidates:
        require(0 <= row["validation_macro_f1"] <= 1 and 0 <= row["validation_accuracy"] <= 1,
                "Invalid candidate metric.")
        require(0 < row["n_iter"] <= LR_OPTIONS["max_iter"] and row["fit_seconds"] >= 0,
                "Invalid fitted iteration count or timing.")
    best = min(candidates, key=lambda row: (-row["validation_macro_f1"], row["C"]))
    require(report["selected_C"] == best["C"], "Selected C does not follow the locked rule.")
    for row in (best, report):
        close(row["validation_macro_f1"], f1, "Validation Macro-F1 differs from predictions.")
        close(row["validation_accuracy"], accuracy, "Validation accuracy differs from predictions.")
    return best["C"]


def keyed_records(records, expected):
    result = {tuple(row[key] for key in KEYS): row for row in records}
    require(len(result) == len(records) and set(result) == expected, "Incomplete or duplicate condition records.")
    return result


def output_groups(path, split, *, method="tfidf"):
    frame = pd.read_csv(path, float_precision="round_trip")
    require(frame["method"].eq(method).all() and frame["split"].eq(split).all(),
            f"Unexpected method or split in {path.name}.")
    groups = {key: rows for key, rows in frame.groupby(KEYS, dropna=False)}
    require(set(groups) == CONDITIONS, f"Unexpected condition coverage in {path.name}.")
    return groups


def verify(run_dir, data_dir=DATA_DIR):
    """Check all validation artifacts and recompute the common target at full precision."""
    run_dir, data_dir = Path(run_dir), Path(data_dir)
    lock = json.loads((run_dir / "lock.json").read_text(encoding="utf-8"))
    files = {"predictions.csv", "train_inputs.csv", "conditions.csv", "run.json"}
    require(set(lock["artifacts_sha256"]) == files, "Incorrect file list in validation lock.")
    for name in files:
        require(hashlib.sha256((run_dir / name).read_bytes()).hexdigest() == lock["artifacts_sha256"][name],
                f"Locked hash mismatch for {name}.")
    summary_bytes = (data_dir / "summary.json").read_bytes()
    require(hashlib.sha256(summary_bytes).hexdigest() == lock["data_summary_sha256"],
            "Prepared data manifest differs from the validation lock.")
    prepared_digests = json.loads(summary_bytes)["sha256"]
    for name in ("samples.csv", "splits.csv", "prefixes_train_pool.jsonl.gz", "prefixes_validation.jsonl.gz"):
        require(hashlib.sha256((data_dir / name).read_bytes()).hexdigest() == prepared_digests[name],
                f"Prepared data hash mismatch for {name}.")
    require(lock["method"] == "tfidf" and lock["tfidf_config"] == json.loads(json.dumps(TFIDF_OPTIONS))
            and lock["lr_config"] == {**LR_OPTIONS, "C_grid": list(C_GRID)}, "Locked settings differ.")

    members, pool, validation = reference_data(data_dir)
    require(set(validation["label"]) == set(LABELS), "Incomplete validation topics.")
    training = output_groups(run_dir / "train_inputs.csv", "train_pool")
    predictions = output_groups(run_dir / "predictions.csv", "validation")
    metrics = output_groups(run_dir / "conditions.csv", "validation")
    report = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    runs = keyed_records(report["conditions"], CONDITIONS)
    choices = keyed_records(lock["selection"], CONDITIONS)
    targets = keyed_records(lock["target_scores"], {(seed, 25, 192) for seed in SAMPLE_SEEDS})
    rescored_target = []
    for key in sorted(CONDITIONS):
        seed, budget, cap = key
        train = pool.loc[members[seed, budget]]
        saved = training[key].set_index("post_id", verify_integrity=True).sort_index()
        require(saved.index.equals(train.index) and saved["text_sha256"].eq(train[f"hash_{cap}"]).all(),
                f"Incorrect training membership or text hashes at {key}.")
        f1, accuracy = scores_from_predictions(predictions[key], validation, cap)
        feature_info = runs[key]["features"]
        vocabulary_check(feature_info, train, cap, len(validation))
        grid = runs[key]["logistic_regression"]
        best_c = check_grid(grid, f1, accuracy)
        require(len(metrics[key]) == 1, f"Duplicate summary rows at {key}.")
        row = metrics[key].iloc[0]
        require(row["n_train"] == len(train) and row["n_validation"] == len(validation)
                and row["vocabulary_size"] == feature_info["vocabulary_size"], f"Incorrect counts at {key}.")
        require(row["best_C"] == choices[key]["best_C"] == best_c, f"Inconsistent best C at {key}.")
        close(row["macro_f1"], f1, f"Summary Macro-F1 differs at {key}.")
        close(row["accuracy"], accuracy, f"Summary accuracy differs at {key}.")
        close(row["tfidf_seconds"], feature_info["tfidf_fit_transform_seconds"], f"TF-IDF timing differs at {key}.")
        close(row["lr_grid_seconds"], grid["lr_grid_fit_seconds"], f"LR timing differs at {key}.")
        if key in targets:
            close(f1, targets[key]["macro_f1"], f"Target source score differs at {key}.")
            rescored_target.append(f1)
    target = math.fsum(rescored_target) / len(SAMPLE_SEEDS)
    close(target, lock["target_macro_f1"], "Locked target differs from mean validation Macro-F1 at 25% / 192.")
    return {
        "method": "tfidf", "split": "validation", "conditions_verified": len(CONDITIONS),
        "predictions_verified": sum(map(len, predictions.values())),
        "training_memberships_verified": sum(map(len, training.values())),
        "training_only_vocabularies_and_idfs_verified": len(CONDITIONS),
        "selected_C_verified": len(choices), "target_macro_f1": target,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    print(json.dumps(verify(args.run_dir, args.data_dir), indent=2))
