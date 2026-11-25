"""Export held-out TF-IDF predictions using the frozen validation selection."""

import argparse
import gzip
import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from prepare_data import CAPS, DATA_DIR, ROOT, sha256
from run_validation import THREADS, cpu_model, write_json
from validation_models import fit_lr_candidate, fit_tfidf
from verify_tfidf import CONDITIONS, KEYS, RUN_DIR, keyed_records, output_groups, reference_data, verify


OUTPUT = ROOT / "outputs" / "tfidf_test_predictions"


def replay_condition(train, validation, expected_predictions, recorded, strength):
    """Rebuild one model from training text/labels and replay every validation prediction."""
    vectorizer, x_train, x_validation, audit = fit_tfidf(train, validation)
    for field in ("fit_post_ids_sha256", "vocabulary_sha256", "idf_sha256"):
        if audit[field] != recorded["features"][field]:
            raise ValueError(f"Locked training audit mismatch for {field}.")
    if strength != recorded["logistic_regression"]["selected_C"]:
        raise ValueError("Refit parameter differs from the validation selection.")
    classifier, fit_seconds = fit_lr_candidate(x_train, train["label"], strength)
    expected = expected_predictions.set_index("post_id", verify_integrity=True)["y_pred"]
    if set(expected.index) != set(validation.index):
        raise ValueError("Validation IDs differ from the published predictions.")
    predicted = classifier.predict(x_validation)
    if not np.array_equal(predicted, expected.loc[validation.index].to_numpy()):
        raise ValueError("Validation predictions differ from the locked run.")
    return vectorizer, classifier, {
        "best_C": strength, "validation_replay_count": len(predicted),
        "fit_post_ids_sha256": audit["fit_post_ids_sha256"],
        "vocabulary_sha256": audit["vocabulary_sha256"], "idf_sha256": audit["idf_sha256"],
        "vocabulary_size": audit["vocabulary_size"], "refit_lr_seconds": fit_seconds,
        "refit_train_tfidf_seconds": audit["train_fit_transform_seconds"],
        "validation_transform_seconds": audit["validation_transform_seconds"],
    }


def read_test_texts(data_dir, summary):
    """Read the held-out ID manifest and verified text prefixes for blind inference."""
    path = data_dir / "prefixes_test.jsonl.gz"
    if sha256(path) != summary["sha256"][path.name]:
        raise ValueError("Held-out text file differs from the prepared manifest.")
    splits = pd.read_csv(data_dir / "splits.csv", usecols=["post_id", "split"])
    expected = splits.loc[splits["split"] == "test", "post_id"]
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        texts = pd.DataFrame.from_records(map(json.loads, stream)).set_index("post_id", verify_integrity=True)
    if (not expected.is_unique or not expected.str.startswith("test/").all()
            or len(expected) != summary["split_counts"]["test"] or set(texts.index) != set(expected)):
        raise ValueError("Held-out prefix IDs differ from the prepared test manifest.")
    texts = texts.sort_index()
    for cap in CAPS:
        texts[f"hash_{cap}"] = texts[f"text_{cap}"].map(lambda value: hashlib.sha256(value.encode()).hexdigest())
    return texts


def predict_texts(texts, key, vectorizer, classifier):
    seed, budget, cap = key
    start = perf_counter()
    features = vectorizer.transform(texts[f"text_{cap}"])
    transform_seconds = perf_counter() - start
    start = perf_counter()
    predicted = classifier.predict(features)
    predict_seconds = perf_counter() - start
    rows = pd.DataFrame({
        "post_id": texts.index, "method": "tfidf", "split": "test", "budget": budget,
        "seed": seed, "cap": cap, "text_sha256": texts[f"hash_{cap}"].to_numpy(), "y_pred": predicted,
    })
    return rows, {"test_transform_seconds": transform_seconds, "test_predict_seconds": predict_seconds}


def verify_export(output, validation_dir, data_dir, *, method="tfidf"):
    """Check frozen test outputs against IDs and text digests without using test labels."""
    report = json.loads((output / "run.json").read_text(encoding="utf-8"))
    lock_path = validation_dir / "lock.json"
    if report["validation_lock_sha256"] != sha256(lock_path):
        raise ValueError("Validation lock differs from the one used for export.")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if datetime.fromisoformat(report["started_utc"]) < datetime.fromisoformat(lock["locked_utc"]):
        raise ValueError("Inference began before validation selection was locked.")
    summary_path = data_dir / "summary.json"
    if sha256(summary_path) != lock["data_summary_sha256"]:
        raise ValueError("The prepared data differs from the locked protocol.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if sha256(data_dir / "splits.csv") != summary["sha256"]["splits.csv"]:
        raise ValueError("Held-out split manifest failed its checksum.")
    texts = read_test_texts(data_dir, summary)
    path = output / "predictions.csv"
    if sha256(path) != report["predictions_sha256"]:
        raise ValueError("Held-out prediction checksum mismatch.")
    frame = pd.read_csv(path)
    if set(frame) != {"post_id", "method", "split", *KEYS, "text_sha256", "y_pred"}:
        raise ValueError("Unexpected held-out prediction columns.")
    if not (frame["method"].eq(method) & frame["split"].eq("test") & frame["y_pred"].isin(range(20))).all():
        raise ValueError("Incorrect method, split or class in held-out predictions.")
    groups = frame.groupby(KEYS, dropna=False)
    if set(groups.groups) != CONDITIONS or len(frame) != report["prediction_count"]:
        raise ValueError("Missing or extra held-out conditions or rows.")
    for (_, _, cap), rows in groups:
        rows = rows.set_index("post_id", verify_integrity=True).sort_index()
        if not rows["text_sha256"].equals(texts[f"hash_{cap}"]):
            raise ValueError("Held-out IDs or text hashes differ from the published prefixes.")
    shortened = int(texts["text_48"].ne(texts["text_192"]).sum())
    return {"conditions_verified": groups.ngroups, "test_posts_per_condition": len(texts),
            "posts_shortened_192_to_48": shortened, "fraction_shortened_192_to_48": shortened / len(texts),
            "predictions_verified": len(frame), "validation_lock_sha256": report["validation_lock_sha256"],
            "predictions_sha256": report["predictions_sha256"]}


def run(stage, validation_dir, data_dir):
    started = datetime.now(timezone.utc).isoformat()
    audit = verify(validation_dir, data_dir)
    lock_path = validation_dir / "lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    config = json.loads((validation_dir / "run.json").read_text(encoding="utf-8"))
    recorded = keyed_records(config["conditions"], CONDITIONS)
    choices = keyed_records(lock["selection"], CONDITIONS)
    predictions = output_groups(validation_dir / "predictions.csv", "validation")
    members, pool, validation = reference_data(data_dir)

    models = {}
    for key, choice in choices.items():
        seed, budget, cap = key
        columns = {f"text_{cap}": "text"}
        train = pool.loc[members[seed, budget], ["label", f"text_{cap}"]].rename(columns=columns)
        valid = validation[[f"text_{cap}"]].rename(columns=columns)
        models[key] = replay_condition(train, valid, predictions[key], recorded[key], choice["best_C"])

    # All conditions reproduce their locked validation predictions before loading held-out text.
    summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    texts = read_test_texts(data_dir, summary)
    path = stage / "predictions.csv"
    records = []
    with path.open("w", newline="", encoding="utf-8") as stream:
        for key, (vectorizer, classifier, replay) in models.items():
            rows, timing = predict_texts(texts, key, vectorizer, classifier)
            rows.to_csv(stream, header=not records, index=False, lineterminator="\n")
            records.append({**dict(zip(KEYS, key)), **replay, **timing})
    report = {
        "method": "tfidf", "split": "test", "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(), "cpu": cpu_model(), "cpu_threads": THREADS,
        "versions": {pkg: version(pkg) for pkg in ("scikit-learn", "numpy", "scipy", "pandas")},
        "validation_lock_sha256": sha256(lock_path), "validation_audit": audit,
        "target_macro_f1": lock["target_macro_f1"], "test_posts_per_condition": len(texts),
        "prediction_count": len(texts) * len(records), "predictions_sha256": sha256(path),
        "conditions": records,
    }
    write_json(stage / "run.json", report)
    write_json(stage / "audit.json", verify_export(stage, validation_dir, data_dir))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--verify-only", action="store_true", help="Check an existing blind export by ID and hash.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.verify_only:
        print(json.dumps(verify_export(output, args.validation_dir, args.data_dir), indent=2))
        return
    if output.exists():
        parser.error(f"Results already exist at {output}. Choose a fresh --output-dir.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch, threadpool_limits(limits=THREADS):
        stage = Path(scratch) / "export"
        stage.mkdir()
        run(stage, args.validation_dir, args.data_dir)
        stage.rename(output)
    print(f"Exported held-out predictions to {output}")


if __name__ == "__main__":
    main()
