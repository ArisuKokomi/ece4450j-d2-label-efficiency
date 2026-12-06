"""Score all validation-locked D2 exports together, using the published manifests."""
import argparse
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from prepare_data import BUDGETS, DATA_DIR, ROOT, SAMPLE_SEEDS, sha256

OUTPUTS = ROOT / "outputs"
MAIN = ("tfidf", "minilm")
METHODS = MAIN + ("tfidf_sublinear", "tfidf_minilm_l6")
KEY = ["budget", "seed", "cap"]
BOOTSTRAPS = 2000
BOOT_SEED = 4450


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def preflight():
    """Verify locked inputs and align on test IDs before opening the label column."""
    summary_file = DATA_DIR / "summary.json"
    summary = read_json(summary_file)
    for name in ("splits.csv", "samples.csv"):
        require(sha256(DATA_DIR / name) == summary["sha256"][name], f"Manifest changed: {name}")
    split = pd.read_csv(DATA_DIR / "splits.csv", usecols=["post_id", "split", "body_tokens"])
    require(split.post_id.is_unique, "Duplicate manifest IDs")
    test = split[split.split == "test"].set_index("post_id").sort_index()
    n_val = int((split.split == "validation").sum())
    base_lock = OUTPUTS / "tfidf_validation" / "lock.json"
    target = read_json(base_lock)["target_macro_f1"]
    counts = pd.read_csv(DATA_DIR / "samples.csv").groupby(["budget", "seed"]).size()
    n_classes = len(summary["topics_by_label"])
    predictions, selection, hashes = {}, {}, {}
    prefix_hashes = {}
    for method in METHODS:
        validation = OUTPUTS / f"{method}_validation"
        export = OUTPUTS / f"{method}_test_predictions"
        lock_path, pred_path = validation / "lock.json", export / "predictions.csv"
        lock = read_json(lock_path)
        run = read_json(export / "run.json")
        audit = read_json(export / "audit.json")
        lock_hash, pred_hash = sha256(lock_path), sha256(pred_path)
        require(run["validation_lock_sha256"] == audit["validation_lock_sha256"] == lock_hash,
                f"Lock mismatch for {method}")
        require(run["predictions_sha256"] == audit["predictions_sha256"] == pred_hash,
                f"Export mismatch for {method}")
        require(lock["data_summary_sha256"] == sha256(summary_file), f"Data mismatch for {method}")
        require(lock["method"] == run["method"] == method and run["split"] == "test",
                f"Method or split mismatch for {method}")
        require(target == lock["target_macro_f1"] == run["target_macro_f1"], f"Target mismatch for {method}")
        if method != "tfidf":
            require(lock["tfidf_lock_sha256"] == sha256(base_lock), f"Baseline lock mismatch for {method}")
        for name, digest in lock["artifacts_sha256"].items():
            require(sha256(validation / name) == digest, f"Validation artifact changed: {method}/{name}")
        if method == "tfidf":
            scores = pd.read_csv(validation / "conditions.csv", float_precision="round_trip")
            reference = scores[(scores.budget == 25) & (scores.cap == 192)]
            require(sorted(reference.seed) == list(SAMPLE_SEEDS) and mean(reference.macro_f1) == target,
                    "Locked target differs from its three pre-specified validation scores")

        expected = {(b, s, 192) for b in BUDGETS for s in SAMPLE_SEEDS}
        if method in MAIN:
            expected.update((10, s, 48) for s in SAMPLE_SEEDS)
        chosen = pd.DataFrame(lock["selection"]).set_index(KEY, verify_integrity=True).best_C.sort_index()
        actual = pd.DataFrame(run["conditions"]).set_index(KEY, verify_integrity=True).sort_index()
        require(set(chosen.index) == expected and chosen.equals(actual.best_C), f"Selection mismatch for {method}")
        require(actual.validation_replay_count.eq(n_val).all(), f"Incomplete validation replay for {method}")
        frame = pd.read_csv(pred_path)
        require(set(frame) == {"post_id", "method", "split", "text_sha256", "y_pred", *KEY},
                f"Unexpected columns in {method} blind export")
        require(frame.method.eq(method).all() and frame.split.eq("test").all(), f"Mixed rows for {method}")
        require(frame.y_pred.isin(range(n_classes)).all(), f"Invalid class prediction for {method}")
        groups = frame.groupby(KEY)
        require(set(groups.groups) == expected, f"Incomplete prediction conditions for {method}")
        for (budget, seed, cap), group in groups:
            rows = group.set_index("post_id", verify_integrity=True).sort_index()
            require(rows.index.equals(test.index), f"Test IDs differ for {method}/{budget}/{seed}/{cap}")
            reference_hashes = prefix_hashes.setdefault(cap, rows.text_sha256)
            require(rows.text_sha256.equals(reference_hashes), f"Prefixes differ for {method}/{budget}/{seed}/{cap}")
            key = (method, budget, seed, cap)
            predictions[key] = rows.y_pred.to_numpy(dtype=int)
            selection[key] = chosen.loc[(budget, seed, cap)]
        hashes[method] = {"validation_lock_sha256": lock_hash, "blind_predictions_sha256": pred_hash,
                          "conditions": len(actual), "rows": len(frame)}
    shortened = test.body_tokens.gt(48)
    require(shortened.equals(prefix_hashes[192].ne(prefix_hashes[48])),
            "Manifest lengths disagree with shortened-prefix hashes")
    return test, n_val, counts, predictions, selection, target, summary, hashes


def write_csv(stage, name, frame):
    pd.DataFrame(frame).to_csv(stage / name, index=False, lineterminator="\n")


def compare_lengths(stage, scores, predictions, test, y, topics):
    pairs, cases = [], []
    for method in MAIN:
        for seed in SAMPLE_SEEDS:
            short = predictions[method, 10, seed, 48]
            long = predictions[method, 10, seed, 192]
            a, b = (scores.loc[(method, 10, seed, cap)] for cap in (48, 192))
            correct_short, correct_long = short == y, long == y
            pairs.append(dict(method=method, budget=10, seed=seed, n_train=int(a.n_train),
                              n_test=len(y), macro_f1_48=a.macro_f1, macro_f1_192=b.macro_f1,
                              macro_f1_delta=b.macro_f1-a.macro_f1, accuracy_delta=b.accuracy-a.accuracy,
                              gained_at_192=int((~correct_short & correct_long).sum()),
                              lost_at_192=int((correct_short & ~correct_long).sum())))
            if seed == 0:
                # One stable, inspectable example per direction with additional words available.
                for direction, mask in (("gained_at_192", ~correct_short & correct_long),
                                        ("lost_at_192", correct_short & ~correct_long)):
                    subset = test[mask & test.body_tokens.between(49, 192)]
                    if subset.empty:
                        continue
                    distance = (subset.body_tokens - subset.body_tokens.median()).abs()
                    post_id = distance.idxmin()  # tie on distance: first sorted post ID
                    i = test.index.get_loc(post_id)
                    cases.append(dict(method=method, budget=10, seed=seed, direction=direction,
                                      post_id=post_id, body_tokens=test.loc[post_id, "body_tokens"],
                                      true_topic=topics[y[i]], topic_48=topics[short[i]], topic_192=topics[long[i]]))
    pairs = pd.DataFrame(pairs)
    write_csv(stage, "length_by_seed.csv", pairs)
    grouped = pairs.groupby(["method", "budget", "n_train", "n_test"], as_index=False).agg(
        macro_f1_48=("macro_f1_48", "mean"), macro_f1_192=("macro_f1_192", "mean"),
        macro_f1_delta_mean=("macro_f1_delta", "mean"), macro_f1_delta_sd=("macro_f1_delta", "std"),
        accuracy_delta_mean=("accuracy_delta", "mean"))
    grouped["n_shortened"] = int(test.body_tokens.gt(48).sum())
    grouped["share_shortened"] = grouped["n_shortened"] / len(test)
    write_csv(stage, "length_summary.csv", grouped)
    write_csv(stage, "length_examples.csv", cases)


def paired_intervals(stage, scores, predictions, truth, n_classes):
    """Each draw gives every condition the same multiplicity for each test post."""
    keys = list(predictions)
    cells = [truth * n_classes + predictions[k] for k in keys]
    n = len(truth)
    # Collapse repeated identical predictions (e.g. the three full-budget seeds).
    unique = {}
    for index, values in enumerate(cells):
        unique.setdefault(values.tobytes(), []).append(index)
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.empty((BOOTSTRAPS, len(keys)))
    for r in range(BOOTSTRAPS):
        weights = np.bincount(rng.integers(n, size=n), minlength=n).astype(float)
        for indices in unique.values():
            matrix = np.bincount(cells[indices[0]], weights=weights,
                                 minlength=n_classes**2).reshape(n_classes, n_classes)
            denom = matrix.sum(axis=1) + matrix.sum(axis=0)
            per_class = np.divide(2 * matrix.diagonal(), denom, out=np.zeros(n_classes), where=denom > 0)
            draws[r, indices] = per_class.mean()
    order = {key: i for i, key in enumerate(keys)}
    rows = []
    for budget in BUDGETS:
        comparisons = [("minilm", 192, "tfidf", 192), ("tfidf_sublinear", 192, "tfidf", 192),
                       ("tfidf_minilm_l6", 192, "minilm", 192), ("tfidf_minilm_l6", 192, "tfidf", 192)]
        if budget == 10:
            comparisons.extend([(m, 192, m, 48) for m in MAIN] + [("minilm", 48, "tfidf", 48)])
        for a, ca, b, cb in comparisons:
            ka = [(a, budget, s, ca) for s in SAMPLE_SEEDS]
            kb = [(b, budget, s, cb) for s in SAMPLE_SEEDS]
            diff = draws[:, [order[k] for k in ka]] - draws[:, [order[k] for k in kb]]
            low, high = np.quantile(diff.mean(axis=1), [0.025, 0.975])
            delta = mean(scores.loc[i, "macro_f1"] - scores.loc[j, "macro_f1"] for i, j in zip(ka, kb))
            rows.append(dict(method_a=a, cap_a=ca, method_b=b, cap_b=cb, budget=budget,
                             macro_f1_delta=delta, ci_low=low, ci_high=high))
    write_csv(stage, "paired_bootstrap.csv", rows)


def evaluate(stage):
    test, n_val, counts, predictions, selection, target, summary, hashes = preflight()
    print("Verified all four blind exports. Joining test labels by post_id.", flush=True)
    labels = pd.read_csv(DATA_DIR / "splits.csv", usecols=["post_id", "label"]).set_index("post_id")
    y = labels.loc[test.index, "label"].to_numpy()
    topics = summary["topics_by_label"]
    require(set(y) == set(range(len(topics))), "Unexpected test label set")

    records = []
    for key, pred in predictions.items():
        method, budget, seed, cap = key
        records.append(dict(method=method, budget=budget, seed=seed, cap=cap,
                            n_train=counts.loc[(budget, seed)], n_test=len(y), best_C=selection[key],
                            macro_f1=f1_score(y, pred, labels=range(len(topics)), average="macro", zero_division=0),
                            accuracy=accuracy_score(y, pred)))
    frame = pd.DataFrame(records)
    write_csv(stage, "conditions.csv", frame)
    curve = frame[frame.cap == 192].groupby(["method", "budget", "n_train"], as_index=False).agg(
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"))
    write_csv(stage, "learning_curve.csv", curve)
    targets = []
    for method in METHODS:
        reached = curve[(curve.method == method) & (curve.macro_f1_mean >= target)].sort_values("n_train")
        entry = dict(method=method, target_macro_f1=target, reached=not reached.empty, n_validation=n_val,
                     budget=None, n_train=None, n_total_labels=None, macro_f1_mean=None)
        if not reached.empty:
            first = reached.iloc[0]
            entry.update(budget=int(first.budget), n_train=int(first.n_train),
                         n_total_labels=int(first.n_train)+n_val, macro_f1_mean=first.macro_f1_mean)
        targets.append(entry)
    write_csv(stage, "target_budgets.csv", targets)
    base, frozen = targets[:2]
    savings = None
    if base["reached"] and frozen["reached"]:
        difference = base["n_train"] - frozen["n_train"]
        savings = dict(training_labels_saved=difference, fraction_of_tfidf_training_labels=difference/base["n_train"],
                       fraction_of_tfidf_total_labels=difference/base["n_total_labels"])
    scores = frame.set_index(["method", *KEY])
    compare_lengths(stage, scores, predictions, test, y, topics)
    paired_intervals(stage, scores, predictions, y, len(topics))
    audit = dict(split="official test", n_test=len(test), n_validation=n_val, conditions=len(scores),
                 scored_rows=sum(len(p) for p in predictions.values()), n_classes=len(topics),
                 target_macro_f1=target, main_comparison=savings, verified_inputs=hashes,
                 data_manifest_sha256={f: summary["sha256"][f] for f in ("splits.csv", "samples.csv")},
                 bootstrap=dict(replicates=BOOTSTRAPS, seed=BOOT_SEED, interval="pointwise 95% percentile",
                                unit="test post_id, uniform with replacement, shared across all seeds and conditions",
                                estimator="mean of three within-seed differences in 20-class Macro-F1",
                                scope="test-post sampling conditional on the frozen training runs"),
                 standard_deviation="sample SD across the three shared subset seeds, ddof=1")
    (stage / "evaluation.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS / "final_evaluation")
    output = parser.parse_args().output_dir.resolve()
    if output.exists():
        parser.error(f"Results already exist in {output}. Use a fresh --output-dir to replay.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "evaluation"
        stage.mkdir()
        evaluate(stage)
        stage.rename(output)
    print(f"Saved official scores to {output}")


if __name__ == "__main__":
    main()
