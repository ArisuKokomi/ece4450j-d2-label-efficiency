"""Pair the frozen validation predictions for the D2 length and error analyses."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/prepared"
OUT = ROOT / "outputs"
MAIN = ("tfidf", "minilm")
METHODS = (*MAIN, "tfidf_sublinear", "tfidf_minilm_l6")
BINS = ["empty", "1-48", "49-192", ">192"]
KEY = ["budget", "seed", "cap", "post_id"]
OUTCOMES = ["both_correct", "tfidf_only", "minilm_only", "both_wrong"]
DISPLAY = {"tfidf": "TF-IDF", "minilm": "MiniLM L6"}

# Six cases from the teammates' pre-test examples, followed by two deterministic
# length-disagreement cases. Each excerpt uses a contiguous run of words.
CASES = [
    (10, "train/sci.med/58976", "a hernia in my right groin was discovered.",
     "The patient describes surgery. The medical topic is recognizable even with varied wording."),
    (10, "train/alt.atheism/53267", "Correction: _hard_ atheism is a faith.",
     "Atheism recurs in a broader discussion of faith. Sublinear TF switches the prediction to Christianity."),
    (100, "train/comp.sys.mac.hardware/51676", "I have a IIsi",
     "SIMMs apply to multiple hardware groups. The IIsi model name points to Mac hardware."),
    (100, "train/rec.autos/103203", "my '90 MX-6.",
     "Tail-light repairs also arise in motorcycle posts. MX-6 identifies the vehicle."),
    (100, "train/comp.sys.mac.hardware/51620", "desktop rebuild",
     "Both single-feature predictions miss the Mac topic. The joined features recover it on this support request."),
    (100, "train/talk.religion.misc/83561", "But Jesus died and took it all upon Him",
     "The language fits both religion groups. Joining lexical features changes a correct L6 call to Christianity."),
    (10, "train/sci.space/60162", "build a space station system",
     "The short prefix is dominated by a residual reply attribution. The longer one names the proposed facility."),
    (10, "train/rec.sport.baseball/104399", "to catch a ball in his gloved hand.",
     "Food poisoning and doctors occur early. The added clause develops the baseball context already hinted at by bat."),
]


def load_validation():
    summary = json.loads((DATA / "summary.json").read_text(encoding="utf-8"))
    topics = summary["topics_by_label"]
    manifest = pd.read_csv(DATA / "splits.csv").query("split == 'validation'").set_index(
        "post_id", verify_integrity=True
    )
    if not manifest.empty_body.equals(manifest.body_tokens.eq(0)):
        raise ValueError("Empty-body flag and wordpiece counts differ.")
    manifest["length_bin"] = pd.cut(manifest.body_tokens, [-1, 0, 48, 192, np.inf], labels=BINS)
    joined = None
    for method in METHODS:
        path = OUT / f"{method}_validation/predictions.csv"
        frame = pd.read_csv(path)
        if not (frame.method.eq(method) & frame.split.eq("validation")).all():
            raise ValueError(f"Unexpected method or split in {path}")
        frame = frame.set_index(KEY, verify_integrity=True).sort_index()
        conditions = [(b, s, 192) for b in summary["budget_percent"] for s in summary["sampling_seeds"]]
        if method in MAIN:
            conditions.extend((10, s, 48) for s in summary["sampling_seeds"])
        expected = pd.MultiIndex.from_tuples(
            [(*c, post) for c in conditions for post in manifest.index], names=KEY
        ).sort_values()
        if not frame.index.equals(expected):
            raise ValueError(f"Validation prediction keys differ in {path}")
        if not frame.y_pred.isin(range(len(topics))).all():
            raise ValueError(f"Unknown topic prediction in {path}")
        if not np.array_equal(frame.y_true, manifest.loc[frame.index.get_level_values("post_id"), "label"]):
            raise ValueError(f"Labels differ from manifest in {path}")
        if joined is None:
            joined = frame[["text_sha256", "y_true"]].copy()
        elif not joined.loc[frame.index, "text_sha256"].equals(frame.text_sha256):
            raise ValueError(f"Prefix mismatch in {path}")
        joined[method] = frame.y_pred
    return joined.reset_index().join(manifest[["length_bin", "body_tokens"]], on="post_id"), topics


def truncation(table, topics, output):
    low = table.query("budget == 10").set_index(["seed", "post_id"]).sort_index()
    long = low.loc[low.cap == 192].copy()
    short = low.loc[low.cap == 48]
    changed = long.text_sha256 != short.text_sha256
    if not np.array_equal(changed, long.body_tokens > 48):
        raise ValueError("Observed prefix changes disagree with the length bins.")
    rows, classes = [], []
    labels = np.arange(len(topics))
    for method in MAIN:
        long["short_prediction"] = short[method]
        for (seed, group), posts in long.groupby(["seed", "length_bin"], observed=True):
            row = dict(method=method, seed=seed, length_bin=group, n_posts=len(posts))
            long_ok = posts[method] == posts.y_true
            short_ok = posts.short_prediction == posts.y_true
            row.update(correct_at_both=int((long_ok & short_ok).sum()),
                       lost_when_shortened=int((long_ok & ~short_ok).sum()),
                       gained_when_shortened=int((~long_ok & short_ok).sum()),
                       wrong_at_both=int((~long_ok & ~short_ok).sum()))
            for cap, predictions in ((192, posts[method]), (48, posts.short_prediction)):
                row[f"accuracy_{cap}"] = (predictions == posts.y_true).mean()
                class_f1 = f1_score(posts.y_true, predictions, labels=labels,
                                    average=None, zero_division=0)
                row[f"macro_f1_{cap}"] = class_f1.mean()
                for label, topic in enumerate(topics):
                    classes.append(dict(method=method, seed=seed, length_bin=group, cap=cap,
                                        topic=topic, support=int((posts.y_true == label).sum()),
                                        predicted=int((predictions == label).sum()), f1=class_f1[label]))
            rows.append(row)
    rates = pd.DataFrame(rows)
    rates.to_csv(output / "length_bins_by_seed.csv", index=False, lineterminator="\n")
    pd.DataFrame(classes).to_csv(output / "length_class_f1.csv", index=False, lineterminator="\n")
    means = rates.drop(columns="seed").groupby(["method", "length_bin"]).mean()
    means.to_csv(output / "length_bins_mean.csv", lineterminator="\n")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.55), sharey=True, layout="constrained")
    for method, ax in zip(MAIN, axes):
        data = means.loc[method].reindex(BINS)
        x = np.arange(len(BINS))
        for cap, offset, color in [(48, -0.19, "#adcddd"), (192, 0.19, "#166888")]:
            bars = ax.bar(x + offset, 100 * data[f"accuracy_{cap}"], .36, color=color, label=f"{cap} tokens")
            ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=1)
        ax.set(xticks=x, xticklabels=[f"{name}\n(n={n:.0f})" for name, n in zip(BINS, data.n_posts)],
               ylim=(0, 100), title=DISPLAY[method], xlabel="Original body length (subword tokens)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[0].legend(frameon=False)
    fig.savefig(output / "length_accuracy.png", dpi=200)
    plt.close(fig)


def method_comparison(table, topics, output):
    data = table.query("cap == 192").copy()
    lexical_ok = data.tfidf == data.y_true
    dense_ok = data.minilm == data.y_true
    data["outcome"] = np.select([lexical_ok & dense_ok, lexical_ok, dense_ok],
                                OUTCOMES[:3], default=OUTCOMES[3])
    groups = ["budget", "seed"]
    counts = data.groupby(groups + ["outcome"]).size().unstack(fill_value=0)[OUTCOMES]
    counts.to_csv(output / "paired_outcomes.csv", lineterminator="\n")
    changes = []
    for reference, candidate in [("tfidf", "tfidf_sublinear"), ("minilm", "tfidf_minilm_l6")]:
        base_ok = data[reference] == data.y_true
        new_ok = data[candidate] == data.y_true
        flips = data.assign(corrected=~base_ok & new_ok, introduced=base_ok & ~new_ok)
        by_seed = flips.groupby(groups)[["corrected", "introduced"]].sum()
        changes.append(by_seed.assign(reference=reference, candidate=candidate))
    pd.concat(changes).to_csv(output / "candidate_transitions.csv", lineterminator="\n")
    data.query("budget in [10,100] and seed == 0")[["post_id", *groups, "cap", "y_true",
        *METHODS, "outcome"]].to_csv(output / "paired_posts.csv", index=False, lineterminator="\n")
    class_scores, confusions = [], []
    labels = np.arange(len(topics))
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True, layout="constrained")
    for (budget, seed), sample in data.groupby(groups):
        for method in MAIN:
            matrix = confusion_matrix(sample.y_true, sample[method], labels=labels)
            scores = f1_score(sample.y_true, sample[method], average=None, labels=labels)
            for topic, f1, support in zip(topics, scores, matrix.sum(axis=1)):
                class_scores.append(dict(budget=budget, seed=seed, method=method, topic=topic,
                                         support=support, f1=f1))
            if budget in (10, 100):
                for true, pred in np.ndindex(matrix.shape):
                    confusions.append(dict(method=method, budget=budget, seed=seed, true=topics[true],
                                           predicted=topics[pred], n=matrix[true, pred],
                                           row_fraction=matrix[true, pred] / matrix[true].sum()))
    class_frame = pd.DataFrame(class_scores)
    class_frame.to_csv(output / "class_f1_by_seed.csv", index=False, lineterminator="\n")
    pd.DataFrame(confusions).to_csv(output / "confusion_by_seed.csv", index=False, lineterminator="\n")
    matrices = pd.DataFrame(confusions).groupby(["budget", "method", "true", "predicted"]).row_fraction.mean()
    for row, budget in enumerate((10, 100)):
        for col, method in enumerate(MAIN):
            matrix = matrices.loc[(budget, method)].unstack().reindex(index=topics, columns=topics)
            ax = axes[row, col]
            heatmap = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
            ax.set_title(f"{DISPLAY[method]}   |   {budget}% labels")
            ax.set_xticks(labels, labels=labels, fontsize=8)
            ax.set_yticks(labels, labels=[f"{i}  {t}" for i, t in enumerate(topics)], fontsize=8)
            if row == 1:
                ax.set_xlabel("Predicted topic ID")
    fig.colorbar(heatmap, ax=axes, label="Share of the true topic", shrink=.75)
    fig.savefig(output / "confusion_matrices.png", dpi=180)
    plt.close(fig)


    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.2, 6.4), layout="constrained")
    means = class_frame.groupby(["budget", "method", "topic"]).f1.mean()
    for ax, budget in zip(axes, (10, 100)):
        for method, offset, marker, color in [("tfidf", -.1, "o", "#126887"), ("minilm", .1, "D", "#b25622")]:
            ax.scatter(means.loc[(budget, method)].reindex(topics), labels + offset, marker=marker,
                       color=color, s=22, label=DISPLAY[method])
        ax.set(xlim=(0, 1), yticks=labels, yticklabels=topics, xlabel="Mean validation F1",
               title=f"{budget}% labels")
        ax.grid(axis="x", color=".9")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(output / "class_f1.png", dpi=180)
    plt.close(fig)


def export_cases(table, topics, output):
    keyed = table.set_index(KEY)
    spans = DATA / "prefixes_validation.jsonl.gz"
    texts = {}
    if spans.is_file():
        with gzip.open(spans, "rt", encoding="utf-8") as f:
            texts = {r["post_id"]: r for r in map(json.loads, f)}
    rows = []
    for budget, post, excerpt, interpretation in CASES:
        full = keyed.loc[(budget, 0, 192, post)]
        row = dict(post_id=post, budget=budget, seed=0, cap=192, y_true=topics[full.y_true],
                   text_sha256=full.text_sha256, excerpt=excerpt, interpretation=interpretation)
        row.update({m: topics[int(full[m])] for m in METHODS})
        if budget == 10:
            short = keyed.loc[(budget, 0, 48, post)]
            row.update({f"{m}_at_48": topics[int(short[m])] for m in MAIN})
        if texts:
            original = texts[post]["text_192"]
            if (hashlib.sha256(original.encode()).hexdigest() != full.text_sha256
                    or excerpt not in " ".join(original.split())):
                raise ValueError(f"Case excerpt differs from its locked validation input: {post}")
        rows.append(row)
    pd.DataFrame(rows).to_csv(output / "cases.csv", index=False, lineterminator="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT / "validation_diagnostics")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table, topics = load_validation()
    truncation(table, topics, args.output_dir)
    method_comparison(table, topics, args.output_dir)
    export_cases(table, topics, args.output_dir)
    print(f"Paired {len(table):,} main-method validation post-condition keys.")


if __name__ == "__main__":
    main()
