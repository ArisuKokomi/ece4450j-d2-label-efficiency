"""Prepare the shared D2 split, nested label budgets and MiniLM text prefixes."""

import argparse
import gzip
import hashlib
import json
import platform
import shutil
from importlib.metadata import version
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "prepared"
CACHE_DIR = ROOT / ".cache"
REMOVE = ("headers", "footers", "quotes")
VALIDATION_FRACTION = 0.15
SPLIT_SEED = 42
SAMPLE_SEEDS = (0, 1, 2)
BUDGETS = (5, 10, 25, 50, 100)
CAPS = (48, 192)
SPLITS = ("train_pool", "validation", "test")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ARCHIVE_URL = "https://people.csail.mit.edu/jrennie/20Newsgroups/20news-bydate.tar.gz"
ARCHIVE_SHA256 = "8f1b2514ca22a5ade8fbb9cfa5727df95fa587f4c87b786e15c759fa66d95610"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_official_train(cache, options):
    try:
        return fetch_20newsgroups(subset="train", **options)
    except (URLError, TimeoutError):
        # scikit-learn 1.6 also accepts the verified original archive at this location.
        archive = cache / "20news_home" / "20news-bydate.tar.gz"
        archive.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as scratch:
            download = Path(scratch) / archive.name
            with urlopen(ARCHIVE_URL, timeout=60) as response, download.open("wb") as file:
                shutil.copyfileobj(response, file)
            if sha256(download) != ARCHIVE_SHA256:
                raise ValueError("The original 20 Newsgroups archive failed its SHA-256 check.")
            download.replace(archive)
        return fetch_20newsgroups(subset="train", **options)


def load_posts(cache, offline):
    options = dict(data_home=cache, remove=REMOVE, shuffle=False, download_if_missing=not offline)
    if offline:
        train = fetch_20newsgroups(subset="train", **options)
    else:
        cache.mkdir(parents=True, exist_ok=True)
        # The first download extracts and then removes a shared temporary dataset directory.
        with FileLock(str(cache / "20news.lock")):
            train = fetch_official_train(cache, options)
    test = fetch_20newsgroups(subset="test", data_home=cache, remove=REMOVE,
                              shuffle=False, download_if_missing=False)
    if ((len(train.data), len(test.data)) != (11314, 7532)
            or train.target_names != test.target_names):
        raise ValueError("Unexpected official dataset size or topic mapping.")

    rows = []
    for source, dataset in (("train", train), ("test", test)):
        split = "train_pool" if source == "train" else "test"
        for filename, label, body in zip(dataset.filenames, dataset.target, dataset.data):
            # The cached filename can use either Windows or POSIX path separators.
            path = PureWindowsPath(filename)
            post_id = f"{source}/{path.parent.name}/{path.name}"
            rows.append((post_id, int(label), split, body))
    posts = pd.DataFrame(rows, columns=["post_id", "label", "split", "body"])
    posts = posts.set_index("post_id", verify_integrity=True).sort_index()
    official_train = posts.loc[posts["split"] == "train_pool"]
    _, validation_ids = train_test_split(
        official_train.index,
        test_size=VALIDATION_FRACTION,
        stratify=official_train["label"],
        random_state=SPLIT_SEED,
    )
    posts.loc[validation_ids, "split"] = "validation"
    if not (posts.groupby("split")["label"].nunique().reindex(SPLITS) == 20).all():
        raise ValueError("Every split must contain all 20 topics.")
    posts["empty_body"] = posts["body"].str.strip().eq("")
    return posts, train.target_names


def make_samples(posts):
    pool = posts.loc[posts["split"] == "train_pool"]
    classes = [group.index.to_numpy() for _, group in pool.groupby("label", sort=True)]
    sizes = np.array([len(ids) for ids in classes])
    quotas = {}
    for budget in BUDGETS:
        # Round the total half up. Distribute leftover places by largest remainder,
        # breaking ties in ascending label order. All seeds use the same quotas.
        target = (len(pool) * budget + 50) // 100
        counts, remainders = np.divmod(sizes * budget, 100)
        order = np.argsort(-remainders, kind="stable")
        counts[order[:target - counts.sum()]] += 1
        quotas[budget] = counts

    rows = []
    for seed in SAMPLE_SEEDS:
        rng = np.random.default_rng(seed)
        shuffled = [rng.permutation(ids) for ids in classes]
        previous = set()
        for budget, counts in quotas.items():
            chosen = {post_id for ids, n in zip(shuffled, counts) for post_id in ids[:n]}
            if len(chosen) != counts.sum() or not previous.issubset(chosen):
                raise ValueError(f"Invalid count or nesting at seed {seed}, budget {budget}.")
            rows.extend((post_id, seed, budget) for post_id in sorted(chosen))
            previous = chosen
        if previous != set(pool.index):
            raise ValueError(f"The 100% budget does not cover the training pool for seed {seed}.")
    return pd.DataFrame(rows, columns=["post_id", "seed", "budget"])


def text_prefix(body, offsets, cap):
    """Keep the original string through the last allowed token, including leading space."""
    if len(offsets) <= cap:
        return body
    return body[:offsets[cap - 1][1]]


def write_prefixes(path, posts, tokenizer):
    options = dict(
        add_special_tokens=False, return_attention_mask=False, return_token_type_ids=False,
        truncation=False, padding=False, verbose=False,
    )
    lengths = []
    with path.open("wb") as raw, gzip.GzipFile(
        filename="", fileobj=raw, mode="wb", compresslevel=6, mtime=0,
    ) as stream:
        for start in range(0, len(posts), 64):
            batch = posts.iloc[start:start + 64]
            bodies = batch["body"].tolist()
            encoded = tokenizer(bodies, return_offsets_mapping=True, **options)
            full_ids = encoded["input_ids"]
            lengths.extend(len(ids) for ids in full_ids)
            records = [{"post_id": post_id} for post_id in batch.index]
            for cap in CAPS:
                prefixes = [
                    text_prefix(body, offsets, cap)
                    for body, offsets in zip(bodies, encoded["offset_mapping"])
                ]
                actual_ids = tokenizer(prefixes, **options)["input_ids"]
                for record, prefix, actual, original in zip(records, prefixes, actual_ids, full_ids):
                    if actual != original[:cap]:
                        raise ValueError(f"Token mismatch for {record['post_id']} at cap {cap}.")
                    record[f"text_{cap}"] = prefix
            for record in records:
                line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                stream.write(line.encode("utf-8"))
    return lengths


def prepare(stage, cache, offline):
    from transformers import AutoTokenizer

    posts, topics = load_posts(cache / "scikit-learn", offline)
    samples = make_samples(posts)
    tokenizer_options = dict(
        revision=REVISION, use_fast=True, token=False, cache_dir=cache / "huggingface",
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, **tokenizer_options)
    except OSError:
        if offline:
            raise
        tokenizer = AutoTokenizer.from_pretrained(MODEL, **tokenizer_options)
    if not tokenizer.is_fast:
        raise ValueError("The shared prefixes require a tokenizer with character offsets.")

    posts["body_tokens"] = 0
    for split in SPLITS:
        selection = posts.loc[posts["split"] == split]
        lengths = write_prefixes(stage / f"prefixes_{split}.jsonl.gz", selection, tokenizer)
        posts.loc[selection.index, "body_tokens"] = lengths
    posts[["label", "split", "empty_body", "body_tokens"]].to_csv(
        stage / "splits.csv", lineterminator="\n",
    )
    samples.to_csv(stage / "samples.csv", index=False, lineterminator="\n")
    packages = ("numpy", "pandas", "scikit-learn", "transformers", "tokenizers")
    versions = {name: version(name) for name in packages}
    summary = {
        "dataset": "20 Newsgroups by date", "archive_url": ARCHIVE_URL,
        "archive_sha256": ARCHIVE_SHA256, "remove": REMOVE, "topics_by_label": topics,
        "validation_fraction": VALIDATION_FRACTION, "split_seed": SPLIT_SEED,
        "sampling_seeds": SAMPLE_SEEDS, "budget_percent": BUDGETS,
        "tokenizer": MODEL, "revision": REVISION, "caps_excluding_special_tokens": CAPS,
        "split_counts": posts["split"].value_counts().to_dict(),
        "empty_bodies": posts.groupby("split")["empty_body"].sum().to_dict(),
        "counts_by_seed_and_budget": samples.groupby(["seed", "budget"]).size().unstack().to_dict("index"),
        "versions": {"python": platform.python_version(), **versions},
        "sha256": {path.name: sha256(path) for path in sorted(stage.iterdir())},
    }
    (stage / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    return summary


def load_inputs(split, *, seed=0, budget=10, cap=192, data_dir=DATA_DIR):
    """Read one condition for either classifier, joining on post_id and preserving empty strings."""
    if split not in SPLITS or cap not in CAPS:
        raise ValueError(f"Choose a split from {SPLITS} and a token cap from {CAPS}.")
    directory = Path(data_dir)
    splits = pd.read_csv(directory / "splits.csv", usecols=["post_id", "label", "split"])
    labels = splits.loc[splits["split"] == split].set_index("post_id", verify_integrity=True)
    with gzip.open(directory / f"prefixes_{split}.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = ((r["post_id"], r[f"text_{cap}"]) for r in map(json.loads, stream))
        texts = pd.DataFrame(rows, columns=["post_id", "text"]).set_index("post_id", verify_integrity=True)
    if set(texts.index) != set(labels.index):
        raise ValueError(f"Text and label IDs differ in the {split} split.")
    inputs = labels[["label"]].join(texts, validate="one_to_one")
    if split == "train_pool":
        samples = pd.read_csv(directory / "samples.csv")
        ids = samples.loc[(samples["seed"] == seed) & (samples["budget"] == budget), "post_id"]
        if ids.empty or not ids.is_unique:
            raise ValueError(f"Missing or duplicate training IDs for seed {seed}, budget {budget}.")
        inputs = inputs.loc[ids]
    return inputs.sort_index()


def publish_prepared(stage, output):
    """Restore missing prefix files only after checking the complete published manifest."""
    if output.is_dir() and not any(output.iterdir()):
        output.rmdir()
    try:
        stage.rename(output)
        return
    except OSError:
        if not output.is_dir():
            raise

    saved_path = output / "summary.json"
    if not saved_path.is_file():
        raise FileExistsError(f"No data manifest in {output}. Use a fresh --output-dir.")
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    rebuilt = json.loads((stage / "summary.json").read_text(encoding="utf-8"))
    # Keep the published machine's provenance and the exact summary bytes used by lock.json.
    if {k: v for k, v in saved.items() if k != "versions"} != {
        k: v for k, v in rebuilt.items() if k != "versions"
    }:
        raise ValueError("Rebuilt data or protocol differs from the published summary.json.")
    missing = []
    prefix_names = {f"prefixes_{split}.jsonl.gz" for split in SPLITS}
    for name, expected in saved["sha256"].items():
        target = output / name
        if name in prefix_names and not target.exists():
            missing.append(name)
        elif not target.is_file() or sha256(target) != expected:
            raise ValueError(f"Published file is missing or has a different SHA-256: {target}")
    for name in missing:
        (stage / name).replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--offline", action="store_true", help="Use the local dataset and tokenizer caches.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".prepare-") as scratch:
        stage = Path(scratch) / "prepared"
        stage.mkdir()
        summary = prepare(stage, args.cache_dir.resolve(), args.offline)
        publish_prepared(stage, output)
    print(f"Verified shared inputs in {output}")
    print("Posts per split:", summary["split_counts"])
    print("Empty bodies:", summary["empty_bodies"])
    print("Training counts by budget (%):", summary["counts_by_seed_and_budget"][SAMPLE_SEEDS[0]])


if __name__ == "__main__":
    main()
