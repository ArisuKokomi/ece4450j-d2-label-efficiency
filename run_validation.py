"""Run the D2 seed-0, 10%-budget, 192-token validation checkpoint."""

import argparse
import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from prepare_data import CACHE_DIR, DATA_DIR, MODEL, REVISION, ROOT, load_inputs
from validation_models import fit_lr_grid, tfidf_features
from verify_validation import verify


SEED, BUDGET, CAP = 0, 10, 192
THREADS, BATCH_SIZE = 4, 32
OUTPUT = ROOT / "outputs" / "validation_seed0_10pct_192"


def cpu_model():
    if os.name == "nt":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as cpu:
            return winreg.QueryValueEx(cpu, "ProcessorNameString")[0].strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")


def input_rows(inputs, split, method, *, budget=BUDGET, seed=SEED, cap=CAP):
    return pd.DataFrame({
        "post_id": inputs.index, "method": method, "split": split,
        "budget": budget, "seed": seed, "cap": cap,
        "text_sha256": [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in inputs["text"]],
    })


def run(stage, embedding_cache, offline):
    import torch
    from minilm_features import encode_inputs

    manifest = DATA_DIR / "summary.json"
    prepared = json.loads(manifest.read_text(encoding="utf-8"))
    if (prepared["tokenizer"], prepared["revision"]) != (MODEL, REVISION):
        raise ValueError("The prepared inputs and encoder must use the same tokenizer revision.")
    for name in ("samples.csv", "splits.csv", "prefixes_train_pool.jsonl.gz", "prefixes_validation.jsonl.gz"):
        if hashlib.sha256((DATA_DIR / name).read_bytes()).hexdigest() != prepared["sha256"][name]:
            raise ValueError(f"Prepared input checksum mismatch: {name}")

    config = {
        "started_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED, "budget": BUDGET, "cap": CAP,
        "split": "validation", "model": MODEL, "revision": REVISION, "cpu": cpu_model(),
        "cpu_threads": THREADS, "torch_interop_threads": torch.get_num_interop_threads(),
        "tokenizer_parallelism": os.environ["TOKENIZERS_PARALLELISM"], "batch_size": BATCH_SIZE,
        "thread_pools": [{k: p[k] for k in ("internal_api", "num_threads")} for p in threadpool_info()],
        "python": platform.python_version(), "os": platform.platform(),
        "versions": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "torch",
                                             "transformers", "tokenizers", "safetensors", "huggingface-hub")},
        "prepared_summary_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    training_rows, prediction_rows, metrics, trials = [], [], {}, {}
    for method in ("tfidf", "minilm"):
        train = load_inputs("train_pool", seed=SEED, budget=BUDGET, cap=CAP)
        validation = load_inputs("validation", cap=CAP)
        if method == "tfidf":
            x_train, x_val, features = tfidf_features(train, validation)
        else:
            texts = pd.concat([train["text"], validation["text"]], verify_integrity=True)
            vectors, features = encode_inputs(texts, cap=CAP, cache_dir=embedding_cache,
                                              model_cache=CACHE_DIR / "huggingface",
                                              batch_size=BATCH_SIZE, offline=offline)
            x_train, x_val = vectors[:len(train)], vectors[len(train):]
        predicted, grid = fit_lr_grid(x_train, train["label"], x_val, validation["label"])
        training_rows.append(input_rows(train, "train_pool", method))
        pred = input_rows(validation, "validation", method)
        pred["y_true"] = validation["label"].to_numpy()
        pred["y_pred"] = predicted
        prediction_rows.append(pred)
        metrics[method] = {
            "best_C": grid["selected_C"], "macro_f1": grid["validation_macro_f1"],
            "accuracy": grid["validation_accuracy"],
        }
        trials[method] = {"features": features, "logistic_regression": grid}
        print(f"{method}: {metrics[method]}", flush=True)

    pd.concat(training_rows).to_csv(stage / "train_inputs.csv", index=False, lineterminator="\n")
    pd.concat(prediction_rows).to_csv(stage / "predictions.csv", index=False, lineterminator="\n")
    write_json(stage / "metrics.json", metrics)
    config["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(stage / "run.json", {"config": config, "methods": trials})
    write_json(stage / "audit.json", verify(stage, data_dir=DATA_DIR))


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--embedding-cache", type=Path, default=ROOT / "data" / "embeddings")
    parser.add_argument("--offline", action="store_true", help="Load model files from the local Hub cache.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        raise SystemExit(f"Run directory already exists: {output}. Verify it with verify_validation.py "
                         "or use --output-dir for a new run.")
    output.parent.mkdir(parents=True, exist_ok=True)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=THREADS), TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "run"
        stage.mkdir()
        run(stage, args.embedding_cache.resolve(), args.offline)
        stage.rename(output)
    print(f"Verified output: {output}")


if __name__ == "__main__":
    main()
