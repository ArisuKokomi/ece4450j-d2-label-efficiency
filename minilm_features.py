"""Frozen MiniLM features shared across seeds and label budgets."""

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from prepare_data import CAPS, MODEL, REVISION


DIMENSION = 384


def _encode_new(texts, *, cap, model_cache, batch_size, offline, model_name, model_revision):
    import torch
    from transformers import AutoModel, AutoTokenizer

    options = dict(revision=model_revision, cache_dir=model_cache, local_files_only=offline, token=False)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, **options)
    model = AutoModel.from_pretrained(model_name, use_safetensors=True, **options)
    if model.config.hidden_size != DIMENSION:
        raise ValueError(f"Expected a {DIMENSION}-dimensional MiniLM model, got {model.config.hidden_size}.")
    model.to(device="cpu", dtype=torch.float32).eval().requires_grad_(False)
    max_length = cap + tokenizer.num_special_tokens_to_add(pair=False)
    vectors = np.empty((len(texts), DIMENSION), dtype=np.float32)
    with torch.inference_mode():
        start = perf_counter()
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset:offset + batch_size]
            inputs = tokenizer(batch, padding=True, truncation=False, return_tensors="pt")
            if inputs["input_ids"].shape[1] > max_length:
                raise ValueError(f"Shared input exceeds its declared {cap}-token body cap.")
            states = model(**inputs).last_hidden_state
            # The pinned model pools every non-padding token, including CLS and SEP.
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (states * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            vectors[offset:offset + len(batch)] = torch.nn.functional.normalize(pooled, dim=1).numpy()
        seconds = perf_counter() - start
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5, rtol=0):
        raise ValueError("MiniLM produced a non-finite or non-unit vector.")
    return vectors, {
        "encoding_seconds": seconds,
        "posts_encoded": len(texts),
        "batch_size": batch_size,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    }


def encode_inputs(texts: pd.Series, *, cap: int, cache_dir: Path, model_cache: Path,
                  batch_size: int = 32, offline: bool = True, model_name: str = MODEL,
                  model_revision: str = REVISION) -> tuple[np.ndarray, dict]:
    """Return float32 unit vectors in input order and wall-clock encoding provenance.

    Cache identity includes the model and tokenizer revision, library versions,
    pooling, cap, post ID and UTF-8 text digest. Each vector links to the
    original timed encoding pass, even if this invocation uses only cache hits.
    """
    if cap not in CAPS or batch_size < 1:
        raise ValueError(f"Expected a cap in {CAPS} and a positive batch size.")
    if not texts.index.is_unique or not all(isinstance(key, str) for key in texts.index):
        raise ValueError("MiniLM inputs need unique string post IDs.")
    if not all(isinstance(text, str) for text in texts):
        raise ValueError("MiniLM inputs must contain strings, including empty bodies.")

    config = {
        "model": model_name, "revision": model_revision, "cap": cap, "embedding_dim": DIMENSION,
        "pooling": "attention_mask_mean_then_l2", "dtype": "float32", "device": "cpu",
        "versions": {lib: version(lib) for lib in ("torch", "transformers", "tokenizers")},
    }
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()
    text_hashes = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"minilm_{cap}.sqlite3"
    result = np.empty((len(texts), DIMENSION), dtype=np.float32)
    passes_used = Counter()
    missing = []
    seconds = 0.0
    # A single transaction publishes the vectors together with their recorded timing.
    # Concurrent runs then recheck the committed rows before deciding what to encode.
    with closing(sqlite3.connect(cache_file, timeout=1800)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS encoding_passes (
            id INTEGER PRIMARY KEY, details TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS embeddings (
            signature TEXT NOT NULL, post_id TEXT NOT NULL, text_sha256 TEXT NOT NULL,
            pass_id INTEGER NOT NULL REFERENCES encoding_passes(id), vector BLOB NOT NULL,
            PRIMARY KEY (signature, post_id, text_sha256))""")
        for i, (post_id, digest) in enumerate(zip(texts.index, text_hashes)):
            row = db.execute("""SELECT pass_id, vector FROM embeddings
                WHERE signature=? AND post_id=? AND text_sha256=?""",
                (signature, post_id, digest)).fetchone()
            if row is None:
                missing.append(i)
            else:
                result[i] = np.frombuffer(row[1], dtype="<f4")
                passes_used[row[0]] += 1

        if missing:
            new_vectors, timing = _encode_new(
                texts.iloc[missing].tolist(), cap=cap, model_cache=model_cache,
                batch_size=batch_size, offline=offline, model_name=model_name, model_revision=model_revision,
            )
            seconds = timing["encoding_seconds"]
            pass_id = db.execute("INSERT INTO encoding_passes(details) VALUES (?)",
                                 (json.dumps({**config, **timing}),)).lastrowid
            result[missing] = new_vectors
            db.executemany("INSERT INTO embeddings VALUES (?, ?, ?, ?, ?)", (
                (signature, texts.index[i], text_hashes[i], pass_id, vector.astype("<f4", copy=False).tobytes())
                for i, vector in zip(missing, new_vectors)
            ))
            passes_used[pass_id] = len(missing)

        history = []
        for pass_id, count in sorted(passes_used.items()):
            row = db.execute("SELECT details FROM encoding_passes WHERE id=?", (pass_id,)).fetchone()
            history.append({**json.loads(row[0]), "pass_id": pass_id, "posts_used": count})
        if not np.allclose(np.linalg.norm(result, axis=1), 1.0, atol=1e-5, rtol=0):
            raise ValueError(f"Invalid embedding in {cache_file}.")
    return result, {
        **config, "batch_size": batch_size, "posts_requested": len(texts),
        "cache_hits": len(texts) - len(missing), "posts_encoded": len(missing),
        "encoding_seconds": seconds, "original_encoding_passes": history,
        "cache_file": cache_file.name,
    }
