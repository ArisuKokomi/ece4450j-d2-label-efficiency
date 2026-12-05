"""Measure single-CPU, fixed-thread compute timings across formal, L12, and Plan B pipelines."""

import argparse
import json
import os
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from threadpoolctl import threadpool_limits

from experiments.minilm_l12 import MODEL_NAME as L12_MODEL, MODEL_REVISION as L12_REVISION
from experiments.plan_b_candidates import SUBLINEAR_TFIDF_OPTIONS
from experiments.tfidf_feature_ablation import fit_tfidf_variant
from export_tfidf import read_test_texts
from minilm_features import encode_inputs
from prepare_data import CACHE_DIR, CAPS, DATA_DIR, MODEL, REVISION, ROOT, sha256
from run_minilm import conditions_at, protocol, read_json, training_ids_at
from run_validation import BATCH_SIZE, THREADS, cpu_model, write_json
from validation_models import TFIDF_OPTIONS, fit_lr_candidate, fit_lr_grid, fit_tfidf
from verify_tfidf import CONDITIONS as ALL_CONDITIONS, close, reference_data, require


OUTPUT = ROOT / "outputs" / "same_machine_timing"
ARTIFACT_FILES = ("summary.csv", "encoding_timings.csv", "condition_timings.csv", "run.json")
METHODS = ("tfidf", "minilm", "minilm_l12", "tfidf_sublinear", "tfidf_minilm_l6")


def _load_expected_conditions(path):
    df = pd.read_csv(path, float_precision="round_trip")
    return {
        (int(r["seed"]), int(r["budget"]), int(r["cap"])): r
        for _, r in df.iterrows()
    }


def _sorted_conditions(conds):
    return sorted(conds, key=lambda k: (k[2], k[1], k[0]))


def _measure_encoding(enc_cache, model_tag, model_name, model_revision, cap, split_name, texts, offline):
    """Time genuine first-pass encoding on empty cache, then immediate cache reuse."""
    start_pass1 = perf_counter()
    vecs1, meta1 = encode_inputs(
        texts,
        cap=cap,
        cache_dir=enc_cache,
        model_cache=CACHE_DIR / "huggingface",
        batch_size=BATCH_SIZE,
        offline=offline,
        model_name=model_name,
        model_revision=model_revision,
    )
    wall1 = perf_counter() - start_pass1
    require(meta1["cache_hits"] == 0 and meta1["posts_encoded"] == len(texts),
            f"Expected empty-cache first pass for {model_tag}/{cap}/{split_name}.")

    start_pass2 = perf_counter()
    vecs2, meta2 = encode_inputs(
        texts,
        cap=cap,
        cache_dir=enc_cache,
        model_cache=CACHE_DIR / "huggingface",
        batch_size=BATCH_SIZE,
        offline=offline,
        model_name=model_name,
        model_revision=model_revision,
    )
    wall2 = perf_counter() - start_pass2
    require(meta2["posts_encoded"] == 0 and meta2["cache_hits"] == len(texts),
            f"Expected full cache reuse for {model_tag}/{cap}/{split_name}.")
    require(np.array_equal(vecs1, vecs2), f"Cached vectors differ for {model_tag}/{cap}/{split_name}.")

    row = {
        "model_tag": model_tag,
        "model_name": model_name,
        "model_revision": model_revision,
        "cap": cap,
        "split": split_name,
        "posts_encoded": len(texts),
        "batch_size": BATCH_SIZE,
        "cpu_threads": THREADS,
        "first_pass_seconds": float(meta1["encoding_seconds"]),
        "first_pass_wall_seconds": float(wall1),
        "posts_per_second": float(len(texts) / meta1["encoding_seconds"]),
        "cache_reuse_seconds": float(wall2),
    }
    print(
        f"[encoding] {model_tag:10s} cap={cap:3d} {split_name:9s} ({len(texts):5d} posts): "
        f"first={row['first_pass_seconds']:.2f}s ({row['posts_per_second']:.1f} posts/s), "
        f"reuse={row['cache_reuse_seconds']:.3f}s",
        flush=True,
    )
    return row, pd.DataFrame(vecs2, index=texts.index)


def run(stage, data_dir, offline):
    shared_protocol = protocol(data_dir)
    summary_json = read_json(data_dir / "summary.json")
    members, pool, validation = reference_data(data_dir)
    test_texts = read_test_texts(data_dir, summary_json)

    config = {
        "experiment": "same_machine_timing",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "cpu": cpu_model(),
        "cpu_threads": THREADS,
        "batch_size": BATCH_SIZE,
        "python": platform.python_version(),
        "versions": {
            pkg: version(pkg)
            for pkg in ("numpy", "scipy", "pandas", "scikit-learn", "torch", "transformers", "tokenizers", "threadpoolctl")
        },
        "notes": "Isolated empty embedding cache inside TemporaryDirectory; no test labels accessed.",
    }

    expected = {
        "tfidf": _load_expected_conditions(ROOT / "outputs" / "tfidf_validation" / "conditions.csv"),
        "minilm": _load_expected_conditions(ROOT / "outputs" / "minilm_validation" / "conditions.csv"),
        "minilm_l12": _load_expected_conditions(ROOT / "outputs" / "minilm_l12_validation" / "conditions.csv"),
        "tfidf_sublinear": _load_expected_conditions(ROOT / "outputs" / "tfidf_sublinear_validation" / "conditions.csv"),
        "tfidf_minilm_l6": _load_expected_conditions(ROOT / "outputs" / "tfidf_minilm_l6_validation" / "conditions.csv"),
    }

    enc_rows = []
    vec_store = {}
    with TemporaryDirectory() as tmp_cache:
        cache_dir = Path(tmp_cache)
        for cap in CAPS:
            train_ids = training_ids_at(members, cap)
            tv_texts = pd.concat([pool.loc[train_ids, f"text_{cap}"], validation[f"text_{cap}"]], verify_integrity=True)
            row_tv, vec_tv = _measure_encoding(
                cache_dir, "minilm_l6", MODEL, REVISION, cap, "train_val", tv_texts, offline
            )
            enc_rows.append(row_tv)
            vec_store[("minilm_l6", cap, "train_val")] = vec_tv

            row_te, vec_te = _measure_encoding(
                cache_dir, "minilm_l6", MODEL, REVISION, cap, "test", test_texts[f"text_{cap}"], offline
            )
            enc_rows.append(row_te)
            vec_store[("minilm_l6", cap, "test")] = vec_te

        train_ids_192 = training_ids_at(members, 192)
        l12_tv_texts = pd.concat([pool.loc[train_ids_192, "text_192"], validation["text_192"]], verify_integrity=True)
        row_l12, vec_l12 = _measure_encoding(
            cache_dir, "minilm_l12", L12_MODEL, L12_REVISION, 192, "train_val", l12_tv_texts, offline
        )
        enc_rows.append(row_l12)
        vec_store[("minilm_l12", 192, "train_val")] = vec_l12

    cond_rows = []

    def _run_tfidf_family(method, conds, tfidf_opts, include_dense=False):
        exp_map = expected[method]
        for seed, budget, cap in conds:
            train = pool.loc[members[seed, budget], ["label", f"text_{cap}"]].rename(columns={f"text_{cap}": "text"})
            valid = validation[[f"text_{cap}"]].rename(columns={f"text_{cap}": "text"})
            if tfidf_opts == TFIDF_OPTIONS:
                _, lex_train, lex_val, feat_audit = fit_tfidf(train, valid)
            else:
                _, lex_train, lex_val, feat_audit = fit_tfidf_variant(train, valid, tfidf_opts)

            hstack_val_s = 0.0
            if include_dense:
                tv_df = vec_store[("minilm_l6", cap, "train_val")]
                t0 = perf_counter()
                x_train = hstack([csr_matrix(tv_df.loc[train.index].to_numpy()), lex_train], format="csr")
                x_val = hstack([csr_matrix(tv_df.loc[validation.index].to_numpy()), lex_val], format="csr")
                hstack_val_s = perf_counter() - t0
            else:
                x_train, x_val = lex_train, lex_val

            _, grid = fit_lr_grid(x_train, train["label"], x_val, validation["label"])
            exp_row = exp_map[(seed, budget, cap)]
            require(grid["selected_C"] == exp_row["best_C"], f"{method} best_C mismatch at {(seed, budget, cap)}.")
            close(grid["validation_macro_f1"], float(exp_row["macro_f1"]),
                  f"{method} validation Macro-F1 mismatch at {(seed, budget, cap)}.")

            # Test phase: refit vectorizer + classifier at selected_C, transform test, predict test.
            if tfidf_opts == TFIDF_OPTIONS:
                vec_refit, lex_refit, _, refit_audit = fit_tfidf(train, valid)
            else:
                vec_refit, lex_refit, _, refit_audit = fit_tfidf_variant(train, valid, tfidf_opts)

            hstack_refit_s = 0.0
            if include_dense:
                tv_df = vec_store[("minilm_l6", cap, "train_val")]
                t0 = perf_counter()
                x_refit = hstack([csr_matrix(tv_df.loc[train.index].to_numpy()), lex_refit], format="csr")
                hstack_refit_s = perf_counter() - t0
            else:
                x_refit = lex_refit

            clf, refit_lr_s = fit_lr_candidate(x_refit, train["label"], grid["selected_C"])

            t0 = perf_counter()
            lex_test = vec_refit.transform(test_texts[f"text_{cap}"])
            test_tf_s = perf_counter() - t0
            if include_dense:
                te_df = vec_store[("minilm_l6", cap, "test")]
                t0 = perf_counter()
                x_test = hstack([csr_matrix(te_df.loc[test_texts.index].to_numpy()), lex_test], format="csr")
                test_tf_s += perf_counter() - t0
            else:
                x_test = lex_test

            t0 = perf_counter()
            _ = clf.predict(x_test)
            test_pred_s = perf_counter() - t0

            cond_rows.append({
                "method": method, "seed": seed, "budget": budget, "cap": cap,
                "n_train": len(train), "n_validation": len(validation), "n_test": len(test_texts),
                "best_C": float(grid["selected_C"]),
                "validation_macro_f1": float(grid["validation_macro_f1"]),
                "feature_val_seconds": float(feat_audit["tfidf_fit_transform_seconds"] + hstack_val_s),
                "hstack_val_seconds": float(hstack_val_s),
                "lr_grid_seconds": float(grid["lr_grid_fit_seconds"]),
                "test_refit_feature_seconds": float(refit_audit["train_fit_transform_seconds"] + hstack_refit_s),
                "test_refit_lr_seconds": float(refit_lr_s),
                "test_transform_seconds": float(test_tf_s),
                "test_predict_seconds": float(test_pred_s),
            })

    def _run_dense_family(method, model_tag, conds, has_test):
        exp_map = expected[method]
        for seed, budget, cap in conds:
            ids = members[seed, budget]
            y_train = pool.loc[ids, "label"]
            tv_df = vec_store[(model_tag, cap, "train_val")]
            x_train = tv_df.loc[ids].to_numpy()
            x_val = tv_df.loc[validation.index].to_numpy()

            _, grid = fit_lr_grid(x_train, y_train, x_val, validation["label"])
            exp_row = exp_map[(seed, budget, cap)]
            require(grid["selected_C"] == exp_row["best_C"], f"{method} best_C mismatch at {(seed, budget, cap)}.")
            close(grid["validation_macro_f1"], float(exp_row["macro_f1"]),
                  f"{method} validation Macro-F1 mismatch at {(seed, budget, cap)}.")

            refit_lr_s = 0.0
            test_pred_s = 0.0
            if has_test:
                clf, refit_lr_s = fit_lr_candidate(x_train, y_train, grid["selected_C"])
                x_test = vec_store[(model_tag, cap, "test")].loc[test_texts.index].to_numpy()
                t0 = perf_counter()
                _ = clf.predict(x_test)
                test_pred_s = perf_counter() - t0

            cond_rows.append({
                "method": method, "seed": seed, "budget": budget, "cap": cap,
                "n_train": len(ids), "n_validation": len(validation),
                "n_test": len(test_texts) if has_test else 0,
                "best_C": float(grid["selected_C"]),
                "validation_macro_f1": float(grid["validation_macro_f1"]),
                "feature_val_seconds": 0.0,
                "hstack_val_seconds": 0.0,
                "lr_grid_seconds": float(grid["lr_grid_fit_seconds"]),
                "test_refit_feature_seconds": 0.0,
                "test_refit_lr_seconds": float(refit_lr_s),
                "test_transform_seconds": 0.0,
                "test_predict_seconds": float(test_pred_s),
            })

    formal_conds = _sorted_conditions(ALL_CONDITIONS)
    conds_192 = conditions_at(192)
    _run_tfidf_family("tfidf", formal_conds, TFIDF_OPTIONS, include_dense=False)
    print("[timing] Completed tfidf (18 conditions)", flush=True)
    _run_dense_family("minilm", "minilm_l6", formal_conds, has_test=True)
    print("[timing] Completed minilm (18 conditions)", flush=True)
    _run_dense_family("minilm_l12", "minilm_l12", conds_192, has_test=False)
    print("[timing] Completed minilm_l12 (15 validation conditions)", flush=True)
    _run_tfidf_family("tfidf_sublinear", conds_192, SUBLINEAR_TFIDF_OPTIONS, include_dense=False)
    print("[timing] Completed tfidf_sublinear (15 conditions)", flush=True)
    _run_tfidf_family("tfidf_minilm_l6", conds_192, TFIDF_OPTIONS, include_dense=True)
    print("[timing] Completed tfidf_minilm_l6 (15 conditions)", flush=True)

    enc_df = pd.DataFrame(enc_rows)
    cond_df = pd.DataFrame(cond_rows)

    def _enc_sum(model_tag, split_name, caps):
        sub = enc_df[(enc_df["model_tag"] == model_tag) & (enc_df["split"] == split_name) & (enc_df["cap"].isin(caps))]
        return float(sub["first_pass_seconds"].sum()), float(sub["cache_reuse_seconds"].sum())

    summary_rows = []
    specs = [
        ("tfidf", None, (48, 192), True),
        ("minilm", "minilm_l6", (48, 192), True),
        ("minilm_l12", "minilm_l12", (192,), False),
        ("tfidf_sublinear", None, (192,), True),
        ("tfidf_minilm_l6", "minilm_l6", (192,), True),
    ]
    for method, enc_tag, caps, has_test in specs:
        sub = cond_df[cond_df["method"] == method]
        tv_enc, tv_reuse = _enc_sum(enc_tag, "train_val", caps) if enc_tag else (0.0, 0.0)
        te_enc, te_reuse = (_enc_sum(enc_tag, "test", caps) if (enc_tag and has_test) else (0.0, 0.0))
        feat_val = float(sub["feature_val_seconds"].sum())
        lr_grid = float(sub["lr_grid_seconds"].sum())
        test_non_enc = float(
            sub["test_refit_feature_seconds"].sum()
            + sub["test_refit_lr_seconds"].sum()
            + sub["test_transform_seconds"].sum()
            + sub["test_predict_seconds"].sum()
        )
        e2e_val = tv_enc + feat_val + lr_grid
        e2e_total = e2e_val + te_enc + test_non_enc
        summary_rows.append({
            "method": method,
            "cpu": config["cpu"],
            "cpu_threads": THREADS,
            "batch_size": BATCH_SIZE,
            "conditions": len(sub),
            "includes_test_pipeline": has_test,
            "first_pass_train_val_encoding_seconds": tv_enc,
            "first_pass_test_encoding_seconds": te_enc,
            "cache_reuse_seconds": tv_reuse + te_reuse,
            "total_feature_val_seconds": feat_val,
            "total_lr_grid_seconds": lr_grid,
            "total_test_refit_transform_predict_seconds": test_non_enc,
            "end_to_end_validation_seconds": e2e_val,
            "end_to_end_total_seconds": e2e_total,
        })

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(stage / "summary.csv", index=False, lineterminator="\n")
    enc_df.to_csv(stage / "encoding_timings.csv", index=False, lineterminator="\n")
    cond_df.to_csv(stage / "condition_timings.csv", index=False, lineterminator="\n")
    config["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(stage / "run.json", {"config": config, "shared_protocol": shared_protocol})
    write_json(stage / "lock.json", {
        "experiment": "same_machine_timing",
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "shared_protocol": shared_protocol,
        "cpu": config["cpu"],
        "cpu_threads": THREADS,
        "batch_size": BATCH_SIZE,
        "artifacts_sha256": {name: sha256(stage / name) for name in ARTIFACT_FILES},
    })
    write_json(stage / "audit.json", verify(stage, data_dir))


def verify(directory, data_dir=DATA_DIR):
    """Verify checksums, encoding pass counts, condition coverage, and summary totals."""
    directory, data_dir = Path(directory), Path(data_dir)
    shared_protocol = protocol(data_dir)
    lock = read_json(directory / "lock.json")
    require(lock["experiment"] == "same_machine_timing" and lock["shared_protocol"] == shared_protocol,
            "Timing lock does not match shared protocol.")
    require(lock["artifacts_sha256"] == {name: sha256(directory / name) for name in ARTIFACT_FILES},
            "Timing artifacts differ from lock.")

    report = read_json(directory / "run.json")
    require(report["shared_protocol"] == shared_protocol, "Timing run protocol mismatch.")
    require(report["config"]["cpu_threads"] == THREADS and report["config"]["batch_size"] == BATCH_SIZE,
            "Unexpected threads or batch size.")

    enc_df = pd.read_csv(directory / "encoding_timings.csv", float_precision="round_trip")
    cond_df = pd.read_csv(directory / "condition_timings.csv", float_precision="round_trip")
    sum_df = pd.read_csv(directory / "summary.csv", float_precision="round_trip")

    expected_enc = {
        ("minilm_l6", 48, "train_val"): 4325,
        ("minilm_l6", 48, "test"): 7532,
        ("minilm_l6", 192, "train_val"): 11314,
        ("minilm_l6", 192, "test"): 7532,
        ("minilm_l12", 192, "train_val"): 11314,
    }
    require(len(enc_df) == len(expected_enc), "Unexpected encoding_timings row count.")
    for _, row in enc_df.iterrows():
        key = (row["model_tag"], int(row["cap"]), row["split"])
        require(key in expected_enc and int(row["posts_encoded"]) == expected_enc[key],
                f"Unexpected encoding count for {key}.")
        require(row["first_pass_seconds"] > 0 and row["cache_reuse_seconds"] >= 0,
                f"Non-positive timing for {key}.")

    expected_counts = {"tfidf": 18, "minilm": 18, "minilm_l12": 15, "tfidf_sublinear": 15, "tfidf_minilm_l6": 15}
    require(set(cond_df["method"]) == set(expected_counts), "Missing methods in condition_timings.csv.")
    for method, cnt in expected_counts.items():
        require(len(cond_df[cond_df["method"] == method]) == cnt, f"Unexpected condition count for {method}.")

    require(list(sum_df["method"]) == list(METHODS), "Unexpected methods in summary.csv.")
    for _, row in sum_df.iterrows():
        sub = cond_df[cond_df["method"] == row["method"]]
        close(float(row["total_feature_val_seconds"]), float(sub["feature_val_seconds"].sum()),
              f"total_feature_val_seconds mismatch for {row['method']}.")
        close(float(row["total_lr_grid_seconds"]), float(sub["lr_grid_seconds"].sum()),
              f"total_lr_grid_seconds mismatch for {row['method']}.")
        expected_e2e_val = (
            float(row["first_pass_train_val_encoding_seconds"])
            + float(row["total_feature_val_seconds"])
            + float(row["total_lr_grid_seconds"])
        )
        close(float(row["end_to_end_validation_seconds"]), expected_e2e_val,
              f"end_to_end_validation_seconds mismatch for {row['method']}.")

    return {
        "experiment": "same_machine_timing",
        "cpu": lock["cpu"],
        "cpu_threads": THREADS,
        "batch_size": BATCH_SIZE,
        "encoding_benchmarks_verified": len(enc_df),
        "condition_timings_verified": len(cond_df),
        "methods_verified": len(sum_df),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--offline", action="store_true", help="Load only cached MiniLM files.")
    parser.add_argument("--verify-only", action="store_true", help="Verify saved timing outputs.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.verify_only:
        print(json.dumps(verify(output, args.data_dir), indent=2))
        return
    if output.exists():
        parser.error(f"Results already exist at {output}. Choose a fresh --output-dir.")

    import torch

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch, threadpool_limits(limits=THREADS):
        stage = Path(scratch) / "same_machine_timing"
        stage.mkdir()
        run(stage, args.data_dir, args.offline)
        stage.rename(output)
    print(f"Saved verified same-machine timing results to {output}", flush=True)


if __name__ == "__main__":
    main()
