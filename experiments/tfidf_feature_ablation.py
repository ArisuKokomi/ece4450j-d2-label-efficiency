"""Evaluate single-factor TF-IDF ablations (sublinear_tf and bigrams) across C and budgets."""

import argparse
import hashlib
import json
import os
import platform
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from experiments.regularization_grid import EXTENDED_C_GRID, ORIGINAL_C_GRID, _evaluate_grid
from prepare_data import DATA_DIR, ROOT, SAMPLE_SEEDS, sha256
from run_minilm import protocol, read_json
from run_validation import THREADS, cpu_model, input_rows, write_json
from validation_models import LR_OPTIONS, TFIDF_OPTIONS, _strings_sha256
from verify_tfidf import (
    LABELS, close, digest_strings, reference_data, require, scores_from_predictions,
)


CAP = 192
STAGE1_BUDGET = 10
STAGE2_BUDGETS = (25, 100)
STAGE1_VARIANTS = ("baseline", "sublinear_tf", "bigram")
CANDIDATE_VARIANTS = ("sublinear_tf", "bigram")
VARIANTS = {
    "baseline": {**TFIDF_OPTIONS},
    "sublinear_tf": {**TFIDF_OPTIONS, "sublinear_tf": True},
    "bigram": {**TFIDF_OPTIONS, "ngram_range": (1, 2)},
}
KEYS = ["variant", "seed", "budget", "cap"]
OUTPUT = ROOT / "outputs" / "tfidf_feature_ablation"
ARTIFACT_FILES = (
    "grid_results.csv",
    "conditions.csv",
    "predictions.csv",
    "train_inputs.csv",
    "error_analysis.json",
    "run.json",
)


def fit_tfidf_variant(train, validation, options):
    """Fit one TF-IDF variant strictly on training text and audit vocabulary/IDF."""
    if not train.index.is_unique or not validation.index.is_unique:
        raise ValueError("Duplicate post IDs in the TF-IDF inputs.")
    if not train.index.intersection(validation.index).empty:
        raise ValueError("Training and validation post IDs overlap.")

    vectorizer = TfidfVectorizer(**options)
    start = perf_counter()
    train_features = vectorizer.fit_transform(train["text"])
    train_seconds = perf_counter() - start
    start = perf_counter()
    validation_features = vectorizer.transform(validation["text"])
    validation_seconds = perf_counter() - start

    analyzer = vectorizer.build_analyzer()
    document_frequencies = Counter()
    for text in train["text"]:
        document_frequencies.update(set(analyzer(text)))
    feature_names = vectorizer.get_feature_names_out()
    if set(feature_names) != document_frequencies.keys():
        raise ValueError("The fitted vocabulary differs from the training-only term set.")
    df = np.array([document_frequencies[name] for name in feature_names], dtype=np.int64)
    expected_idf = 1.0 + np.log((1.0 + len(train)) / (1.0 + df))
    idf = np.asarray(vectorizer.idf_, dtype="<f8")
    max_difference = float(np.max(np.abs(idf - expected_idf)))
    if not np.allclose(idf, expected_idf, rtol=0.0, atol=1e-12):
        raise ValueError(f"The fitted IDF differs from the training-only IDF by {max_difference}.")

    audit = {
        "config": json.loads(json.dumps(options)),
        "fit_post_count": len(train),
        "validation_transform_post_count": len(validation),
        "fit_post_ids_sha256": _strings_sha256(sorted(train.index)),
        "vocabulary_size": len(feature_names),
        "vocabulary_sha256": _strings_sha256(feature_names),
        "idf_sha256": hashlib.sha256(idf.tobytes()).hexdigest(),
        "vocabulary_matches_training_terms": True,
        "max_abs_training_idf_difference": max_difference,
        "train_fit_transform_seconds": train_seconds,
        "validation_transform_seconds": validation_seconds,
        "tfidf_fit_transform_seconds": train_seconds + validation_seconds,
    }
    return vectorizer, train_features, validation_features, audit


def _verify_variant_vocabulary(fit, train, variant_options, cap, validation_count):
    """Independently recount training-only terms and IDF for a TF-IDF variant."""
    require(fit["config"] == json.loads(json.dumps(variant_options)), "Changed TF-IDF variant settings.")
    require(fit["fit_post_count"] == len(train) and fit["validation_transform_post_count"] == validation_count,
            "Incorrect TF-IDF fit or transform counts.")
    require(fit["fit_post_ids_sha256"] == digest_strings(sorted(train.index)), "Incorrect TF-IDF fit IDs.")
    analyze = TfidfVectorizer(**variant_options).build_analyzer()
    counts = Counter()
    for body in train[f"text_{cap}"]:
        counts.update(set(analyze(body)))
    terms = sorted(counts)
    df = np.array([counts[term] for term in terms], dtype=np.float64)
    idf = np.asarray(1.0 + np.log((len(train) + 1.0) / (1.0 + df)), dtype="<f8")
    require(fit["vocabulary_size"] == len(terms) and fit["vocabulary_sha256"] == digest_strings(terms),
            "Saved vocabulary differs from training-only vocabulary.")
    require(fit["idf_sha256"] == hashlib.sha256(idf.tobytes()).hexdigest(),
            "Saved IDF differs from training-only IDF.")
    require(fit["vocabulary_matches_training_terms"] is True, "Recorded vocabulary check failed.")
    close(fit["max_abs_training_idf_difference"], 0.0, "Recorded IDF check failed.")


def _per_topic_f1(truth, pred):
    return f1_score(truth, pred, labels=LABELS, average=None, zero_division=0)


def _post_evidence(variant, post_id, val_text, train_texts):
    body = str(val_text.loc[post_id])
    excerpt = body.replace("\r", " ").replace("\n", " ").strip()[:240]
    if variant == "sublinear_tf":
        analyze = TfidfVectorizer(**VARIANTS["sublinear_tf"]).build_analyzer()
        counts = Counter(analyze(body))
        top_term, max_tf = counts.most_common(1)[0] if counts else ("", 0)
        return {"max_raw_tf": int(max_tf), "top_repeated_token": top_term, "body_excerpt": excerpt}
    if variant == "bigram":
        uni_analyze = TfidfVectorizer(**VARIANTS["baseline"]).build_analyzer()
        bi_analyze = TfidfVectorizer(**VARIANTS["bigram"]).build_analyzer()
        train_bigrams = set()
        for t in train_texts:
            uni_set = set(uni_analyze(t))
            train_bigrams.update(tok for tok in bi_analyze(t) if tok not in uni_set and " " in tok)
        post_bigrams = [tok for tok in bi_analyze(body) if " " in tok and tok in train_bigrams]
        unique_bigrams = list(dict.fromkeys(post_bigrams))
        return {
            "matched_train_bigrams_count": len(unique_bigrams),
            "sample_matched_bigrams": unique_bigrams[:8],
            "body_excerpt": excerpt,
        }
    return {"body_excerpt": excerpt}


def _build_error_analysis(pred_store, cond_rows, pool_text, valid_text, members, topics, selected_variant):
    """Summarize paired prediction shifts, per-topic F1 deltas, and seed-0 examples."""
    truth = valid_text["label"].to_numpy()

    def _stage1_variant_report(variant):
        per_seed = []
        topic_deltas = []
        for seed in SAMPLE_SEEDS:
            b_pred = pred_store[("baseline", seed, STAGE1_BUDGET, CAP)]
            v_pred = pred_store[(variant, seed, STAGE1_BUDGET, CAP)]
            b_ok = b_pred == truth
            v_ok = v_pred == truth
            corrected = int(np.sum((~b_ok) & v_ok))
            newly_wrong = int(np.sum(b_ok & (~v_ok)))
            per_seed.append({
                "seed": seed, "corrected": corrected, "newly_wrong": newly_wrong,
                "net_gain": corrected - newly_wrong,
            })
            topic_deltas.append(_per_topic_f1(truth, v_pred) - _per_topic_f1(truth, b_pred))

        mean_delta = np.mean(topic_deltas, axis=0)
        ranked_topics = sorted(
            ({"label": i, "topic": topics[i], "mean_f1_delta": float(mean_delta[i])} for i in LABELS),
            key=lambda row: (-row["mean_f1_delta"], row["label"]),
        )

        # Seed-0 confusion pair shifts and concrete post examples.
        b0 = pred_store[("baseline", 0, STAGE1_BUDGET, CAP)]
        v0 = pred_store[(variant, 0, STAGE1_BUDGET, CAP)]
        confusion_changes = Counter()
        for t, bp, vp in zip(truth, b0, v0):
            if bp != t and vp == t:
                confusion_changes[(int(t), int(bp))] += 1
            elif bp == t and vp != t:
                confusion_changes[(int(t), int(vp))] -= 1
        top_improved_confusions = [
            {
                "true_topic": topics[t], "baseline_pred_topic": topics[p],
                "net_corrected": int(count),
            }
            for (t, p), count in confusion_changes.most_common(6) if count > 0
        ]

        train_texts_0 = pool_text.loc[members[0, STAGE1_BUDGET], "text"]
        post_ids = valid_text.index.to_numpy()
        corrected_ids = [pid for pid, t, bp, vp in zip(post_ids, truth, b0, v0) if bp != t and vp == t]
        wrong_ids = [pid for pid, t, bp, vp in zip(post_ids, truth, b0, v0) if bp == t and vp != t]

        def _make_cases(ids, limit):
            cases = []
            for pid in ids:
                if len(cases) >= limit:
                    break
                ev = _post_evidence(variant, pid, valid_text["text"], train_texts_0)
                if not ev["body_excerpt"]:
                    continue
                idx = valid_text.index.get_loc(pid)
                cases.append({
                    "post_id": pid,
                    "true_topic": topics[int(truth[idx])],
                    "baseline_pred": topics[int(b0[idx])],
                    "variant_pred": topics[int(v0[idx])],
                    **ev,
                })
            return cases

        # Sort corrected cases to surface high-repetition (sublinear_tf) or high-bigram-match examples first.
        corrected_cases = _make_cases(corrected_ids, len(corrected_ids))
        if variant == "sublinear_tf":
            corrected_cases.sort(key=lambda r: (-r["max_raw_tf"], r["post_id"]))
        elif variant == "bigram":
            corrected_cases.sort(key=lambda r: (-r["matched_train_bigrams_count"], r["post_id"]))
        newly_wrong_cases = _make_cases(wrong_ids, 3)

        return {
            "budget": STAGE1_BUDGET,
            "per_seed": per_seed,
            "mean_corrected": float(mean(r["corrected"] for r in per_seed)),
            "mean_newly_wrong": float(mean(r["newly_wrong"] for r in per_seed)),
            "mean_net_gain": float(mean(r["net_gain"] for r in per_seed)),
            "top_improved_topics": ranked_topics[:5],
            "top_degraded_topics": list(reversed(ranked_topics[-5:])),
            "seed0_top_improved_confusions": top_improved_confusions,
            "seed0_representative_corrected": corrected_cases[:5],
            "seed0_representative_newly_wrong": newly_wrong_cases,
        }

    cond_df = pd.DataFrame(cond_rows)
    stage2_summary = {}
    for budget in (STAGE1_BUDGET, *STAGE2_BUDGETS):
        sub = cond_df[cond_df["budget"] == budget]
        b_sub = sub[sub["variant"] == "baseline"]
        v_sub = sub[sub["variant"] == selected_variant]
        b0 = pred_store[("baseline", 0, budget, CAP)]
        v0 = pred_store[(selected_variant, 0, budget, CAP)]
        corrected_0 = int(np.sum((b0 != truth) & (v0 == truth)))
        wrong_0 = int(np.sum((b0 == truth) & (v0 != truth)))
        stage2_summary[str(budget)] = {
            "budget": budget,
            "selected_variant": selected_variant,
            "baseline_mean_val_macro_f1": float(b_sub["extended_val_macro_f1"].mean()),
            "variant_mean_val_macro_f1": float(v_sub["extended_val_macro_f1"].mean()),
            "delta_val_macro_f1": float(v_sub["extended_val_macro_f1"].mean() - b_sub["extended_val_macro_f1"].mean()),
            "baseline_mean_val_accuracy": float(b_sub["extended_val_accuracy"].mean()),
            "variant_mean_val_accuracy": float(v_sub["extended_val_accuracy"].mean()),
            "delta_val_accuracy": float(v_sub["extended_val_accuracy"].mean() - b_sub["extended_val_accuracy"].mean()),
            "baseline_mean_vocab": float(b_sub["vocabulary_size"].mean()),
            "variant_mean_vocab": float(v_sub["vocabulary_size"].mean()),
            "seed0_corrected": corrected_0,
            "seed0_newly_wrong": wrong_0,
            "seed0_net_gain": corrected_0 - wrong_0,
        }

    return {
        "stage1_vs_baseline": {v: _stage1_variant_report(v) for v in CANDIDATE_VARIANTS},
        "budget_scaling_selected_variant": stage2_summary,
    }


def run(stage, data_dir):
    shared_protocol = protocol(data_dir)
    summary = read_json(data_dir / "summary.json")
    topics = summary["topics_by_label"]
    members, pool, validation = reference_data(data_dir)
    pool_text = pool.rename(columns={"text_192": "text"})
    valid_text = validation.rename(columns={"text_192": "text"})

    config = {
        "experiment": "tfidf_feature_ablation",
        "split": "validation",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "cpu": cpu_model(),
        "cpu_threads": THREADS,
        "python": platform.python_version(),
        "versions": {pkg: version(pkg) for pkg in ("numpy", "scipy", "pandas", "scikit-learn", "threadpoolctl")},
        "variants": VARIANTS,
        "lr_config": {**LR_OPTIONS, "C_grid": list(EXTENDED_C_GRID)},
        "original_C_grid": list(ORIGINAL_C_GRID),
        "extended_C_grid": list(EXTENDED_C_GRID),
        "selection_rule": "Highest validation Macro-F1, smallest C on an exact tie",
        "stage2_selection_rule": "Highest Stage-1 (10% budget) 3-seed mean validation Macro-F1 among candidates",
    }

    grid_rows, cond_rows, training_rows, prediction_rows = [], [], [], []
    condition_details, selection = [], []
    pred_store = {}
    baseline_val_cache = {}

    def _run_condition(stage_name, variant, budget, seed):
        train = pool_text.loc[members[seed, budget]]
        _, x_train, x_val, feat_audit = fit_tfidf_variant(train, valid_text, VARIANTS[variant])
        candidates, orig_best, ext_best, pred = _evaluate_grid(
            x_train, train["label"], x_val, validation["label"]
        )
        lr_grid_seconds = sum(row["fit_seconds"] for row in candidates)
        pred_store[(variant, seed, budget, CAP)] = pred
        if variant == "baseline":
            baseline_val_cache[(budget, seed)] = (ext_best["validation_macro_f1"], ext_best["validation_accuracy"])
        base_f1, base_acc = baseline_val_cache[(budget, seed)]

        for cand in candidates:
            grid_rows.append({
                "stage": stage_name, "variant": variant, "split": "validation",
                "budget": budget, "seed": seed, "cap": CAP,
                "n_train": len(train), "n_validation": len(validation),
                "vocabulary_size": feat_audit["vocabulary_size"], **cand,
            })

        cond_rows.append({
            "stage": stage_name, "variant": variant, "split": "validation",
            "budget": budget, "seed": seed, "cap": CAP,
            "n_train": len(train), "n_validation": len(validation),
            "vocabulary_size": feat_audit["vocabulary_size"],
            "original_best_C": orig_best["C"],
            "original_val_macro_f1": orig_best["validation_macro_f1"],
            "extended_best_C": ext_best["C"],
            "extended_train_macro_f1": ext_best["train_macro_f1"],
            "extended_train_accuracy": ext_best["train_accuracy"],
            "extended_val_macro_f1": ext_best["validation_macro_f1"],
            "extended_val_accuracy": ext_best["validation_accuracy"],
            "delta_vs_baseline_macro_f1": ext_best["validation_macro_f1"] - base_f1,
            "delta_vs_baseline_accuracy": ext_best["validation_accuracy"] - base_acc,
            "tfidf_seconds": feat_audit["tfidf_fit_transform_seconds"],
            "lr_grid_seconds": lr_grid_seconds,
        })

        training_rows.append(
            input_rows(train, "train_pool", variant, budget=budget, seed=seed, cap=CAP)
            .rename(columns={"method": "variant"})
        )
        p_df = (
            input_rows(valid_text, "validation", variant, budget=budget, seed=seed, cap=CAP)
            .rename(columns={"method": "variant"})
        )
        p_df["C"] = ext_best["C"]
        p_df["y_true"] = validation["label"].to_numpy()
        p_df["y_pred"] = pred
        prediction_rows.append(p_df)

        selection.append({
            "stage": stage_name, "variant": variant, "budget": budget, "seed": seed, "cap": CAP,
            "original_best_C": orig_best["C"], "extended_best_C": ext_best["C"],
        })
        condition_details.append({
            "stage": stage_name, "variant": variant, "split": "validation",
            "budget": budget, "seed": seed, "cap": CAP,
            "features": feat_audit,
            "logistic_regression": {
                "config": {**LR_OPTIONS, "C_grid": list(EXTENDED_C_GRID)},
                "selection_rule": "Maximum validation Macro-F1, smallest C on an exact tie",
                "original_selected_C": orig_best["C"],
                "selected_C": ext_best["C"],
                "validation_macro_f1": ext_best["validation_macro_f1"],
                "validation_accuracy": ext_best["validation_accuracy"],
                "train_macro_f1": ext_best["train_macro_f1"],
                "train_accuracy": ext_best["train_accuracy"],
                "lr_grid_fit_seconds": lr_grid_seconds,
                "grid": candidates,
            },
        })
        print(
            f"[{stage_name}] {variant:12s} {budget:3d}% seed={seed}: vocab={feat_audit['vocabulary_size']:6d}, "
            f"C={ext_best['C']:g}, val_f1={ext_best['validation_macro_f1']:.6f} "
            f"(delta={ext_best['validation_macro_f1'] - base_f1:+.6f})",
            flush=True,
        )

    # Stage 1: 10% budget single-factor comparison.
    for variant in STAGE1_VARIANTS:
        for seed in SAMPLE_SEEDS:
            _run_condition("stage1_10pct", variant, STAGE1_BUDGET, seed)

    stage1_df = pd.DataFrame([r for r in cond_rows if r["stage"] == "stage1_10pct"])
    cand_summary = (
        stage1_df[stage1_df["variant"].isin(CANDIDATE_VARIANTS)]
        .groupby("variant", as_index=False)
        .agg(mean_f1=("extended_val_macro_f1", "mean"), mean_vocab=("vocabulary_size", "mean"))
        .sort_values(["mean_f1", "mean_vocab", "variant"], ascending=[False, True, True])
    )
    selected_variant = str(cand_summary.iloc[0]["variant"])
    print(f"Selected Stage-2 variant based on 10% mean validation Macro-F1: {selected_variant}", flush=True)

    # Stage 2: Budget scaling at 25% and 100% for baseline and selected_variant.
    for budget in STAGE2_BUDGETS:
        for variant in ("baseline", selected_variant):
            for seed in SAMPLE_SEEDS:
                _run_condition("stage2_scaling", variant, budget, seed)

    error_analysis = _build_error_analysis(
        pred_store, cond_rows, pool_text, valid_text, members, topics, selected_variant
    )

    pd.DataFrame(grid_rows).to_csv(stage / "grid_results.csv", index=False, lineterminator="\n")
    pd.DataFrame(cond_rows).to_csv(stage / "conditions.csv", index=False, lineterminator="\n")
    pd.concat(prediction_rows).to_csv(stage / "predictions.csv", index=False, lineterminator="\n")
    pd.concat(training_rows).to_csv(stage / "train_inputs.csv", index=False, lineterminator="\n")
    write_json(stage / "error_analysis.json", error_analysis)
    config["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(stage / "run.json", {
        "config": config,
        "shared_protocol": shared_protocol,
        "selected_variant": selected_variant,
        "conditions": condition_details,
    })
    write_json(stage / "lock.json", {
        "experiment": "tfidf_feature_ablation",
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "shared_protocol": shared_protocol,
        "variants": VARIANTS,
        "selected_variant": selected_variant,
        "cap": CAP,
        "stage1_budget": STAGE1_BUDGET,
        "stage2_budgets": list(STAGE2_BUDGETS),
        "seeds": list(SAMPLE_SEEDS),
        "original_C_grid": list(ORIGINAL_C_GRID),
        "extended_C_grid": list(EXTENDED_C_GRID),
        "selection_rule": "Highest validation Macro-F1, smallest C on an exact tie",
        "selection": selection,
        "artifacts_sha256": {name: sha256(stage / name) for name in ARTIFACT_FILES},
    })
    write_json(stage / "audit.json", verify(stage, data_dir))


def _group_by_key(path, split, expected_keys):
    frame = pd.read_csv(path, float_precision="round_trip")
    require(frame["variant"].isin(VARIANTS).all() and frame["split"].eq(split).all(),
            f"Unexpected variant or split in {path.name}.")
    groups = {key: rows for key, rows in frame.groupby(KEYS, dropna=False)}
    require(set(groups) == expected_keys, f"Unexpected condition coverage in {path.name}.")
    return groups


def verify(directory, data_dir=DATA_DIR):
    """Independently verify all 21 TF-IDF ablation conditions, hashes, IDFs, and baselines."""
    directory, data_dir = Path(directory), Path(data_dir)
    shared_protocol = protocol(data_dir)
    lock = read_json(directory / "lock.json")
    require(lock["experiment"] == "tfidf_feature_ablation" and lock["shared_protocol"] == shared_protocol,
            "Ablation lock does not match the shared protocol.")
    require(lock["artifacts_sha256"] == {name: sha256(directory / name) for name in ARTIFACT_FILES},
            "Artifacts differ from the ablation lock.")
    selected_variant = lock["selected_variant"]
    require(selected_variant in CANDIDATE_VARIANTS, "Invalid selected_variant in lock.")

    expected_keys = {(v, s, STAGE1_BUDGET, CAP) for v in STAGE1_VARIANTS for s in SAMPLE_SEEDS}
    expected_keys.update((v, s, b, CAP) for b in STAGE2_BUDGETS for v in ("baseline", selected_variant) for s in SAMPLE_SEEDS)

    report = read_json(directory / "run.json")
    require(report["shared_protocol"] == shared_protocol and report["selected_variant"] == selected_variant,
            "run.json mismatch with lock.")
    members, pool, validation = reference_data(data_dir)

    grid_groups = _group_by_key(directory / "grid_results.csv", "validation", expected_keys)
    cond_groups = _group_by_key(directory / "conditions.csv", "validation", expected_keys)
    pred_groups = _group_by_key(directory / "predictions.csv", "validation", expected_keys)
    train_groups = _group_by_key(directory / "train_inputs.csv", "train_pool", expected_keys)

    run_records = {
        (item["variant"], item["seed"], item["budget"], item["cap"]): item
        for item in report["conditions"]
    }
    lock_selection = {
        (item["variant"], item["seed"], item["budget"], item["cap"]): item
        for item in lock["selection"]
    }
    require(set(run_records) == expected_keys and set(lock_selection) == expected_keys,
            "Incomplete condition records in run.json or lock.json.")

    formal_tfidf = read_json(ROOT / "outputs" / "tfidf_validation" / "run.json")
    formal_lookup = {
        (item["seed"], item["budget"], item["cap"]): {float(r["C"]): r for r in item["logistic_regression"]["grid"]}
        for item in formal_tfidf["conditions"]
    }
    reg_grid_df = pd.read_csv(ROOT / "outputs" / "regularization_grid_validation" / "grid_results.csv")
    reg_tfidf = reg_grid_df[reg_grid_df["method"] == "tfidf"]

    for key in sorted(expected_keys):
        variant, seed, budget, cap = key
        train = pool.loc[members[seed, budget]]
        saved_train = train_groups[key].set_index("post_id", verify_integrity=True).sort_index()
        require(saved_train.index.equals(train.index)
                and saved_train["text_sha256"].eq(train[f"hash_{cap}"]).all(),
                f"Training membership or text hash mismatch at {key}.")

        _verify_variant_vocabulary(run_records[key]["features"], train, VARIANTS[variant], cap, len(validation))
        f1, accuracy = scores_from_predictions(pred_groups[key], validation, cap)

        lr_report = run_records[key]["logistic_regression"]
        candidates = lr_report["grid"]
        require(sorted(row["C"] for row in candidates) == sorted(EXTENDED_C_GRID),
                f"Unexpected C candidates at {key}.")
        orig_best = min((r for r in candidates if r["C"] in ORIGINAL_C_GRID),
                        key=lambda r: (-r["validation_macro_f1"], r["C"]))
        ext_best = min(candidates, key=lambda r: (-r["validation_macro_f1"], r["C"]))
        require(lr_report["original_selected_C"] == orig_best["C"]
                and lr_report["selected_C"] == ext_best["C"]
                and lock_selection[key]["original_best_C"] == orig_best["C"]
                and lock_selection[key]["extended_best_C"] == ext_best["C"],
                f"Inconsistent selected C at {key}.")
        close(ext_best["validation_macro_f1"], f1, f"Validation Macro-F1 differs from predictions at {key}.")
        close(ext_best["validation_accuracy"], accuracy, f"Validation accuracy differs from predictions at {key}.")

        grid_df = grid_groups[key].sort_values("C").reset_index(drop=True)
        require(len(grid_df) == len(EXTENDED_C_GRID), f"Unexpected grid_results row count at {key}.")
        for cand, (_, g_row) in zip(sorted(candidates, key=lambda r: r["C"]), grid_df.iterrows()):
            for col in ("train_macro_f1", "train_accuracy", "validation_macro_f1", "validation_accuracy"):
                close(float(g_row[col]), cand[col], f"grid_results {col} mismatch at {key}.")

        require(len(cond_groups[key]) == 1, f"Duplicate conditions row at {key}.")
        c_row = cond_groups[key].iloc[0]
        close(float(c_row["extended_val_macro_f1"]), f1, f"conditions.csv Macro-F1 mismatch at {key}.")
        close(float(c_row["extended_val_accuracy"]), accuracy, f"conditions.csv accuracy mismatch at {key}.")

        if variant == "baseline":
            formal_grid = formal_lookup[(seed, budget, cap)]
            for c_val in ORIGINAL_C_GRID:
                row = next(r for r in candidates if r["C"] == c_val)
                close(row["validation_macro_f1"], formal_grid[c_val]["validation_macro_f1"],
                      f"Baseline disagrees with formal TF-IDF at {key}, C={c_val}.")
                close(row["validation_accuracy"], formal_grid[c_val]["validation_accuracy"],
                      f"Baseline accuracy disagrees with formal TF-IDF at {key}, C={c_val}.")
            if budget in (10, 100):
                sub_reg = reg_tfidf[(reg_tfidf["budget"] == budget) & (reg_tfidf["seed"] == seed)].sort_values("C")
                require(len(sub_reg) == len(EXTENDED_C_GRID), f"Missing Step-1 reference at {key}.")
                for cand, (_, r_row) in zip(sorted(candidates, key=lambda r: r["C"]), sub_reg.iterrows()):
                    close(cand["train_macro_f1"], float(r_row["train_macro_f1"]),
                          f"Baseline disagrees with Step-1 train_macro_f1 at {key}, C={cand['C']}.")
                    close(cand["validation_macro_f1"], float(r_row["validation_macro_f1"]),
                          f"Baseline disagrees with Step-1 validation_macro_f1 at {key}, C={cand['C']}.")

    # Verify Stage-2 selection rule.
    cond_all = pd.concat(cond_groups.values(), ignore_index=True)
    s1 = cond_all[(cond_all["stage"] == "stage1_10pct") & (cond_all["variant"].isin(CANDIDATE_VARIANTS))]
    winner = (
        s1.groupby("variant", as_index=False)
        .agg(mean_f1=("extended_val_macro_f1", "mean"), mean_vocab=("vocabulary_size", "mean"))
        .sort_values(["mean_f1", "mean_vocab", "variant"], ascending=[False, True, True])
        .iloc[0]["variant"]
    )
    require(winner == selected_variant, f"Expected Stage-2 variant {winner}, got {selected_variant}.")

    return {
        "experiment": "tfidf_feature_ablation",
        "split": "validation",
        "selected_variant": selected_variant,
        "conditions_verified": len(expected_keys),
        "grid_rows_verified": sum(map(len, grid_groups.values())),
        "predictions_verified": sum(map(len, pred_groups.values())),
        "training_memberships_verified": sum(map(len, train_groups.values())),
        "training_only_vocabularies_and_idfs_verified": len(expected_keys),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--verify-only", action="store_true", help="Verify saved TF-IDF ablation outputs.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.verify_only:
        print(json.dumps(verify(output, args.data_dir), indent=2))
        return
    if output.exists():
        parser.error(f"Results already exist at {output}. Choose a fresh --output-dir.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch, threadpool_limits(limits=THREADS):
        stage = Path(scratch) / "tfidf_feature_ablation"
        stage.mkdir()
        run(stage, args.data_dir)
        stage.rename(output)
    print(f"Saved verified TF-IDF feature ablation results to {output}", flush=True)


if __name__ == "__main__":
    main()
