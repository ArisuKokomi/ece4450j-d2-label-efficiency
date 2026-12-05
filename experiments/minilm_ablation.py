"""Compare TF-IDF, frozen MiniLM L6, and their concatenation with matched tuning."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from minilm_features import encode_inputs
from prepare_data import BUDGETS, CACHE_DIR, DATA_DIR, ROOT, SAMPLE_SEEDS
from run_minilm import EMBEDDINGS, VALIDATION, protocol
from validation_models import C_GRID, fit_lr_candidate, tfidf_features
from verify_tfidf import LABELS, reference_data, require, scores_from_predictions


CAP = 192
THREADS = 2
FOLDS = 3
CV_SEED = 42


def representations(train, evaluation, vectors):
    """Fit the vocabulary and IDF using the fit portion of the current split."""
    lex_train, lex_val, _ = tfidf_features(train, evaluation)
    dense_train = vectors.loc[train.index].to_numpy()
    dense_val = vectors.loc[evaluation.index].to_numpy()
    return {
        "tfidf": (lex_train, lex_val),
        "minilm_l6": (dense_train, dense_val),
        "tfidf_minilm_l6": (
            hstack([csr_matrix(dense_train), lex_train], format="csr"),
            hstack([csr_matrix(dense_val), lex_val], format="csr"),
        ),
    }


def macro_f1(truth, prediction):
    return f1_score(truth, prediction, labels=LABELS, average="macro", zero_division=0)


def choose_c(train, vectors):
    """Use the same stratified folds and Macro-F1 selection rule for all methods."""
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=CV_SEED)
    scores = []
    for fit_rows, score_rows in folds.split(train, train["label"]):
        fit, score = train.iloc[fit_rows], train.iloc[score_rows]
        for method, (fit_features, score_features) in representations(fit, score, vectors).items():
            for c in C_GRID:
                classifier, _ = fit_lr_candidate(fit_features, fit["label"], c)
                prediction = classifier.predict(score_features)
                scores.append({"method": method, "C": c, "macro_f1": macro_f1(score["label"], prediction)})
    means = pd.DataFrame(scores).groupby(["method", "C"], as_index=False)["macro_f1"].mean()
    ranked = means.sort_values(["macro_f1", "C"], ascending=[False, True])
    return ranked.drop_duplicates("method").set_index("method")


def compare(train, validation, vectors):
    chosen = choose_c(train, vectors)
    truth = validation["label"]
    scores = []
    predictions = pd.DataFrame({"y_true": truth})
    for method, (train_features, validation_features) in representations(train, validation, vectors).items():
        c = chosen.loc[method, "C"]
        classifier, _ = fit_lr_candidate(train_features, train["label"], c)
        prediction = classifier.predict(validation_features)
        predictions[method] = prediction
        scores.append({
            "method": method,
            "C": c,
            "cv_macro_f1": chosen.loc[method, "macro_f1"],
            "accuracy": accuracy_score(truth, prediction),
            "macro_f1": macro_f1(truth, prediction),
        })
    return scores, predictions


def add_formal_l6(predictions, validation):
    """Align the original L6 predictions with the same 100%-budget validation posts."""
    saved = pd.read_csv(VALIDATION / "predictions.csv")
    rows = saved.loc[
        (saved["budget"] == 100) & (saved["seed"] == 0) & (saved["cap"] == CAP),
    ]
    scores_from_predictions(rows, validation, CAP)
    return predictions.assign(formal_l6=rows.set_index("post_id")["y_pred"])


def print_cases(predictions, data_dir, case_ids):
    topics = pd.read_json(data_dir / "summary.json", typ="series")["topics_by_label"]
    truth = predictions["y_true"]
    before = predictions["formal_l6"].eq(truth)
    after = predictions["tfidf_minilm_l6"].eq(truth)
    print(f"100% budget, seed 0: {(~before & after).sum()} corrected, "
          f"{(before & ~after).sum()} newly wrong (against formal L6).")
    for post_id in case_ids:
        require(post_id in predictions.index, f"Unknown validation post ID: {post_id}")
        labels = ", ".join(f"{column}={topics[label]}" for column, label in predictions.loc[post_id].items())
        print(f"{post_id}: {labels}")


def run(data_dir, embedding_cache, offline):
    protocol(data_dir)
    members, pool, validation = reference_data(data_dir)
    pool = pool.rename(columns={"text_192": "text"})
    validation = validation.rename(columns={"text_192": "text"})
    texts = pd.concat([pool["text"], validation["text"]], verify_integrity=True)
    encoded, _ = encode_inputs(texts, cap=CAP, cache_dir=embedding_cache,
                               model_cache=CACHE_DIR / "huggingface", offline=offline)
    vectors = pd.DataFrame(encoded, index=texts.index)

    rows = []
    for budget in BUDGETS:
        for seed in SAMPLE_SEEDS:
            train = pool.loc[members[seed, budget]]
            # The 100% memberships are identical, so the seeds can share one fit.
            if seed == SAMPLE_SEEDS[0] or not train.index.equals(previous_ids):
                scores, predictions = compare(train, validation, vectors)
                previous_ids = train.index
            condition = {"budget": budget, "seed": seed, "cap": CAP,
                         "n_train": len(train), "n_validation": len(validation)}
            rows.extend({**condition, **score} for score in scores)
            print(f"Finished {budget}% budget, seed {seed}.", flush=True)
    # All 100% conditions share the same training IDs and CV folds.
    return pd.DataFrame(rows), add_formal_l6(predictions, validation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--embedding-cache", type=Path, default=EMBEDDINGS)
    parser.add_argument("--offline", action="store_true", help="Load only cached model files.")
    parser.add_argument("--case-id", action="append", default=[],
                        help="Print predictions for this 100%%-budget validation post. May be repeated.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "minilm_ablation.csv")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Results already exist. Choose a fresh --output path.")

    import torch

    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=THREADS):
        results, predictions = run(args.data_dir, args.embedding_cache, args.offline)
    print_cases(predictions, args.data_dir, args.case_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as scratch:
        staging = Path(scratch) / args.output.name
        results.to_csv(staging, index=False, lineterminator="\n")
        staging.rename(args.output)
    print(f"Saved ablation results to {args.output}")


if __name__ == "__main__":
    main()
