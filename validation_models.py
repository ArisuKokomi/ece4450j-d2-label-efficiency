"""Train-only TF-IDF and a common validation-selected classifier for both methods."""

import hashlib
import json
import warnings
from collections import Counter
from time import perf_counter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


C_GRID = (0.1, 1.0, 10.0)
LR_OPTIONS = {
    "solver": "lbfgs",
    "penalty": "l2",
    "fit_intercept": True,
    "tol": 1e-4,
    "max_iter": 1000,
}
TFIDF_OPTIONS = {
    "analyzer": "word",
    "lowercase": True,
    "token_pattern": r"(?u)\b\w\w+\b",
    "ngram_range": (1, 1),
    "min_df": 1,
    "max_df": 1.0,
    "max_features": None,
    "stop_words": None,
    "use_idf": True,
    "smooth_idf": True,
    "sublinear_tf": False,
    "norm": "l2",
}


def _strings_sha256(values):
    """SHA-256 of a compact, UTF-8 JSON array, preserving the supplied order."""
    payload = json.dumps(list(values), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def fit_tfidf(train, validation):
    """Fit on training text, transform validation, then verify the vocabulary and IDF."""
    if not train.index.is_unique or not validation.index.is_unique:
        raise ValueError("Duplicate post IDs in the TF-IDF inputs.")
    if not train.index.intersection(validation.index).empty:
        raise ValueError("Training and validation post IDs overlap.")

    vectorizer = TfidfVectorizer(**TFIDF_OPTIONS)
    start = perf_counter()
    train_features = vectorizer.fit_transform(train["text"])
    train_seconds = perf_counter() - start
    start = perf_counter()
    validation_features = vectorizer.transform(validation["text"])
    validation_seconds = perf_counter() - start

    # Recount individual documents from the allowed fit input, outside feature timing.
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
        "config": TFIDF_OPTIONS.copy(),
        "fit_post_count": len(train),
        "validation_transform_post_count": len(validation),
        "fit_post_ids_sha256": _strings_sha256(sorted(train.index)),
        "vocabulary_size": len(feature_names),
        "vocabulary_sha256": _strings_sha256(feature_names),
        "idf_sha256": hashlib.sha256(idf.tobytes()).hexdigest(),
        "vocabulary_matches_training_terms": True,
        "max_abs_training_idf_difference": max_difference,
        "sha256_encoding": {
            "fit_post_ids": "Sorted post IDs in a compact UTF-8 JSON array",
            "vocabulary": "Terms in feature column order in a compact UTF-8 JSON array",
            "idf": "Contiguous little-endian float64 bytes in feature column order",
        },
        "train_fit_transform_seconds": train_seconds,
        "validation_transform_seconds": validation_seconds,
        "tfidf_fit_transform_seconds": train_seconds + validation_seconds,
    }
    return vectorizer, train_features, validation_features, audit


def tfidf_features(train, validation):
    """Return the matrices and audit used by the shared validation workflow."""
    _, train_features, validation_features, audit = fit_tfidf(train, validation)
    return train_features, validation_features, audit


def fit_lr_candidate(X_train, y_train, strength):
    """Fit one shared LR setting and record time spent inside fit."""
    model = LogisticRegression(C=strength, **LR_OPTIONS)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            start = perf_counter()
            model.fit(X_train, y_train)
            fit_seconds = perf_counter() - start
        except ConvergenceWarning as warning:
            raise RuntimeError(f"Logistic regression failed to converge for C={strength}.") from warning
    return model, fit_seconds


def fit_lr_grid(X_train, y_train, X_validation, y_validation):
    """Fit every candidate on training rows and retain its original validation predictions."""
    classes = np.unique(y_train)
    if not np.isin(y_validation, classes).all():
        raise ValueError("A validation topic is absent from training.")
    grid = []
    best = None
    best_predictions = None
    for strength in C_GRID:
        # With more than two classes lbfgs uses multinomial loss in sklearn 1.6.1.
        model, fit_seconds = fit_lr_candidate(X_train, y_train, strength)
        predictions = model.predict(X_validation)
        macro_f1 = float(f1_score(y_validation, predictions, labels=classes, average="macro", zero_division=0))
        row = {
            "C": strength,
            "validation_macro_f1": macro_f1,
            "validation_accuracy": float(accuracy_score(y_validation, predictions)),
            "n_iter": int(model.n_iter_.max()),
            "fit_seconds": fit_seconds,
        }
        grid.append(row)
        if best is None or macro_f1 > best["validation_macro_f1"]:
            best = row
            best_predictions = predictions

    report = {
        "config": {**LR_OPTIONS, "C_grid": list(C_GRID)},
        "selection_rule": "Maximum validation Macro-F1, smallest C on an exact tie",
        "selected_C": best["C"],
        "validation_macro_f1": best["validation_macro_f1"],
        "validation_accuracy": best["validation_accuracy"],
        "lr_grid_fit_seconds": sum(row["fit_seconds"] for row in grid),
        "grid": grid,
    }
    return best_predictions, report
