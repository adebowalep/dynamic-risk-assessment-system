"""Reproducible training with leakage-safe splitting.

Rows are assigned to train, validation or test by hashing the corporation id.
A corporation therefore keeps its split across every retraining, so a deployed
model has never been fitted on the rows later used to compare it with a
candidate. Model selection and threshold tuning use only cross-validation
inside the training split.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from risk_assessment.config import FEATURES, ID_COLUMN, TARGET, Settings
from risk_assessment.data.ingestion import SOURCE

BASELINE = "logistic_regression"


@dataclass
class TrainedModel:
    pipeline: Pipeline
    algorithm: str
    params: dict[str, Any]
    threshold: float
    cv: dict[str, Any]
    train_seconds: float
    reference: pd.DataFrame  # training features and out-of-fold scores


def assign_split(corporation: str, settings: Settings) -> str:
    digest = hashlib.sha256(f"{settings.split.salt}:{corporation}".encode()).hexdigest()
    bucket = int(digest[:8], 16) / 16**8
    if settings.test_file is not None:
        # A fixed external test set exists: split history into train/validation only.
        total = settings.split.train + settings.split.validation
        return "train" if bucket < settings.split.train / total else "validation"
    if bucket < settings.split.train:
        return "train"
    return "validation" if bucket < settings.split.train + settings.split.validation else "test"


def split_frame(labeled: pd.DataFrame, settings: Settings) -> dict[str, pd.DataFrame]:
    """Return train, validation and test frames from labeled history."""
    window = settings.training.recent_labeled_files
    if window and SOURCE in labeled:
        # File names order batches; keep only the most recent ones.
        recent = sorted(labeled[SOURCE].unique(), key=lambda n: n.rsplit("/", 1)[-1])[-window:]
        labeled = labeled[labeled[SOURCE].isin(recent)]
    assignment = labeled[ID_COLUMN].astype(str).map(lambda c: assign_split(c, settings))
    splits = {k: labeled[assignment == k] for k in ("train", "validation", "test")}
    if settings.test_file is not None:
        test = pd.read_csv(settings.test_file)
        overlap = set(test[ID_COLUMN]) & set(labeled[ID_COLUMN])
        if overlap:
            raise ValueError(f"Test set leaks into training data: {sorted(overlap)[:5]}")
        splits["test"] = test
    return splits


def build_pipeline(algorithm: str, seed: int) -> tuple[Pipeline, dict[str, list]]:
    estimators: dict[str, tuple[Any, dict[str, list]]] = {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, random_state=seed),
            {"model__C": [0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]},
        ),
        "random_forest": (
            RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
            {"model__max_depth": [3, 6], "model__min_samples_leaf": [2, 10]},
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(random_state=seed),
            {"model__max_depth": [2, 3], "model__learning_rate": [0.03, 0.1]},
        ),
    }
    estimator, grid = estimators[algorithm]
    pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
            ("model", estimator),
        ]
    )
    return pipeline, grid


def _folds(train: pd.DataFrame, settings: Settings) -> list[tuple[np.ndarray, np.ndarray]]:
    groups = train[ID_COLUMN].astype(str)
    per_class = train.groupby(TARGET)[ID_COLUMN].nunique()
    n = min(settings.training.cv_folds, int(per_class.min()))
    if n < 2:
        return []
    splitter = StratifiedGroupKFold(n, shuffle=True, random_state=settings.training.seed)
    folds = list(splitter.split(train[FEATURES], train[TARGET], groups))
    usable = all(train[TARGET].iloc[fit].nunique() == 2 for fit, _ in folds)
    return folds if usable else []


def _fit_algorithm(algorithm: str, train: pd.DataFrame, settings: Settings) -> TrainedModel:
    X, y = train[FEATURES], train[TARGET].astype(int)
    pipeline, grid = build_pipeline(algorithm, settings.training.seed)
    folds = _folds(train, settings)
    start = time.perf_counter()
    params: dict[str, Any] = {}
    cv: dict[str, Any] = {"folds": len(folds), "average_precision": None, "std": None}
    threshold = 0.5
    scores = np.full(len(train), np.nan)
    if folds:
        search = GridSearchCV(pipeline, grid, scoring="average_precision", cv=folds)
        search.fit(X, y)
        pipeline, params = search.best_estimator_, search.best_params_
        best = search.best_index_
        cv["average_precision"] = float(search.cv_results_["mean_test_score"][best])
        cv["std"] = float(search.cv_results_["std_test_score"][best])
        for fit, held in folds:
            fold_model = sklearn.clone(pipeline).fit(X.iloc[fit], y.iloc[fit])
            scores[held] = fold_model.predict_proba(X.iloc[held])[:, 1]
        options = np.round(np.arange(0.2, 0.81, 0.02), 2)
        threshold = float(max(options, key=lambda t: f1_score(y, scores >= t, zero_division=0)))
        cv["oof_average_precision"] = float(average_precision_score(y, scores))
    else:
        pipeline.fit(X, y)
        scores = pipeline.predict_proba(X)[:, 1]
        cv["note"] = "too few rows per class for cross-validation; defaults used"
    reference = X.reset_index(drop=True).assign(score=scores)
    return TrainedModel(
        pipeline, algorithm, params, threshold, cv, time.perf_counter() - start, reference
    )


def compare_algorithms(train: pd.DataFrame, settings: Settings) -> list[TrainedModel]:
    if train.empty or train[TARGET].nunique() < 2:
        raise ValueError("Training data must contain both classes")
    return [_fit_algorithm(name, train, settings) for name in settings.training.candidates]


def select(models: list[TrainedModel], margin: float) -> TrainedModel:
    """Prefer the logistic baseline unless another model beats it by ``margin``."""
    baseline = next((m for m in models if m.algorithm == BASELINE), models[0])
    best = max(models, key=lambda m: m.cv["average_precision"] or 0.0)
    gain = (best.cv["average_precision"] or 0.0) - (baseline.cv["average_precision"] or 0.0)
    return best if gain > margin else baseline
