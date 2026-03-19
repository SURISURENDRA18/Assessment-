from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    log_loss,
    mean_absolute_error,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

from .features import get_feature_spec


@dataclass
class ExperimentResult:
    target_name: str
    feature_mode: str
    classes_: list[Any]
    evaluation_mode: str
    model: Pipeline
    oof_predictions: np.ndarray
    oof_confidence: np.ndarray
    oof_entropy: np.ndarray
    oof_probabilities: np.ndarray
    metrics: dict[str, float]
    feature_importances: pd.DataFrame


@dataclass
class PredictionResult:
    predictions: np.ndarray
    probabilities: np.ndarray
    confidence: np.ndarray
    entropy: np.ndarray


def build_pipeline(feature_mode: str) -> Pipeline:
    feature_spec = get_feature_spec(feature_mode)

    transformers: list[tuple[str, Any, Any]] = [
        (
            "text",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.98,
                max_features=6000,
                sublinear_tf=True,
            ),
            feature_spec["text"],
        ),
        (
            "text_stats",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            feature_spec["text_stats"],
        ),
    ]

    if feature_spec["numeric"]:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                feature_spec["numeric"],
            )
        )

    if feature_spec["categorical"]:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                feature_spec["categorical"],
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers)
    classifier = LogisticRegression(
        max_iter=4000,
        class_weight="balanced",
        solver="saga",
        random_state=42,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def choose_splitter(y: pd.Series) -> tuple[StratifiedKFold | None, str]:
    class_counts = y.value_counts(dropna=False)
    if class_counts.shape[0] < 2:
        return None, "full_fit_only_single_class"
    min_class_count = int(class_counts.min())
    if min_class_count < 2:
        return None, "full_fit_only_rare_classes"
    n_splits = min(5, min_class_count)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42), "cross_validated"


def align_probabilities(
    probabilities: np.ndarray,
    current_classes: np.ndarray,
    global_classes: np.ndarray,
) -> np.ndarray:
    aligned = np.zeros((probabilities.shape[0], len(global_classes)), dtype=float)
    class_to_position = {label: idx for idx, label in enumerate(global_classes)}
    for current_idx, label in enumerate(current_classes):
        aligned[:, class_to_position[label]] = probabilities[:, current_idx]
    return aligned


def normalized_entropy(probabilities: np.ndarray) -> np.ndarray:
    safe_probabilities = np.clip(probabilities, 1e-12, 1.0)
    entropy = -(safe_probabilities * np.log(safe_probabilities)).sum(axis=1)
    return entropy / np.log(probabilities.shape[1])


def predict_with_model(
    model: Pipeline,
    frame: pd.DataFrame,
    global_classes: list[Any],
) -> PredictionResult:
    classes = np.array(global_classes)
    probabilities = align_probabilities(
        model.predict_proba(frame),
        model.named_steps["classifier"].classes_,
        classes,
    )
    predictions = classes[np.argmax(probabilities, axis=1)]
    confidence = probabilities.max(axis=1)
    entropy = normalized_entropy(probabilities)
    return PredictionResult(
        predictions=predictions,
        probabilities=probabilities,
        confidence=confidence,
        entropy=entropy,
    )


def compute_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    classes: np.ndarray,
    target_name: str,
) -> dict[str, float]:
    if target_name == "intensity":
        y_true_eval = pd.Series(y_true, dtype="int64").to_numpy()
        y_pred_eval = pd.Series(y_pred, dtype="int64").to_numpy()
    else:
        y_true_eval = y_true.astype(str).to_numpy()
        y_pred_eval = pd.Series(y_pred, dtype="string").astype(str).to_numpy()

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true_eval, y_pred_eval)),
        "macro_f1": float(f1_score(y_true_eval, y_pred_eval, average="macro")),
    }
    try:
        metrics["log_loss"] = float(log_loss(y_true_eval, y_proba, labels=list(classes)))
    except ValueError:
        metrics["log_loss"] = float("nan")

    if target_name == "intensity":
        true_int = y_true_eval
        pred_int = y_pred_eval
        metrics["mae"] = float(mean_absolute_error(true_int, pred_int))
        metrics["quadratic_kappa"] = float(
            cohen_kappa_score(true_int, pred_int, weights="quadratic")
        )

    return metrics


def extract_feature_importances(model: Pipeline) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    coefficients = classifier.coef_
    if coefficients.ndim == 1:
        magnitude = np.abs(coefficients)
    else:
        magnitude = np.abs(coefficients).mean(axis=0)

    frame = pd.DataFrame({"feature_name": feature_names, "importance": magnitude})
    frame["group"] = frame["feature_name"].map(_feature_group)
    frame = frame.sort_values("importance", ascending=False).reset_index(drop=True)
    return frame


def _feature_group(name: str) -> str:
    if name.startswith("text__"):
        return "text_ngrams"
    if name.startswith("text_stats__"):
        return "text_stats"
    if name.startswith("num__"):
        return "metadata_numeric"
    if name.startswith("cat__"):
        return "metadata_categorical"
    return "other"


def run_experiment(frame: pd.DataFrame, target_name: str, feature_mode: str) -> ExperimentResult:
    dataset = frame.loc[frame[target_name].notna()].copy()
    y = dataset[target_name]
    classes = np.array(sorted(y.unique()))
    splitter, evaluation_mode = choose_splitter(y)

    oof_probabilities = np.zeros((len(dataset), len(classes)), dtype=float)
    oof_predictions = np.empty(len(dataset), dtype=object)
    oof_confidence = np.zeros(len(dataset), dtype=float)
    oof_entropy = np.zeros(len(dataset), dtype=float)

    if splitter is None:
        model = build_pipeline(feature_mode)
        model.fit(dataset, y)
        probabilities = align_probabilities(
            model.predict_proba(dataset),
            model.named_steps["classifier"].classes_,
            classes,
        )
        predictions = classes[np.argmax(probabilities, axis=1)]
        oof_probabilities[:] = probabilities
        oof_predictions[:] = predictions
        oof_confidence[:] = probabilities.max(axis=1)
        oof_entropy[:] = normalized_entropy(probabilities)
    else:
        for train_idx, valid_idx in splitter.split(dataset, y):
            train_frame = dataset.iloc[train_idx]
            valid_frame = dataset.iloc[valid_idx]
            fold_model = build_pipeline(feature_mode)
            fold_model.fit(train_frame, y.iloc[train_idx])
            fold_probabilities = align_probabilities(
                fold_model.predict_proba(valid_frame),
                fold_model.named_steps["classifier"].classes_,
                classes,
            )
            oof_probabilities[valid_idx] = fold_probabilities
            oof_predictions[valid_idx] = classes[np.argmax(fold_probabilities, axis=1)]
            oof_confidence[valid_idx] = fold_probabilities.max(axis=1)
            oof_entropy[valid_idx] = normalized_entropy(fold_probabilities)

        model = build_pipeline(feature_mode)
        model.fit(dataset, y)

    metrics = compute_metrics(y, oof_predictions, oof_probabilities, classes, target_name)
    feature_importances = extract_feature_importances(model)
    return ExperimentResult(
        target_name=target_name,
        feature_mode=feature_mode,
        classes_=list(classes),
        evaluation_mode=evaluation_mode,
        model=model,
        oof_predictions=oof_predictions,
        oof_confidence=oof_confidence,
        oof_entropy=oof_entropy,
        oof_probabilities=oof_probabilities,
        metrics=metrics,
        feature_importances=feature_importances,
    )
