from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .features import TEXT_COLUMN

ACTIONS = [
    "box_breathing",
    "journaling",
    "grounding",
    "deep_work",
    "yoga",
    "sound_therapy",
    "light_planning",
    "rest",
    "movement",
    "pause",
]

WHEN_OPTIONS = [
    "now",
    "within_15_min",
    "later_today",
    "tonight",
    "tomorrow_morning",
]

STATE_BUCKETS = {
    "agitated": {
        "anxious",
        "overwhelmed",
        "restless",
        "stressed",
        "frustrated",
        "panic",
        "uneasy",
        "tense",
        "wired",
    },
    "depleted": {
        "tired",
        "sad",
        "drained",
        "low",
        "heavy",
        "burnt_out",
        "exhausted",
        "numb",
        "foggy",
    },
    "positive": {
        "calm",
        "content",
        "focused",
        "energized",
        "hopeful",
        "peaceful",
        "steady",
        "good",
        "clear",
    },
    "reflective": {
        "reflective",
        "mixed",
        "uncertain",
        "contemplative",
        "thoughtful",
        "processing",
        "curious",
    },
}

UNCERTAINTY_FEATURE_COLUMNS = [
    "base_confidence",
    "state_confidence",
    "intensity_confidence",
    "state_entropy",
    "intensity_entropy",
    "missing_metadata_ratio",
    "signal_conflict_score",
    "text_length_words",
    "ambiguous_cue_count",
]


@dataclass
class UncertaintyCalibrator:
    model: LogisticRegression
    threshold: float
    error_definition: str


def state_to_bucket(state: Any) -> str:
    label = "" if pd.isna(state) else str(state).strip().lower()
    label = label.replace(" ", "_")
    for bucket, keywords in STATE_BUCKETS.items():
        if label in keywords:
            return bucket
        if any(keyword in label for keyword in keywords):
            return bucket
    return "neutral"


def metadata_hint_bucket(row: pd.Series) -> str:
    face_hint = state_to_bucket(row.get("face_emotion_hint", "missing"))
    previous_mood = state_to_bucket(row.get("previous_day_mood", "missing"))
    stress = float_or_none(row.get("stress_level"))
    energy = float_or_none(row.get("energy_level"))

    if face_hint != "neutral":
        return face_hint
    if previous_mood != "neutral":
        return previous_mood
    if stress is not None and stress >= 4:
        return "agitated"
    if energy is not None and energy <= 2:
        return "depleted"
    if energy is not None and energy >= 4 and (stress is None or stress <= 2):
        return "positive"
    return "neutral"


def float_or_none(value: Any) -> float | None:
    if pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def compute_signal_conflict(row: pd.Series) -> float:
    predicted_bucket = state_to_bucket(row["predicted_state"])
    metadata_bucket = metadata_hint_bucket(row)
    score = 0.0

    if metadata_bucket != "neutral" and metadata_bucket != predicted_bucket:
        score += 0.28

    face_hint_bucket = state_to_bucket(row.get("face_emotion_hint", "missing"))
    if face_hint_bucket != "neutral" and face_hint_bucket != predicted_bucket:
        score += 0.22

    stress = float_or_none(row.get("stress_level"))
    energy = float_or_none(row.get("energy_level"))
    intensity = float_or_none(row.get("predicted_intensity"))

    if predicted_bucket == "positive" and stress is not None and stress >= 4:
        score += 0.15
    if predicted_bucket == "depleted" and energy is not None and energy >= 4:
        score += 0.12
    if predicted_bucket == "agitated" and stress is not None and stress <= 2:
        score += 0.12
    if predicted_bucket == "positive" and intensity is not None and intensity >= 4 and energy is not None and energy <= 2:
        score += 0.12

    if row.get("negative_cue_count", 0.0) > row.get("positive_cue_count", 0.0) + 1 and predicted_bucket == "positive":
        score += 0.12
    if row.get("positive_cue_count", 0.0) > row.get("negative_cue_count", 0.0) + 1 and predicted_bucket in {"agitated", "depleted"}:
        score += 0.12

    return float(np.clip(score, 0.0, 1.0))


def combine_confidence(row: pd.Series) -> float:
    state_conf = float(row["state_confidence"])
    intensity_conf = float(row["intensity_confidence"])
    confidence = (
        0.55 * state_conf
        + 0.25 * intensity_conf
        + 0.10 * (1.0 - float(row["missing_metadata_ratio"]))
        + 0.10 * (1.0 - float(row["signal_conflict_score"]))
    )

    if row["text_length_words"] <= 2:
        confidence -= 0.10
    elif row["text_length_words"] <= 5:
        confidence -= 0.04

    confidence -= min(0.10, 0.03 * float(row["ambiguous_cue_count"]))
    confidence -= 0.05 * float(row["state_entropy"])
    confidence -= 0.03 * float(row["intensity_entropy"])
    return float(np.clip(confidence, 0.0, 1.0))


def uncertain_flag(row: pd.Series) -> int:
    if row["confidence"] < 0.58:
        return 1
    if row["state_confidence"] < 0.45 or row["intensity_confidence"] < 0.40:
        return 1
    if row["signal_conflict_score"] >= 0.45:
        return 1
    if row["text_length_words"] <= 2 and row["confidence"] < 0.70:
        return 1
    return 0


def add_uncertainty_features(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    enriched["signal_conflict_score"] = enriched.apply(compute_signal_conflict, axis=1)
    enriched["base_confidence"] = enriched.apply(combine_confidence, axis=1)
    return enriched


def build_uncertainty_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame[UNCERTAINTY_FEATURE_COLUMNS].copy()
    features["text_length_words"] = features["text_length_words"].clip(upper=40)
    return features


def select_uncertainty_threshold(error_probabilities: np.ndarray, error_targets: np.ndarray) -> float:
    best_score = -1.0
    best_threshold = 0.5
    best_flag_rate = 1.0

    for threshold in np.linspace(0.05, 0.95, 181):
        flags = (error_probabilities >= threshold).astype(int)
        positives = error_targets == 1
        negatives = error_targets == 0
        true_positive_rate = float(flags[positives].mean()) if positives.any() else 0.0
        true_negative_rate = float((flags[negatives] == 0).mean()) if negatives.any() else 0.0
        balanced_accuracy = (true_positive_rate + true_negative_rate) / 2.0
        flag_rate = float(flags.mean())

        if balanced_accuracy > best_score or (
            np.isclose(balanced_accuracy, best_score) and flag_rate < best_flag_rate
        ):
            best_score = balanced_accuracy
            best_threshold = float(threshold)
            best_flag_rate = flag_rate

    return best_threshold


def fit_uncertainty_calibrator(frame: pd.DataFrame) -> UncertaintyCalibrator:
    required_columns = {"actual_state", "actual_intensity", "predicted_state", "predicted_intensity"}
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise ValueError(
            "Cannot fit uncertainty calibrator without columns: " + ", ".join(missing)
        )

    error_targets = (
        (frame["actual_state"].astype(str) != frame["predicted_state"].astype(str))
        | (
            frame["actual_intensity"].astype(float)
            .sub(frame["predicted_intensity"].astype(float))
            .abs()
            >= 2.0
        )
    ).astype(int)

    features = build_uncertainty_feature_frame(frame)
    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(features, error_targets)
    error_probabilities = model.predict_proba(features)[:, 1]
    threshold = select_uncertainty_threshold(error_probabilities, error_targets.to_numpy())
    return UncertaintyCalibrator(
        model=model,
        threshold=threshold,
        error_definition="state_miss_or_intensity_gap_gte_2",
    )


def apply_uncertainty_calibrator(
    frame: pd.DataFrame,
    calibrator: UncertaintyCalibrator,
) -> pd.DataFrame:
    enriched = frame.copy()
    features = build_uncertainty_feature_frame(enriched)
    error_probabilities = calibrator.model.predict_proba(features)[:, 1]
    enriched["confidence"] = np.clip(1.0 - error_probabilities, 0.0, 1.0)
    enriched["uncertain_flag"] = (error_probabilities >= calibrator.threshold).astype(int)
    enriched["error_risk_score"] = error_probabilities
    return enriched


def apply_heuristic_uncertainty(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    enriched["confidence"] = enriched["base_confidence"]
    enriched["uncertain_flag"] = enriched.apply(uncertain_flag, axis=1)
    enriched["error_risk_score"] = 1.0 - enriched["confidence"]
    return enriched


def decide_action(row: pd.Series) -> tuple[str, str]:
    bucket = state_to_bucket(row["predicted_state"])
    stress = float_or_none(row.get("stress_level")) or 3.0
    energy = float_or_none(row.get("energy_level")) or 3.0
    intensity = float_or_none(row.get("predicted_intensity")) or 3.0
    time_of_day = str(row.get("time_of_day", "missing")).lower()

    scores = {action: 0.0 for action in ACTIONS}

    if bucket == "agitated":
        scores["box_breathing"] += 3.0
        scores["grounding"] += 2.8
        scores["pause"] += 2.2
        scores["journaling"] += 1.3
    elif bucket == "depleted":
        scores["rest"] += 3.2
        scores["sound_therapy"] += 1.8
        scores["movement"] += 1.4
        scores["yoga"] += 1.1
    elif bucket == "positive":
        scores["deep_work"] += 3.2
        scores["light_planning"] += 1.7
        scores["movement"] += 1.0
    elif bucket == "reflective":
        scores["journaling"] += 3.0
        scores["light_planning"] += 2.0
        scores["yoga"] += 1.0
    else:
        scores["light_planning"] += 2.2
        scores["pause"] += 1.2
        scores["movement"] += 1.0

    if stress >= 4:
        scores["box_breathing"] += 2.0
        scores["grounding"] += 1.8
        scores["pause"] += 1.5
        scores["deep_work"] -= 2.2

    if energy <= 2:
        scores["rest"] += 2.3
        scores["sound_therapy"] += 1.0
        scores["deep_work"] -= 2.0
        scores["movement"] -= 0.4

    if energy >= 4 and stress <= 3:
        scores["deep_work"] += 2.0
        scores["movement"] += 1.1
        scores["light_planning"] += 0.6

    if intensity >= 4 and bucket == "agitated":
        scores["box_breathing"] += 1.2
        scores["grounding"] += 1.0

    if intensity >= 4 and bucket == "depleted":
        scores["rest"] += 1.5

    if "night" in time_of_day or "evening" in time_of_day:
        scores["rest"] += 1.3
        scores["sound_therapy"] += 0.8
        scores["deep_work"] -= 1.8

    if "morning" in time_of_day:
        scores["deep_work"] += 0.8
        scores["movement"] += 0.6

    if "afternoon" in time_of_day:
        scores["light_planning"] += 0.4

    best_action = max(ACTIONS, key=lambda action: (scores[action], -ACTIONS.index(action)))
    best_when = decide_when(best_action, bucket, stress, energy, intensity, time_of_day)
    return best_action, best_when


def decide_when(
    action: str,
    bucket: str,
    stress: float,
    energy: float,
    intensity: float,
    time_of_day: str,
) -> str:
    if action in {"box_breathing", "grounding", "pause"}:
        if stress >= 4 or intensity >= 4:
            return "now"
        return "within_15_min"

    if action == "deep_work":
        if energy >= 4 and stress <= 3 and any(slot in time_of_day for slot in ("morning", "afternoon")):
            return "now"
        if any(slot in time_of_day for slot in ("evening", "night")):
            return "tomorrow_morning"
        return "within_15_min"

    if action == "journaling":
        if bucket in {"agitated", "reflective"}:
            return "within_15_min"
        return "later_today"

    if action in {"rest", "sound_therapy"}:
        if any(slot in time_of_day for slot in ("evening", "night")):
            return "tonight"
        if energy <= 2:
            return "now"
        return "later_today"

    if action == "movement":
        if any(slot in time_of_day for slot in ("morning", "afternoon")) and energy >= 3:
            return "within_15_min"
        if "night" in time_of_day:
            return "tomorrow_morning"
        return "later_today"

    if action == "light_planning":
        if energy >= 3 and stress <= 3:
            return "within_15_min"
        return "later_today"

    if action == "yoga":
        if "morning" in time_of_day:
            return "within_15_min"
        if any(slot in time_of_day for slot in ("evening", "night")):
            return "tonight"
        return "later_today"

    return "within_15_min"


def supportive_message(row: pd.Series) -> str:
    bucket = state_to_bucket(row["predicted_state"])
    action = row["what_to_do"]
    when = row["when_to_do"].replace("_", " ")
    phrases = {
        "agitated": "You seem a bit activated right now.",
        "depleted": "You seem low on emotional and physical bandwidth.",
        "positive": "You seem relatively steady right now.",
        "reflective": "You seem thoughtful and still processing things.",
        "neutral": "Your signals are fairly mixed right now.",
    }
    action_phrases = {
        "box_breathing": "A short box breathing reset can lower the immediate load.",
        "grounding": "A quick grounding exercise can help stabilize your attention.",
        "pause": "A brief pause before the next step should help you reset.",
        "journaling": "A few lines of journaling can turn vague feelings into something clearer.",
        "deep_work": "This looks like a workable window for focused effort.",
        "rest": "Rest is likely the highest-value move before pushing harder.",
        "sound_therapy": "Gentle sound and lower stimulation may help you settle.",
        "movement": "A little movement may lift energy without asking too much.",
        "light_planning": "A light planning pass can create structure without overwhelm.",
        "yoga": "A short yoga flow can reconnect breath, body, and attention.",
    }
    base = phrases.get(bucket, phrases["neutral"])
    action_text = action_phrases.get(action, "A small supportive step is probably best.")
    if row["uncertain_flag"] == 1:
        return f"{base} The signal is a little noisy, so keep it gentle. {action_text} Try it {when}."
    return f"{base} {action_text} Try it {when}."


def apply_postprocessing(
    frame: pd.DataFrame,
    uncertainty_calibrator: UncertaintyCalibrator | None = None,
    fit_uncertainty: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, UncertaintyCalibrator]:
    enriched = add_uncertainty_features(frame)

    learned_calibrator: UncertaintyCalibrator | None = None
    if fit_uncertainty:
        learned_calibrator = fit_uncertainty_calibrator(enriched)
        uncertainty_calibrator = learned_calibrator

    if uncertainty_calibrator is None:
        enriched = apply_heuristic_uncertainty(enriched)
    else:
        enriched = apply_uncertainty_calibrator(enriched, uncertainty_calibrator)

    decisions = enriched.apply(decide_action, axis=1)
    enriched["what_to_do"] = [item[0] for item in decisions]
    enriched["when_to_do"] = [item[1] for item in decisions]
    enriched["supportive_message"] = enriched.apply(supportive_message, axis=1)
    enriched["text_preview"] = enriched[TEXT_COLUMN].astype(str).str.slice(0, 120)

    if fit_uncertainty and learned_calibrator is not None:
        return enriched, learned_calibrator
    return enriched

