from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

ID_COLUMN = "id"
TEXT_COLUMN = "journal_text"
STATE_TARGET = "emotional_state"
INTENSITY_TARGET = "intensity"

BASE_NUMERIC_COLUMNS = [
    "duration_min",
    "sleep_hours",
    "energy_level",
    "stress_level",
]

CATEGORICAL_COLUMNS = [
    "ambience_type",
    "time_of_day",
    "previous_day_mood",
    "face_emotion_hint",
    "reflection_quality",
]

TEXT_STAT_COLUMNS = [
    "text_length_words",
    "text_length_chars",
    "exclamation_count",
    "question_count",
    "ambiguous_cue_count",
    "positive_cue_count",
    "negative_cue_count",
    "calm_cue_count",
    "activation_cue_count",
    "negation_count",
]

DERIVED_METADATA_NUMERIC_COLUMNS = [
    "stress_energy_gap",
    "sleep_debt_hours",
    "missing_metadata_count",
    "missing_metadata_ratio",
]

CORE_REQUIRED_COLUMNS = [
    ID_COLUMN,
    TEXT_COLUMN,
    *BASE_NUMERIC_COLUMNS,
    *CATEGORICAL_COLUMNS,
]

NEGATIVE_WORDS = {
    "anxious",
    "uneasy",
    "tense",
    "overwhelmed",
    "sad",
    "heavy",
    "low",
    "tired",
    "drained",
    "restless",
    "stressed",
    "angry",
    "burnt",
    "burned",
    "foggy",
    "numb",
    "down",
    "panic",
    "worried",
    "frustrated",
}

POSITIVE_WORDS = {
    "calm",
    "good",
    "grounded",
    "clear",
    "focused",
    "light",
    "fresh",
    "steady",
    "content",
    "happy",
    "peaceful",
    "energized",
    "ready",
    "hopeful",
    "balanced",
}

CALM_WORDS = {
    "calm",
    "slow",
    "soft",
    "peaceful",
    "quiet",
    "still",
    "steady",
    "grounded",
    "settled",
}

ACTIVATION_WORDS = {
    "ready",
    "energized",
    "alert",
    "awake",
    "active",
    "driven",
    "motivated",
    "sharp",
    "focused",
    "moving",
}

AMBIGUOUS_WORDS = {
    "maybe",
    "kind",
    "sort",
    "unsure",
    "idk",
    "fine",
    "okay",
    "ok",
    "weird",
    "mixed",
    "both",
    "but",
    "though",
    "however",
}

NEGATION_WORDS = {"not", "never", "hardly", "no", "don't", "didn't", "can't", "won't"}


def normalize_label(value: object) -> str:
    text = "" if pd.isna(value) else str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_") or "missing"


def normalize_category(value: object) -> str:
    if pd.isna(value):
        return "missing"
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text or "missing"


def parse_intensity(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    match = re.search(r"\d+", text)
    if not match:
        return np.nan
    intensity = int(match.group())
    return float(np.clip(intensity, 1, 5))


def clean_text(value: object) -> str:
    text = "" if pd.isna(value) else str(value).strip().lower()
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def count_hits(tokens: Iterable[str], lexicon: set[str]) -> int:
    return sum(token in lexicon for token in tokens)


def prepare_dataframe(df: pd.DataFrame, require_targets: bool = True) -> pd.DataFrame:
    required_columns = list(CORE_REQUIRED_COLUMNS)
    if require_targets:
        required_columns.extend([STATE_TARGET, INTENSITY_TARGET])

    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(sorted(missing_columns))
        )

    frame = df.copy()
    frame[TEXT_COLUMN] = frame[TEXT_COLUMN].fillna("").astype(str)

    for column in BASE_NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    metadata_columns = BASE_NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
    frame["missing_metadata_count"] = frame[metadata_columns].isna().sum(axis=1).astype(float)
    frame["missing_metadata_ratio"] = frame["missing_metadata_count"] / float(len(metadata_columns))

    for column in CATEGORICAL_COLUMNS:
        frame[column] = frame[column].map(normalize_category)

    if STATE_TARGET in frame.columns:
        frame[STATE_TARGET] = frame[STATE_TARGET].map(normalize_label)
    else:
        frame[STATE_TARGET] = pd.Series([pd.NA] * len(frame), dtype="string")

    if INTENSITY_TARGET in frame.columns:
        frame[INTENSITY_TARGET] = (
            frame[INTENSITY_TARGET]
            .map(parse_intensity)
            .round()
            .clip(lower=1, upper=5)
            .astype("Int64")
        )
    else:
        frame[INTENSITY_TARGET] = pd.Series([pd.NA] * len(frame), dtype="Int64")

    frame["journal_text_clean"] = frame[TEXT_COLUMN].map(clean_text)
    tokens = frame["journal_text_clean"].map(tokenize)

    frame["text_length_words"] = tokens.map(len).astype(float)
    frame["text_length_chars"] = frame["journal_text_clean"].str.len().astype(float)
    frame["exclamation_count"] = frame[TEXT_COLUMN].astype(str).str.count(r"!").astype(float)
    frame["question_count"] = frame[TEXT_COLUMN].astype(str).str.count(r"\?").astype(float)
    frame["ambiguous_cue_count"] = tokens.map(lambda row: count_hits(row, AMBIGUOUS_WORDS)).astype(float)
    frame["positive_cue_count"] = tokens.map(lambda row: count_hits(row, POSITIVE_WORDS)).astype(float)
    frame["negative_cue_count"] = tokens.map(lambda row: count_hits(row, NEGATIVE_WORDS)).astype(float)
    frame["calm_cue_count"] = tokens.map(lambda row: count_hits(row, CALM_WORDS)).astype(float)
    frame["activation_cue_count"] = tokens.map(lambda row: count_hits(row, ACTIVATION_WORDS)).astype(float)
    frame["negation_count"] = tokens.map(lambda row: count_hits(row, NEGATION_WORDS)).astype(float)

    frame["stress_energy_gap"] = frame["stress_level"] - frame["energy_level"]
    frame["sleep_debt_hours"] = np.maximum(0.0, 7.0 - frame["sleep_hours"].fillna(7.0))

    return frame


def get_feature_spec(feature_mode: str) -> dict[str, list[str] | str]:
    if feature_mode not in {"text_only", "text_metadata"}:
        raise ValueError(f"Unsupported feature mode: {feature_mode}")

    feature_spec: dict[str, list[str] | str] = {
        "text": "journal_text_clean",
        "text_stats": TEXT_STAT_COLUMNS,
        "numeric": [],
        "categorical": [],
    }

    if feature_mode == "text_metadata":
        feature_spec["numeric"] = BASE_NUMERIC_COLUMNS + DERIVED_METADATA_NUMERIC_COLUMNS
        feature_spec["categorical"] = CATEGORICAL_COLUMNS

    return feature_spec
