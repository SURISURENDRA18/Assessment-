from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .decision_engine import state_to_bucket


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_feature_summary(
    experiments: dict[str, dict[str, Any]],
    ablation: pd.DataFrame,
    output_path: Path,
) -> None:
    final_state_importances = experiments["text_metadata"]["state"].feature_importances
    final_intensity_importances = experiments["text_metadata"]["intensity"].feature_importances

    lines: list[str] = [
        "# Feature Understanding",
        "",
        "## Text vs metadata importance",
        "",
        "Ablation results below compare a text-only pipeline against a text + metadata pipeline.",
        "",
        dataframe_to_markdown(ablation),
        "",
        "## Group-level importance in the final text + metadata model",
        "",
        _group_importance_table(final_state_importances, final_intensity_importances),
        "",
        "## Most influential state features",
        "",
        _top_features_table(final_state_importances),
        "",
        "## Most influential intensity features",
        "",
        _top_features_table(final_intensity_importances),
        "",
        "## Reading the results",
        "",
        "- Text usually carries the richest signal when reflections mention felt emotion directly.",
        "- Metadata becomes more valuable when text is short, vague, or contradictory.",
        "- Sleep, stress, energy, time of day, and prior mood help stabilize decisions even when the text is weak.",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _group_importance_table(
    state_importances: pd.DataFrame,
    intensity_importances: pd.DataFrame,
) -> str:
    summary_rows = []
    for task_name, frame in [("state", state_importances), ("intensity", intensity_importances)]:
        grouped = frame.groupby("group", as_index=False)["importance"].sum()
        grouped["normalized_share"] = grouped["importance"] / grouped["importance"].sum()
        grouped["task"] = task_name
        summary_rows.append(grouped)
    summary = pd.concat(summary_rows, ignore_index=True)
    summary["normalized_share"] = summary["normalized_share"].round(4)
    return dataframe_to_markdown(summary)


def _top_features_table(frame: pd.DataFrame, limit: int = 15) -> str:
    top = frame.head(limit).copy()
    top["importance"] = top["importance"].round(4)
    return dataframe_to_markdown(top)


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    render = frame.fillna("").astype(str)
    headers = list(render.columns)
    widths = {
        header: max(len(header), render[header].map(len).max() if not render.empty else 0)
        for header in headers
    }

    def render_row(values: list[str]) -> str:
        cells = [f" {value.ljust(widths[header])} " for header, value in zip(headers, values)]
        return "|" + "|".join(cells) + "|"

    lines = [
        render_row(headers),
        "|" + "|".join(f"{'-' * (widths[header] + 2)}" for header in headers) + "|",
    ]
    for _, row in render.iterrows():
        lines.append(render_row([row[header] for header in headers]))
    return "\n".join(lines)


def write_error_analysis(frame: pd.DataFrame, dataset_path: Path, output_path: Path) -> None:
    analysis_rows = frame.copy()
    analysis_rows["state_error"] = (
        analysis_rows["actual_state"].astype(str) != analysis_rows["predicted_state"].astype(str)
    ).astype(int)
    analysis_rows["intensity_gap"] = (
        analysis_rows["actual_intensity"].astype(float) - analysis_rows["predicted_intensity"].astype(float)
    ).abs()
    analysis_rows["severity"] = (
        analysis_rows["state_error"] * 2.0
        + analysis_rows["intensity_gap"]
        + analysis_rows["signal_conflict_score"]
        + analysis_rows["confidence"] * analysis_rows["state_error"] * 0.5
    )

    failures = analysis_rows[
        (analysis_rows["state_error"] == 1) | (analysis_rows["intensity_gap"] >= 1.0)
    ].sort_values(["severity", "confidence"], ascending=[False, False])

    if failures.empty:
        failures = analysis_rows.sort_values("confidence", ascending=True).head(10)
    else:
        failures = failures.head(10)

    lines: list[str] = [
        "# Error Analysis",
        "",
        f"Generated from `{dataset_path}`.",
        "",
        "This report prioritizes out-of-fold errors because they better reflect real deployment behavior than train-set predictions.",
        "",
        "## High-level patterns",
        "",
        f"- Rows analyzed: {len(analysis_rows)}",
        f"- State misses: {int(analysis_rows['state_error'].sum())}",
        f"- Intensity MAE (OOF): {analysis_rows['intensity_gap'].mean():.3f}",
        f"- Low-confidence rows: {int((analysis_rows['uncertain_flag'] == 1).sum())}",
        "",
        "## Failure cases",
        "",
    ]

    for idx, (_, row) in enumerate(failures.iterrows(), start=1):
        reasons = explain_failure(row)
        improvements = suggest_improvements(row)
        lines.extend(
            [
                f"### Case {idx}: {row['id']}",
                "",
                f"- Text: `{row['text_preview']}`",
                f"- True state/intensity: `{row['actual_state']}` / `{int(row['actual_intensity'])}`",
                f"- Predicted state/intensity: `{row['predicted_state']}` / `{int(row['predicted_intensity'])}`",
                f"- Confidence: `{row['confidence']:.3f}`",
                f"- What went wrong: {reasons}",
                f"- How to improve: {improvements}",
                "",
            ]
        )

    lines.extend(
        [
            "## Takeaways",
            "",
            "- Ambiguous and extremely short reflections push the model toward priors from metadata and class frequency.",
            "- Conflicting signals are common: stress, face hint, and text may each point in a different direction.",
            "- The uncertainty flag is important because some rows are genuinely under-specified rather than simply misclassified.",
            "- Label cleanup and richer supervision for intensity would likely improve the system more than a larger local model alone.",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def explain_failure(row: pd.Series) -> str:
    reasons: list[str] = []
    if row["text_length_words"] <= 2:
        reasons.append("the reflection is extremely short, so the model had almost no semantic signal")
    elif row["text_length_words"] <= 5:
        reasons.append("the reflection is very short, which makes subtle states hard to separate")

    if row["ambiguous_cue_count"] >= 1:
        reasons.append("the wording contains hedge or mixed cues")

    if row["missing_metadata_ratio"] >= 0.25:
        reasons.append("important contextual fields were missing")

    if row["signal_conflict_score"] >= 0.35:
        reasons.append("text and metadata disagreed with each other")

    if state_to_bucket(row["actual_state"]) == state_to_bucket(row["predicted_state"]):
        reasons.append("the predicted class landed in the right broad bucket but missed the finer label")

    if row["confidence"] >= 0.72 and row["state_error"] == 1:
        reasons.append("the model was confidently wrong, which hints at class overlap or label noise")

    if not reasons:
        reasons.append("the example sits near a decision boundary and the available signals were weak")

    return "; ".join(reasons) + "."


def suggest_improvements(row: pd.Series) -> str:
    suggestions: list[str] = []
    if row["text_length_words"] <= 5:
        suggestions.append("collect one follow-up reflection prompt when the text is too short")
    if row["signal_conflict_score"] >= 0.35:
        suggestions.append("treat conflicting face/text/context signals as a separate uncertainty feature")
    if row["actual_intensity"] != row["predicted_intensity"]:
        suggestions.append("use ordinal-aware training or cost-sensitive intensity loss")
    if row["confidence"] >= 0.72 and row["state_error"] == 1:
        suggestions.append("audit neighboring labels for annotation inconsistency")
    if row["missing_metadata_ratio"] >= 0.25:
        suggestions.append("impute missing values with learned defaults and preserve missingness indicators")
    if not suggestions:
        suggestions.append("add more examples around this boundary state so the classifier sees finer distinctions")
    return "; ".join(suggestions) + "."
