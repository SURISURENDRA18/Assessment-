from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .decision_engine import UncertaintyCalibrator, apply_postprocessing
from .features import (
    CORE_REQUIRED_COLUMNS,
    ID_COLUMN,
    INTENSITY_TARGET,
    STATE_TARGET,
    TEXT_COLUMN,
    prepare_dataframe,
)
from .modeling import predict_with_model, run_experiment
from .reporting import write_error_analysis, write_feature_summary, write_json


def read_csv_columns(path: Path) -> list[str]:
    return list(pd.read_csv(path, nrows=0).columns)


def looks_like_labeled_dataset(path: Path) -> bool:
    columns = set(read_csv_columns(path))
    required = set(CORE_REQUIRED_COLUMNS) | {STATE_TARGET, INTENSITY_TARGET}
    return required.issubset(columns)


def looks_like_prediction_dataset(path: Path) -> bool:
    columns = set(read_csv_columns(path))
    required = set(CORE_REQUIRED_COLUMNS)
    return required.issubset(columns) and not {STATE_TARGET, INTENSITY_TARGET}.issubset(columns)


def discover_candidate_paths(project_root: Path) -> tuple[list[Path], list[Path]]:
    data_dir = project_root / "data"
    if not data_dir.exists():
        return [], []

    labeled: list[Path] = []
    unlabeled: list[Path] = []
    for path in sorted(data_dir.glob("*.csv")):
        try:
            if looks_like_labeled_dataset(path):
                labeled.append(path)
            elif looks_like_prediction_dataset(path):
                unlabeled.append(path)
        except Exception:
            continue
    return labeled, unlabeled


def resolve_default_data_path(project_root: Path) -> Path:
    preferred = project_root / "data" / "dataset.csv"
    if preferred.exists():
        return preferred

    labeled_candidates, _ = discover_candidate_paths(project_root)
    if labeled_candidates:
        return max(labeled_candidates, key=lambda path: path.stat().st_size)

    fallback = project_root / "data" / "sample_dataset.csv"
    if fallback.exists():
        return fallback

    raise FileNotFoundError(
        "No dataset found. Add your interview CSV at data/dataset.csv or provide --data."
    )


def resolve_default_predict_path(project_root: Path, training_path: Path) -> Path | None:
    preferred = project_root / "data" / "test_inputs.csv"
    if preferred.exists():
        return preferred

    _, unlabeled_candidates = discover_candidate_paths(project_root)
    filtered = [path for path in unlabeled_candidates if path.resolve() != training_path.resolve()]
    if not filtered:
        return None
    return max(filtered, key=lambda path: path.stat().st_size)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the emotional understanding pipeline locally.")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to the dataset CSV. Defaults to data/dataset.csv, then data/sample_dataset.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for secondary artifacts such as metrics and feature reports.",
    )
    parser.add_argument(
        "--predict-data",
        type=Path,
        default=None,
        help="Optional unlabeled CSV to score after training. If provided, predictions.csv will be written for this file.",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()
    project_root = Path.cwd()
    data_path = args.data or resolve_default_data_path(project_root)
    predict_path = args.predict_data or resolve_default_predict_path(project_root, data_path)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(data_path)
    frame = prepare_dataframe(raw, require_targets=True)

    experiments: dict[str, dict[str, object]] = {}
    ablation_rows: list[dict[str, object]] = []

    for feature_mode in ["text_only", "text_metadata"]:
        state_result = run_experiment(frame, STATE_TARGET, feature_mode)
        intensity_result = run_experiment(frame, INTENSITY_TARGET, feature_mode)
        experiments[feature_mode] = {"state": state_result, "intensity": intensity_result}

        for task_name, result in [("state", state_result), ("intensity", intensity_result)]:
            metrics_row: dict[str, object] = {
                "feature_mode": feature_mode,
                "task": task_name,
                "evaluation_mode": result.evaluation_mode,
            }
            metrics_row.update(result.metrics)
            ablation_rows.append(metrics_row)

    ablation = pd.DataFrame(ablation_rows)
    ablation.to_csv(output_dir / "ablation_study.csv", index=False)

    best_state_mode = (
        ablation[ablation["task"] == "state"]
        .sort_values(["macro_f1", "accuracy"], ascending=[False, False])
        .iloc[0]["feature_mode"]
    )
    best_intensity_mode = (
        ablation[ablation["task"] == "intensity"]
        .sort_values(["mae", "macro_f1"], ascending=[True, False])
        .iloc[0]["feature_mode"]
    )

    final_state = experiments[str(best_state_mode)]["state"]
    final_intensity = experiments[str(best_intensity_mode)]["intensity"]

    oof_predictions = frame[
        [
            ID_COLUMN,
            TEXT_COLUMN,
            "ambience_type",
            "duration_min",
            "sleep_hours",
            "energy_level",
            "stress_level",
            "time_of_day",
            "previous_day_mood",
            "face_emotion_hint",
            "reflection_quality",
            "text_length_words",
            "ambiguous_cue_count",
            "positive_cue_count",
            "negative_cue_count",
            "missing_metadata_ratio",
        ]
    ].copy()
    oof_predictions["actual_state"] = frame[STATE_TARGET]
    oof_predictions["actual_intensity"] = frame[INTENSITY_TARGET].astype(int)
    oof_predictions["predicted_state"] = final_state.oof_predictions
    oof_predictions["predicted_intensity"] = pd.Series(final_intensity.oof_predictions).astype(int)
    oof_predictions["state_confidence"] = final_state.oof_confidence
    oof_predictions["intensity_confidence"] = final_intensity.oof_confidence
    oof_predictions["state_entropy"] = final_state.oof_entropy
    oof_predictions["intensity_entropy"] = final_intensity.oof_entropy

    oof_result = apply_postprocessing(oof_predictions, fit_uncertainty=True)
    if not isinstance(oof_result, tuple):
        raise RuntimeError("Expected uncertainty calibrator when fitting postprocessing.")
    oof_predictions, uncertainty_calibrator = oof_result
    oof_predictions.to_csv(output_dir / "detailed_predictions.csv", index=False)

    joblib.dump(final_state.model, output_dir / "state_model.joblib")
    joblib.dump(final_intensity.model, output_dir / "intensity_model.joblib")
    joblib.dump(uncertainty_calibrator, output_dir / "uncertainty_calibrator.joblib")

    metrics_payload = {
        "dataset_path": str(data_path),
        "rows": int(len(frame)),
        "ablation": ablation.to_dict(orient="records"),
        "selected_state_model": str(best_state_mode),
        "selected_intensity_model": str(best_intensity_mode),
        "state_metrics": final_state.metrics,
        "intensity_metrics": final_intensity.metrics,
        "uncertainty": {
            "threshold": float(uncertainty_calibrator.threshold),
            "error_definition": uncertainty_calibrator.error_definition,
            "oof_uncertain_rate": float(oof_predictions["uncertain_flag"].mean()),
            "oof_mean_confidence": float(oof_predictions["confidence"].mean()),
        },
    }
    write_json(output_dir / "metrics.json", metrics_payload)
    write_feature_summary(experiments, ablation, output_dir / "feature_summary.md")
    write_error_analysis(oof_predictions, data_path, project_root / "ERROR_ANALYSIS.md")

    if predict_path is not None:
        predict_raw = pd.read_csv(predict_path)
        predict_frame = prepare_dataframe(predict_raw, require_targets=False)
        state_predictions = predict_with_model(
            final_state.model,
            predict_frame,
            final_state.classes_,
        )
        intensity_predictions = predict_with_model(
            final_intensity.model,
            predict_frame,
            final_intensity.classes_,
        )

        predictions = predict_frame[
            [
                ID_COLUMN,
                TEXT_COLUMN,
                "ambience_type",
                "duration_min",
                "sleep_hours",
                "energy_level",
                "stress_level",
                "time_of_day",
                "previous_day_mood",
                "face_emotion_hint",
                "reflection_quality",
                "text_length_words",
                "ambiguous_cue_count",
                "positive_cue_count",
                "negative_cue_count",
                "missing_metadata_ratio",
            ]
        ].copy()
        predictions["predicted_state"] = state_predictions.predictions
        predictions["predicted_intensity"] = pd.Series(intensity_predictions.predictions).astype(int)
        predictions["state_confidence"] = state_predictions.confidence
        predictions["intensity_confidence"] = intensity_predictions.confidence
        predictions["state_entropy"] = state_predictions.entropy
        predictions["intensity_entropy"] = intensity_predictions.entropy
        predictions = apply_postprocessing(
            predictions,
            uncertainty_calibrator=uncertainty_calibrator,
        )
        predictions[
            [
                ID_COLUMN,
                "predicted_state",
                "predicted_intensity",
                "confidence",
                "uncertain_flag",
                "what_to_do",
                "when_to_do",
            ]
        ].to_csv(project_root / "predictions.csv", index=False)
        predictions.to_csv(output_dir / "test_detailed_predictions.csv", index=False)
        print(f"Scored prediction dataset: {predict_path}")
    else:
        oof_predictions[
            [
                ID_COLUMN,
                "predicted_state",
                "predicted_intensity",
                "confidence",
                "uncertain_flag",
                "what_to_do",
                "when_to_do",
            ]
        ].to_csv(project_root / "predictions.csv", index=False)

    print(f"Loaded dataset: {data_path}")
    print(f"Selected state model: {best_state_mode}")
    print(f"Selected intensity model: {best_intensity_mode}")
    print(f"Wrote predictions to: {project_root / 'predictions.csv'}")
    print(f"Wrote secondary artifacts to: {output_dir}")


if __name__ == "__main__":
    main()
