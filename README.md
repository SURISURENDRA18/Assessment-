# Emotional Understanding and Guidance System

This project builds a local, end-to-end pipeline for messy reflection data. It predicts emotional state and intensity, estimates uncertainty, recommends what the user should do next and when to do it, and generates analysis artifacts such as ablation results, feature understanding, and error analysis.

The repository is ready to run fully offline with `pandas`, `scikit-learn`, and `joblib`. Because the interview dataset was not present in the workspace, the repo includes a small synthetic sample at `data/sample_dataset.csv` for smoke testing. Drop the real dataset at `data/dataset.csv` and rerun the same command.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m src.run_pipeline
```

If your interview file is elsewhere:

```bash
python3 -m src.run_pipeline --data /path/to/your_dataset.csv
```

## Approach

The system is deliberately designed for noisy, incomplete real-world data instead of clean textbook classification.

- Emotional state:
  We treat state prediction as multiclass classification using a linear probabilistic model over TF-IDF text features, text-derived behavioral cues, and structured metadata.
- Intensity:
  We also model intensity as classification rather than regression. The target is discrete (`1` to `5`), labels are likely noisy, and class probabilities are useful for downstream uncertainty. We still evaluate intensity with ordinal metrics like MAE and quadratic weighted kappa.
- Uncertainty:
  Confidence combines classifier probabilities with penalties for short text, ambiguous wording, missing metadata, and contradictory signals. `uncertain_flag = 1` when the system should avoid acting overconfident.
- Decision layer:
  Recommendations are rule-based on top of the predictions. This keeps the system interpretable and robust for product use. Inputs include predicted state, intensity, stress, energy, and time of day.
- Robustness:
  Missing numeric values are imputed, missingness is preserved as a feature, and short/noisy reflections are handled with uncertainty-aware fallbacks.

## Feature Engineering

The model uses two families of inputs.

- Text:
  `journal_text` is cleaned and encoded with TF-IDF n-grams. We also add lightweight text behavior features like word count, ambiguity cue count, negation count, calm cues, activation cues, and positive/negative cue counts.
- Metadata:
  `ambience_type`, `duration_min`, `sleep_hours`, `energy_level`, `stress_level`, `time_of_day`, `previous_day_mood`, `face_emotion_hint`, and `reflection_quality`.

Additional derived features:

- `stress_energy_gap`
- `sleep_debt_hours`
- `missing_metadata_count`
- `missing_metadata_ratio`

## Model Choice

The main model is a `LogisticRegression` classifier inside a `ColumnTransformer` pipeline.

Why this choice:

- Works well on small to medium tabular + text datasets.
- Trains locally and quickly.
- Produces probabilities for uncertainty.
- Coefficients stay interpretable for feature analysis.
- Easy to ship to edge-friendly linear alternatives later.

## Outputs

Running the pipeline writes:

- `predictions.csv`
- `ERROR_ANALYSIS.md`
- `outputs/ablation_study.csv`
- `outputs/detailed_predictions.csv`
- `outputs/feature_summary.md`
- `outputs/metrics.json`
- `outputs/state_model.joblib`
- `outputs/intensity_model.joblib`

## Ablation Study

The code automatically compares:

- `text_only`
- `text_metadata`

This is written to `outputs/ablation_study.csv`.

## File Guide

- `src/features.py`: schema validation, normalization, and feature engineering
- `src/modeling.py`: training, cross-validation, metrics, and feature importance
- `src/decision_engine.py`: uncertainty, action timing, and supportive messages
- `src/reporting.py`: feature report and error analysis generation
- `src/run_pipeline.py`: end-to-end entrypoint

## Notes for the Interview

- If the interviewer asks why intensity is not modeled as pure regression:
  the label is ordinal and discrete, probability outputs are useful, and classification is more stable under label noise.
- If they ask why the decision layer is rule-based:
  it keeps the system auditable, easy to tune with clinicians/product teams, and less brittle than learning actions from weak labels that do not exist yet.
- If they ask about uncertainty:
  point to low-confidence probabilities, entropy, short-text penalties, missing data penalties, and contradiction penalties.
