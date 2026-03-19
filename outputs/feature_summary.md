# Feature Understanding

## Text vs metadata importance

Ablation results below compare a text-only pipeline against a text + metadata pipeline.

| feature_mode  | task      | evaluation_mode | accuracy            | macro_f1            | log_loss           | mae                | quadratic_kappa     |
|---------------|-----------|-----------------|---------------------|---------------------|--------------------|--------------------|---------------------|
| text_only     | state     | cross_validated | 0.6408333333333334  | 0.6426251648346536  | 1.147395889166623  |                    |                     |
| text_only     | intensity | cross_validated | 0.23916666666666667 | 0.23875593479817175 | 1.657735660958336  | 1.4441666666666666 | 0.10116935872838939 |
| text_metadata | state     | cross_validated | 0.5975              | 0.5975040892754383  | 1.2121187375571207 |                    |                     |
| text_metadata | intensity | cross_validated | 0.21833333333333332 | 0.21823230459036652 | 1.7358317831447858 | 1.5266666666666666 | 0.04496047864267594 |

## Group-level importance in the final text + metadata model

| group                | importance         | normalized_share | task      |
|----------------------|--------------------|------------------|-----------|
| metadata_categorical | 3.268599185727745  | 0.0125           | state     |
| metadata_numeric     | 0.8260859083462102 | 0.0032           | state     |
| text_ngrams          | 255.48816853901218 | 0.9788           | state     |
| text_stats           | 1.4443513687693397 | 0.0055           | state     |
| metadata_categorical | 3.1573459107092052 | 0.0126           | intensity |
| metadata_numeric     | 0.6962337934035445 | 0.0028           | intensity |
| text_ngrams          | 245.0853516008858  | 0.9814           | intensity |
| text_stats           | 0.7998652371474229 | 0.0032           | intensity |

## Most influential state features

| feature_name          | importance | group       |
|-----------------------|------------|-------------|
| text__my              | 0.8021     | text_ngrams |
| text__nothing         | 0.6743     | text_ngrams |
| text__lighter         | 0.6375     | text_ngrams |
| text__mentally        | 0.6087     | text_ngrams |
| text__guess           | 0.5791     | text_ngrams |
| text__distracted      | 0.5716     | text_ngrams |
| text__felt distracted | 0.5657     | text_ngrams |
| text__organized       | 0.5657     | text_ngrams |
| text__tasks           | 0.5656     | text_ngrams |
| text__between         | 0.5381     | text_ngrams |
| text__felt better     | 0.5372     | text_ngrams |
| text__felt lighter    | 0.5269     | text_ngrams |
| text__restless        | 0.5164     | text_ngrams |
| text__to              | 0.5136     | text_ngrams |
| text__things felt     | 0.504      | text_ngrams |

## Most influential intensity features

| feature_name       | importance | group       |
|--------------------|------------|-------------|
| text__honestly     | 0.4957     | text_ngrams |
| text__noticed      | 0.473      | text_ngrams |
| text__still off    | 0.3736     | text_ngrams |
| text__okay session | 0.372      | text_ngrams |
| text__guess        | 0.3576     | text_ngrams |
| text__some         | 0.3529     | text_ngrams |
| text__day          | 0.3517     | text_ngrams |
| text__fine guess   | 0.3493     | text_ngrams |
| text__then         | 0.3448     | text_ngrams |
| text__strangely    | 0.3441     | text_ngrams |
| text__guess back   | 0.3367     | text_ngrams |
| text__reason kept  | 0.3283     | text_ngrams |
| text__was          | 0.3261     | text_ngrams |
| text__some reason  | 0.3252     | text_ngrams |
| text__for some     | 0.3252     | text_ngrams |

## Reading the results

- Text usually carries the richest signal when reflections mention felt emotion directly.
- Metadata becomes more valuable when text is short, vague, or contradictory.
- Sleep, stress, energy, time of day, and prior mood help stabilize decisions even when the text is weak.