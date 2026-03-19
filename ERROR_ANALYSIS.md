# Error Analysis

Generated from `/Users/surisurendra/Desktop/new project/data/Sample_arvyax_reflective_dataset.xlsx - Dataset_120 (2).csv`.

This report prioritizes out-of-fold errors because they better reflect real deployment behavior than train-set predictions.

## High-level patterns

- Rows analyzed: 1200
- State misses: 431
- Intensity MAE (OOF): 1.444
- Low-confidence rows: 483

## Failure cases

### Case 1: 707

- Text: `I guess breathing slowed down.`
- True state/intensity: `mixed` / `1`
- Predicted state/intensity: `calm` / `5`
- Confidence: `0.287`
- What went wrong: the reflection is very short, which makes subtle states hard to separate; text and metadata disagreed with each other.
- How to improve: collect one follow-up reflection prompt when the text is too short; treat conflicting face/text/context signals as a separate uncertainty feature; use ordinal-aware training or cost-sensitive intensity loss.

### Case 2: 673

- Text: `it was fine`
- True state/intensity: `restless` / `1`
- Predicted state/intensity: `calm` / `5`
- Confidence: `0.117`
- What went wrong: the reflection is very short, which makes subtle states hard to separate; the wording contains hedge or mixed cues; text and metadata disagreed with each other.
- How to improve: collect one follow-up reflection prompt when the text is too short; treat conflicting face/text/context signals as a separate uncertainty feature; use ordinal-aware training or cost-sensitive intensity loss.

### Case 3: 971

- Text: `a little lighter`
- True state/intensity: `restless` / `5`
- Predicted state/intensity: `calm` / `1`
- Confidence: `0.251`
- What went wrong: the reflection is very short, which makes subtle states hard to separate; text and metadata disagreed with each other.
- How to improve: collect one follow-up reflection prompt when the text is too short; treat conflicting face/text/context signals as a separate uncertainty feature; use ordinal-aware training or cost-sensitive intensity loss.

### Case 4: 783

- Text: `a little lighter`
- True state/intensity: `neutral` / `1`
- Predicted state/intensity: `calm` / `5`
- Confidence: `0.177`
- What went wrong: the reflection is very short, which makes subtle states hard to separate; text and metadata disagreed with each other.
- How to improve: collect one follow-up reflection prompt when the text is too short; treat conflicting face/text/context signals as a separate uncertainty feature; use ordinal-aware training or cost-sensitive intensity loss.

### Case 5: 522

- Text: `still a bit off tbh`
- True state/intensity: `mixed` / `5`
- Predicted state/intensity: `restless` / `1`
- Confidence: `0.185`
- What went wrong: the reflection is very short, which makes subtle states hard to separate; text and metadata disagreed with each other.
- How to improve: collect one follow-up reflection prompt when the text is too short; treat conflicting face/text/context signals as a separate uncertainty feature; use ordinal-aware training or cost-sensitive intensity loss.

### Case 6: 984

- Text: `okay session`
- True state/intensity: `focused` / `5`
- Predicted state/intensity: `calm` / `1`
- Confidence: `0.121`
- What went wrong: the reflection is extremely short, so the model had almost no semantic signal; the wording contains hedge or mixed cues; text and metadata disagreed with each other; the predicted class landed in the right broad bucket but missed the finer label.
- How to improve: collect one follow-up reflection prompt when the text is too short; treat conflicting face/text/context signals as a separate uncertainty feature; use ordinal-aware training or cost-sensitive intensity loss.

### Case 7: 636

- Text: `during the session helped me plan my day. after some time mind was all over the place.`
- True state/intensity: `overwhelmed` / `5`
- Predicted state/intensity: `restless` / `1`
- Confidence: `0.597`
- What went wrong: text and metadata disagreed with each other; the predicted class landed in the right broad bucket but missed the finer label.
- How to improve: treat conflicting face/text/context signals as a separate uncertainty feature; use ordinal-aware training or cost-sensitive intensity loss.

### Case 8: 979

- Text: `okay session`
- True state/intensity: `mixed` / `1`
- Predicted state/intensity: `calm` / `5`
- Confidence: `0.095`
- What went wrong: the reflection is extremely short, so the model had almost no semantic signal; the wording contains hedge or mixed cues; text and metadata disagreed with each other.
- How to improve: collect one follow-up reflection prompt when the text is too short; treat conflicting face/text/context signals as a separate uncertainty feature; use ordinal-aware training or cost-sensitive intensity loss.

### Case 9: 663

- Text: `at first felt better after a bit.`
- True state/intensity: `restless` / `5`
- Predicted state/intensity: `mixed` / `1`
- Confidence: `0.267`
- What went wrong: text and metadata disagreed with each other.
- How to improve: treat conflicting face/text/context signals as a separate uncertainty feature; use ordinal-aware training or cost-sensitive intensity loss.

### Case 10: 875

- Text: `a little lighter`
- True state/intensity: `mixed` / `5`
- Predicted state/intensity: `calm` / `1`
- Confidence: `0.241`
- What went wrong: the reflection is very short, which makes subtle states hard to separate; text and metadata disagreed with each other.
- How to improve: collect one follow-up reflection prompt when the text is too short; treat conflicting face/text/context signals as a separate uncertainty feature; use ordinal-aware training or cost-sensitive intensity loss.

## Takeaways

- Ambiguous and extremely short reflections push the model toward priors from metadata and class frequency.
- Conflicting signals are common: stress, face hint, and text may each point in a different direction.
- The uncertainty flag is important because some rows are genuinely under-specified rather than simply misclassified.
- Label cleanup and richer supervision for intensity would likely improve the system more than a larger local model alone.