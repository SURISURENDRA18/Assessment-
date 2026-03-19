# Edge / Offline Deployment Plan

## Goal

Run the emotional understanding system fully offline on mobile or other low-resource devices while keeping latency low and behavior interpretable.

## Recommended on-device architecture

Use a two-stage local design:

1. Feature extraction on device
2. Small linear classifier + lightweight rule engine

That means:

- text normalization
- TF-IDF or hashing vectorizer
- a compact multiclass linear model for state
- a compact multiclass linear model for intensity
- deterministic uncertainty + decision logic

## Why this maps well to mobile

- Linear models are tiny compared with transformer models.
- Inference is fast even on older phones.
- No network is required, which is good for privacy and reliability.
- Decision rules remain transparent and easy to audit.

## Size expectations

With a capped vocabulary:

- `4k` to `8k` n-gram features
- 2 linear classifiers
- a small metadata encoder

Typical size can stay in the low MB range. With hashing features or quantized weights, it can go below that.

## Latency expectations

For short reflections:

- text cleanup: a few milliseconds
- vectorization + model inference: usually under `50 ms`
- decision layer + uncertainty logic: effectively negligible

Even with a more feature-rich pipeline, interactive latency should stay comfortably sub-second.

## Tradeoffs

### Small linear model

Pros:

- fast
- stable
- interpretable
- easy to run offline

Cons:

- weaker at subtle semantics
- can miss nuance in very short or contradictory text

### Tiny local transformer

Pros:

- better semantic coverage
- handles paraphrase better

Cons:

- larger memory footprint
- higher latency
- harder to interpret
- more complex mobile deployment

## Practical recommendation

For a production v1, keep the current architecture:

- linear text model
- metadata fusion
- explicit uncertainty
- rule-based action layer

For a production v2, consider:

- replacing TF-IDF with hashing for fixed memory
- exporting weights to ONNX
- quantizing model weights
- keeping the decision layer fully local in Swift/Kotlin

## Handling offline constraints

- Cache the vocabulary or use a hashing vectorizer to avoid dynamic downloads.
- Store model weights with the app bundle.
- Keep all preprocessing deterministic so train and inference behavior match.
- Log only aggregate diagnostics or user-approved records to protect privacy.

## Failure-safe behavior

When the system is uncertain on-device:

- set `uncertain_flag = 1`
- choose a gentle low-risk action like `pause`, `journaling`, or `box_breathing`
- avoid overconfident recommendations like immediate `deep_work`

This is especially important for:

- very short text
- missing sleep/stress/energy fields
- conflicting face/text/context signals

## Mobile product path

1. Run text + metadata inference on device.
2. Store only recent context needed for personalization.
3. Use a lightweight local scheduler for `now`, `later_today`, or `tomorrow_morning`.
4. Sync anonymized metrics later only if the product allows it.
