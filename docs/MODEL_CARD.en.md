# Model card

**Idiomas / Languages:** [Español](MODEL_CARD.md) · English (UK) (this file)

## Description
Binary OK / NO_OK classifier for photographs of industrial fabrics. `Qwen/Qwen3-VL-2B-Instruct` backbone
adapted with LoRA/DoRA on the text decoder, plus a linear head on the hidden state of the last token.
Developed as a final-year degree project (TFG).

## Intended use
Support for visual quality inspection of fabrics of the same type, lighting and camera as the
training dataset. It is **not** intended to be the sole quality barrier, nor for fabrics or
capture conditions different from those of the dataset.

## Data
Photographs organised into `OK` and `NO_OK`. Provenance, size and licence of the dataset: see
[`data/README.en.md`](../data/README.en.md) (to be completed before the final submission). Splits
are versioned in `data/splits/`, with no group leakage between test, train and validation.

## Training
Hyperparameters (LoRA rank, DoRA, learning rates) chosen with Optuna + stratified, group-aware
cross-validation; final retraining with early stopping; evaluation on the test set **only once**.
Details in [`DESIGN.en.md`](DESIGN.en.md).

## Metrics
**Pending**: the pipeline has not yet been run on the real dataset. Once it is, `make report` generates
`reports/RESULTS.en.md` (metrics, confusion matrix, ROC/PR) and injects them into the README. Main metric:
F1 of the defect class; the defect recall (missed defects) is also reported, which is what matters most in practice.

## Limitations and risks
- Performance outside the dataset's distribution (other fabric, lighting or camera) has not been measured.
- A false negative (a defect marked as OK) lets a defective piece through; the default threshold
  (argmax) is not tuned to any particular business cost.
- A test set of limited size gives wide confidence intervals: do not over-interpret small differences.
- The natural-language explanation is optional and has not been validated; it never decides the verdict.
- The base model is under its own licence (Qwen3-VL): check its terms before any commercial use.

## How to use it
`python -m textile_defect.inference.predict path/to/image [--explain]`
