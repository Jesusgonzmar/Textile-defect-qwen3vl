# Textile fabric defect detection with Qwen3-VL-2B

[![CI](https://github.com/Jesusgonzmar/textile-defect-qwen3vl/actions/workflows/ci.yml/badge.svg)](https://github.com/Jesusgonzmar/textile-defect-qwen3vl/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

**Idiomas / Languages:** [Español](README.md) · English (UK) (this file)

Final-year degree project (TFG): binary classification (**OK / NO_OK**) of photographs of
industrial fabrics by fine-tuning a vision-language model (**Qwen3-VL-2B-Instruct**) with
**LoRA/DoRA**, with hyperparameter selection by **Optuna**, **stratified, group-aware
cross-validation** and **early stopping**, all runnable on the **free T4 GPU in Google Colab**.

> The aim of this repository is not just a number, but a number you can **trust**:
> splits free of data leakage (near-duplicates included), a test set that is evaluated
> **only once** by design, and a metric centred on the class that matters (the defect).

## Key design decisions

| Decision | Reason |
|---|---|
| The verdict comes from a **linear head on the hidden state** of the last token, never from generated text | Deterministic, calibratable output; an LLM's text is not a reliable classifier |
| `padding_side="left"` | Guarantees that position `[-1]` is always the last real token of each sample |
| Splits with `StratifiedGroupKFold` + perceptual hashing | Near-duplicate images can never end up split between train and test |
| `verify_splits` recomputes every pairwise distance | Independently audits the greedy grouping used by the audit step |
| Test set evaluated **once**, on the **best checkpoint** stored on disk | Prevents repeatedly "peeking" at the test set and evaluating a last-epoch model instead of the best one |
| F1 of the **defect** class as the main metric + class weights | Letting a defect through is the costly mistake |
| `float16` (not `bfloat16`) by default | The T4 does not accelerate bfloat16: ~10-20x slower in a real run |
| Natural-language explanation **decoupled** from the verdict (`disable_adapter()`) | The explanation can never contradict or change the decision |

The full reasoning, and what is **not** verified, is in [`docs/DESIGN.en.md`](docs/DESIGN.en.md).

## Structure

```
src/textile_defect/
  config.py  prompts.py  utils.py     central configuration, pinned prompts, utilities
  data/        audit_dataset  splits  build_final_dataset  verify_splits        (Phases 1-3)
  models/      classifier                                                       (Phase 4)
  training/    train_fold  optuna_search                                        (Phases 5-6)
  evaluation/  prompt_validation  final_evaluation  error_analysis  report      (Phases 7-8)
  inference/   predict                                                          (Phase 9)
configs/default.yaml      hyperparameters and paths (everything optional)
notebooks/                colab_pipeline.ipynb (es) and colab_pipeline.en.ipynb (en): full run in Colab
tests/                    CPU test suite (tiny Llama model)
docs/                     DESIGN.md, MODEL_CARD.md (and their English .en.md versions)
data/splits/              test.json and trainval_folds.json (versioned: the split is auditable)
```

The data (`data/raw`, `data/processed`) and the checkpoints (`models/`) are **not** in git: they live in Google Drive.

## Project status

- [x] Phase 1 - Dataset audit (perceptual hash, corrupt files, unique ids)
- [x] Phase 2 - Group-aware train/validation/test split + independent verification
- [x] Phase 3 - Image preprocessing and final JSON
- [x] Phase 4 - Classifier architecture (Qwen3-VL + LoRA/DoRA + head)
- [x] Phase 5 - Training loop (early stopping, best-epoch checkpoint)
- [x] Phase 6 - Hyperparameter search (Optuna + K-fold + HyperbandPruner, resumable via SQLite)
- [x] Phase 7 - Final retraining and a single evaluation on the test set
- [x] Phase 8 - Error analysis
- [x] Phase 9 - Inference + optional decoupled explanation
- [ ] **Full run on the real dataset and final results** (pending)

## Installation

```bash
git clone https://github.com/Jesusgonzmar/textile-defect-qwen3vl.git
cd textile-defect-qwen3vl
pip install -e ".[dev]"        # in Colab, torch is already installed
```

## How to run (Google Colab, free T4)

The easiest route is [`notebooks/colab_pipeline.en.ipynb`](notebooks/colab_pipeline.en.ipynb) (Spanish version: [`colab_pipeline.ipynb`](notebooks/colab_pipeline.ipynb)). By hand:

```python
# FIRST cell, before importing torch (memory fragmentation with dynamic resolution)
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
```

```bash
make audit      # Phase 1  -> data/processed/manifest.csv
make splits     # Phase 2  -> data/splits/*.json
make build      # Phase 3  -> data/final/dataset.json
make verify     #            independent leakage audit (exit 1 if any)
python -m textile_defect.models.classifier   # checks the LoRA target_modules against the real model
make prompts    # prompt validation (frozen backbone)
make optuna     # Phase 6  (resumable: if Colab disconnects, just run it again)
make final      # Phase 7  (evaluates the test set ONCE; --force only to repeat it deliberately)
make errors     # Phase 8
make report     # figures + RESULTS.md / RESULTS.en.md + the table below (in both READMEs)
```

Inference on new images:

```bash
python -m textile_defect.inference.predict path/to/image_or_folder [--explain]
```

## Tests

```bash
make test       # full suite on CPU, without downloading the real model
make lint
```

The tests exercise the repository's own logic with a tiny Llama backbone. They do **not**
cover loading the real Qwen3-VL or processing real dynamic-resolution images; that can only
be checked in Colab (see `docs/DESIGN.en.md`, section "Not verified").

## Results

<!-- RESULTS:START -->
There are no results yet: the pipeline is complete and tested, but it has not yet been run
on the real dataset. `make report` will fill in this section from the JSON files in `reports/`.
<!-- RESULTS:END -->

## Bilingual documentation

The README, the documents in `docs/`, `data/README.md`, the `CHANGELOG` and the notebook exist in **Spanish** and in **British English** (`*.en.md`). `make report` fills in the results section of **both** READMEs, with figures in each language (`reports/figures/` and `reports/figures/en/`). A test (`tests/test_docs.py`) checks that the two languages do not drift apart. Code comments and console messages are in Spanish.

## Reproducibility

Fixed seed (`seed: 42` in `configs/default.yaml`). The splits are versioned. The configuration
(paths, hyperparameters, precision) lives in a single YAML file; to use another one, set
`TEXTILE_DEFECT_CONFIG=my.yaml`.

## Limitations

See [`docs/MODEL_CARD.en.md`](docs/MODEL_CARD.en.md). In short: a 2B-parameter model fine-tuned
for one domain is not a guarantee of industrial quality; its performance outside the dataset's
fabric type and lighting has not been measured.

## Licence and citation

MIT (see [`LICENSE`](LICENSE)). If you use this work, please use [`CITATION.cff`](CITATION.cff).
