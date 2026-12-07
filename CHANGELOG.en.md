# Changelog

**Idiomas / Languages:** [Español](CHANGELOG.md) · English (UK) (this file)

All notable changes to this project are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning follows [SemVer](https://semver.org/).

## [0.1.0] - 2026-12-06
First published version. Complete pipeline, tested on CPU; **still no results on the real dataset**.

### Added
- Installable package `textile_defect` (`src/` layout), central YAML configuration and console commands.
- `verify_splits`: independent leakage audit (pairwise phash distances across the final partitions).
- Error analysis with a per-image defect probability; report generator (`report`):
  confusion matrix, ROC/PR, training curves, prompt comparison and Optuna search, with the summary
  injected into the README.
- Options (off by default) in the training loop: gradient accumulation, gradient clipping and seeding.
- Full table of Optuna trials in `reports/optuna_best_params.json`.
- CPU test suite, ruff, GitHub Actions CI, Colab notebook, `DESIGN.md` and a model card.
- Bilingual documentation: Spanish and British English (README, docs, notebook, GitHub templates). The report (`report`) produces `RESULTS.md` and `RESULTS.en.md` with figures in each language and updates both READMEs.
- `tests/test_docs.py`: checks that the Spanish and English versions have the same structure, that relative links exist and that the notebook is identical in both languages.

### Fixed
- The model precision (`float16` by default, suitable for a T4) is resolved in a single place and **every**
  phase uses it (previously, error analysis and inference loaded bfloat16 by default).
- `prompt_validation` scored the F1 of the OK class (`scoring="f1"` uses class 1); it now scores the **defect** class.
  It is worth running it again to confirm the chosen prompt.
- Numeric identifiers and hashes (`0001`, `0000000000000000`) were read as integers by pandas and broke the
  mappings and `verify_splits`; they are now always read as text.
- transformers 5.x warning about `gradient_checkpointing_enable` (`activation_checkpointing_enable` is used if it exists).
- `image_id` collisions between class folders are now rejected during the audit.

### Changed
- Prompts and labels centralised in `prompts.py` (texts unchanged, pinned by a test).
- `prompt_validation` moves from `data/` to `evaluation/` (it is evaluation, not data preparation).
