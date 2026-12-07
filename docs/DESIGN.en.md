# Design decisions

**Idiomas / Languages:** [Español](DESIGN.md) · English (UK) (this file)

This document explains **why** the pipeline is the way it is. Every point answers a
specific mistake that was found (sometimes in a real Colab run) or a risk that was
avoided in advance.

## 1. The verdict comes from a head, never from generated text
`TextileDefectClassifier` takes the last layer's hidden state at the last position of the
sequence and applies an `nn.Linear(hidden_size, 2)` layer to it. It does not use the
vocabulary logits (a projection onto ~150k tokens designed to predict words) and it does not
parse generated text: the output is deterministic, has probabilities and can be calibrated.

## 2. `padding_side="left"`
With right-hand padding, `[:, -1, :]` would be a padding token for the shorter samples in the
batch. With left-hand padding, the last position is always the last real token. This is checked in
`tests/test_model_and_training.py` (the same sequence alone and padded => the same logits).

## 3. Splits free of data leakage
- The audit computes a perceptual hash (phash) for each image and groups near-duplicates.
- `StratifiedGroupKFold` distributes **groups**, not images, between test, train and the folds.
- That grouping is greedy (from an anchor image) and **not transitive**; that is why `verify_splits.py`
  recomputes every pairwise distance and fails (exit 1) if any close pair lands in different
  partitions. It is tested with an A~B, B~C, A≁C case that the greedy grouping lets through.
- The `image_id` / `phash` columns are always read as text: pandas turns `0001` or a hash such as
  `0000000000000000` into a number, which used to break the mappings (there is a regression test).

## 4. The test set is touched once, and on the best model
- `final_evaluation` refuses to overwrite `reports/final_test_evaluation.json` unless `--force` is given,
  and it checks this **before** spending GPU time on training.
- After training, it discards the in-memory model (which reflects the **last** epoch, worse than the
  best one picked by early stopping itself) and **reloads the best checkpoint from disk**. A test with a
  deliberately doctored checkpoint demonstrates this.

## 5. Metric: F1 of the defect class
Letting a defect through is the costly mistake, so the "positive" class is NO_OK (id 0) throughout the
project (`prompts.POSITIVE_CLASS`). In addition, `CrossEntropyLoss` uses per-fold class weights
(with no division by zero if a fold lacks a class). No data is discarded to "balance" the classes: the
weights already compensate.
Note: scikit-learn's `scoring="f1"` scores class **1** (OK); `prompt_validation` uses an explicit scorer
with `pos_label=0` to stay consistent with the rest of the project.

## 6. LoRA / DoRA and the Optuna search
- Only the text decoder is adapted (`q,k,v,o,gate,up,down_proj`); `check_target_module_scope`
  checks against the real model that no `target_module` matches by suffix inside the vision tower.
- The rank (8-64), DoRA on/off and the two learning rates are left to Optuna: it is not assumed that the
  published improvement of DoRA carries over to this dataset.
- `HyperbandPruner` with `max_resource = n_folds`: `trial.report` is called **once per fold**
  (`step=fold_idx`), so the resource is the number of folds, not epochs. A pruner configured with
  any other `max_resource` would prune at a granularity that does not exist.
- The study lives in SQLite: if Colab disconnects, launching it again carries on where it left off.
- VRAM is released in a `finally` block, including when training raises an exception.

## 7. `float16`, not `bfloat16`, on a free T4
`model.dtype` is `float16` by default. The T4 (Turing architecture) has no Tensor Core acceleration
for bfloat16 (Ampere and later only; NVIDIA's official datasheet). This is not theoretical: a trial in
bfloat16 looked frozen after 1.5 h, while the same one in float16 finished in ~40 min, with no NaN in the loss.
The precision is resolved in **one single place** (`classifier.MODEL_DTYPE`), so training,
evaluation, error analysis and inference always use the same one and an adapter trained in float16 is never
loaded onto a backbone in another precision. Trade-off: float16 has a smaller range than bfloat16;
watch that `train_loss` is not NaN. On an Ampere+ GPU, simply set `model.dtype: bfloat16`.

## 8. Memory
Qwen3-VL uses dynamic resolution: each image produces a different number of visual tokens, which
fragments PyTorch's allocator. Mitigations: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
`batch_size=2` (4 caused a real `OutOfMemoryError` on a 16 GB T4), gradient checkpointing and optional
gradient accumulation (`training.grad_accum_steps`) to simulate a larger batch.

## 9. The explanation is an interface layer, not a source of truth
`predict.classify_image()` decides. `generate_explanation()` receives the **already decided** verdict as a
parameter, uses `disable_adapter()` (the LoRA adapter was only trained to classify) and its prompt
is anchored to the verdict. A test checks that the verdict is computed first and that `classify_image`
never calls `generate`.

## 10. One place for prompts and configuration
`prompts.py` and `config.py` remove the near-identical copies of each prompt/constant that used to
live in every phase. A test pins the exact text of the prompts (changing it invalidates the checkpoints)
and another checks that `configs/default.yaml` matches the defaults in the code.

## Not verified (requires a GPU and the real model)
- Loading the real `Qwen3-VL-2B-Instruct` and the multimodal forward pass with real dynamic-resolution
  images (check the first batch with `build_collate_fn(processor, debug=True)`).
- The real time per fold/trial: `optuna.n_trials` and `max_epochs` are a conservative starting point,
  not a measured figure.
- The quality of the explanation text.
- Any performance result: the pipeline is tested, but the model has not yet been evaluated on the test set.
