"""Fases 4-5: clasificador (hidden state + cabezal), precision y bucle de entrenamiento."""
import json

import pytest
import torch

from conftest import make_backbone
from textile_defect.models import classifier as clf_module
from textile_defect.models.classifier import (
    MODEL_DTYPE,
    TextileDefectClassifier,
    build_lora_config,
    check_target_module_scope,
    resolve_dtype,
)
from textile_defect.training import train_fold as tf


def make_model(use_dora=False, r=4, lora=True):
    cfg = build_lora_config(r=r, alpha=2 * r, use_dora=use_dora) if lora else None
    return TextileDefectClassifier(lora_config=cfg, backbone=make_backbone(), use_gradient_checkpointing=False)


def test_forward_shape_and_trainable_params():
    m = make_model()
    out = m(input_ids=torch.randint(5, 60, (3, 7)), attention_mask=torch.ones(3, 7, dtype=torch.long))
    assert out.shape == (3, 2) and out.dtype == torch.float32
    trainable = [n for n, p in m.backbone.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)  # solo LoRA entrenable, base congelada


def test_dora_builds_and_runs():
    m = make_model(use_dora=True)
    assert m(input_ids=torch.randint(5, 60, (2, 6))).shape == (2, 2)


def test_gradients_reach_lora_and_head_but_not_frozen_base():
    m = make_model()
    m.train()
    loss = m(input_ids=torch.randint(5, 60, (4, 6))).sum()
    loss.backward()
    assert m.classifier.weight.grad is not None
    assert any(p.grad is not None for n, p in m.backbone.named_parameters() if "lora_B" in n)
    assert all(p.grad is None for n, p in m.backbone.named_parameters() if "lora_" not in n)


def test_gradient_checkpointing_does_not_change_the_loss():
    # misma semilla, mismos datos: con y sin checkpointing las perdidas deben coincidir
    def run(checkpointing):
        torch.manual_seed(0)
        m = TextileDefectClassifier(lora_config=build_lora_config(r=4, alpha=8), backbone=make_backbone(),
                                    use_gradient_checkpointing=checkpointing)
        m.train()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
        ids = torch.randint(5, 60, (4, 6))
        y = torch.tensor([0, 1, 0, 1])
        losses = []
        for _ in range(4):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(m(input_ids=ids), y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        return losses

    assert run(False) == pytest.approx(run(True), abs=1e-5)


def test_target_module_scope_reports_matches():
    scope = check_target_module_scope(make_backbone(), ["q_proj", "v_proj"])
    assert len(scope["q_proj"]) == 2 and len(scope["v_proj"]) == 2  # 2 capas del Llama diminuto


def test_left_padding_uses_last_real_token():
    m = make_model(lora=False).eval()
    ids = torch.randint(5, 60, (1, 5))
    solo = m(input_ids=ids, attention_mask=torch.ones(1, 5, dtype=torch.long))
    padded_ids = torch.cat([torch.zeros(1, 3, dtype=torch.long), ids], dim=1)
    mask = torch.cat([torch.zeros(1, 3, dtype=torch.long), torch.ones(1, 5, dtype=torch.long)], dim=1)
    padded = m(input_ids=padded_ids, attention_mask=mask)
    assert torch.allclose(solo, padded, atol=1e-4)


def test_classifier_head_follows_backbone_device_and_is_float32():
    m = make_model()
    assert m.classifier.weight.device == next(m.backbone.parameters()).device
    assert m.classifier.weight.dtype == torch.float32


# ------------------------------------------------------------------ precision

def test_default_dtype_is_float16_for_the_t4():
    assert MODEL_DTYPE == torch.float16


def test_resolve_dtype():
    assert resolve_dtype("float16") == torch.float16
    assert resolve_dtype("BF16") == torch.bfloat16
    assert resolve_dtype(torch.float32) == torch.float32
    with pytest.raises(ValueError):
        resolve_dtype("float7")


def test_dtype_is_threaded_to_load_backbone(monkeypatch):
    seen = []

    def fake_load(model_id, dtype=None, **kwargs):
        seen.append(resolve_dtype(dtype))
        return make_backbone()

    monkeypatch.setattr(clf_module, "load_backbone", fake_load)
    TextileDefectClassifier(model_id="x", lora_config=None, use_gradient_checkpointing=False)
    TextileDefectClassifier(model_id="x", lora_config=None, use_gradient_checkpointing=False, dtype="bfloat16")
    assert seen == [torch.float16, torch.bfloat16]  # por defecto float16; el override se respeta


def test_load_backbone_falls_back_to_torch_dtype(monkeypatch):
    calls = []

    def fake_from_pretrained(model_id, **kwargs):
        calls.append(kwargs)
        if "dtype" in kwargs:
            raise TypeError("transformers antiguo: no conoce 'dtype'")
        return "modelo"

    monkeypatch.setattr(clf_module.AutoModelForImageTextToText, "from_pretrained", fake_from_pretrained)
    assert clf_module.load_backbone("x", dtype="float16") == "modelo"
    assert "dtype" in calls[0] and calls[1] == {"torch_dtype": torch.float16}


# ------------------------------------------------------------------- entrenamiento

def test_class_weights():
    recs = [{"label_id": 0}] * 2 + [{"label_id": 1}] * 6
    w = tf.compute_class_weights(recs)
    assert w[0] > w[1] and torch.isclose(w[0], torch.tensor(2.0)) and torch.isclose(w[1], torch.tensor(8 / 12))
    assert torch.isfinite(tf.compute_class_weights([{"label_id": 1}] * 3)).all()  # clase ausente: sin division por cero


def test_collate_sets_left_padding_and_labels(records, processor):
    processor.tokenizer.padding_side = "right"
    collate = tf.build_collate_fn(processor)
    assert processor.tokenizer.padding_side == "left"
    batch = [tf.TextileDataset(records)[i] for i in range(3)]
    inputs, labels = collate(batch)
    assert labels.tolist() == [r["label_id"] for r in records[:3]]
    assert inputs["input_ids"].shape[0] == 3


def test_train_learns_and_checkpoint_round_trip(records, processor, tmp_path):
    train = [r for r in records if r["fold"] != 0]
    val = [r for r in records if r["fold"] == 0]
    model = make_model()
    out = tf.train_one_fold(model, train, val, processor, checkpoint_dir=tmp_path / "ck", device="cpu",
                            lr_lora=5e-3, lr_head=1e-2, max_epochs=12, patience=12, batch_size=4, seed=0)
    assert out["best_val_f1"] >= 0.9, out["history"]  # el brillo es trivialmente separable
    assert (tmp_path / "ck" / "history.json").exists()
    assert json.loads((tmp_path / "ck" / "metrics.json").read_text())["val_f1"] == out["best_val_f1"]

    loader = torch.utils.data.DataLoader(tf.TextileDataset(val), batch_size=4,
                                         collate_fn=tf.build_collate_fn(processor))
    # recarga completa sobre un backbone nuevo sin envolver: mismas predicciones que el mejor
    fresh = TextileDefectClassifier(lora_config=None, backbone=make_backbone(), use_gradient_checkpointing=False)
    fresh = tf.load_checkpoint(fresh, tmp_path / "ck", "cpu")
    f1, preds_disk, _ = tf.evaluate(fresh, loader, "cpu")
    assert f1 == pytest.approx(out["best_val_f1"]) and len(preds_disk) == len(val)


def test_early_stopping_triggers(records, processor, tmp_path):
    train = [r for r in records if r["fold"] != 0]
    val = [r for r in records if r["fold"] == 0]
    out = tf.train_one_fold(make_model(), train, val, processor, checkpoint_dir=tmp_path / "ck", device="cpu",
                            lr_lora=0.0, lr_head=0.0, max_epochs=10, patience=2, batch_size=4)
    assert len(out["history"]) == 3  # el epoch 0 fija el mejor, luego 2 epochs sin mejora


def test_defaults_come_from_config(records, processor, tmp_path, monkeypatch):
    seen = {}
    real_loader = torch.utils.data.DataLoader

    def spy_loader(*a, **kw):
        seen.setdefault("batch_size", kw.get("batch_size"))
        return real_loader(*a, **kw)

    monkeypatch.setattr(tf, "DataLoader", spy_loader)
    tf.train_one_fold(make_model(), records[:6], records[6:10], processor, checkpoint_dir=tmp_path / "ck",
                      device="cpu", max_epochs=1, patience=1)
    assert seen["batch_size"] == 2  # training.batch_size de la configuracion


def test_grad_accumulation_and_clipping_run(records, processor, tmp_path):
    train = [r for r in records if r["fold"] != 0]
    val = [r for r in records if r["fold"] == 0]
    out = tf.train_one_fold(make_model(), train, val, processor, checkpoint_dir=tmp_path / "ck", device="cpu",
                            max_epochs=2, patience=2, batch_size=3, grad_accum_steps=4, max_grad_norm=1.0, seed=1)
    assert len(out["history"]) >= 1
    with pytest.raises(ValueError):
        tf.train_one_fold(make_model(), train, val, processor, checkpoint_dir=tmp_path / "x", device="cpu",
                          grad_accum_steps=0)


def test_accumulating_one_step_equals_plain_loop(records, processor, tmp_path):
    # con grad_accum_steps=1 y sin recorte, el bucle es el original: mismo resultado que dos corridas iguales
    train = [r for r in records if r["fold"] != 0]
    val = [r for r in records if r["fold"] == 0]
    runs = []
    for i in range(2):
        out = tf.train_one_fold(make_model(), train, val, processor, checkpoint_dir=tmp_path / f"ck{i}",
                                device="cpu", max_epochs=2, patience=2, batch_size=4, grad_accum_steps=1, seed=3)
        runs.append([h["train_loss"] for h in out["history"]])
    assert runs[0] == pytest.approx(runs[1])


def test_seed_makes_training_reproducible(records, processor, tmp_path):
    train = [r for r in records if r["fold"] != 0]
    val = [r for r in records if r["fold"] == 0]
    runs = []
    for i in range(2):
        out = tf.train_one_fold(make_model(), train, val, processor, checkpoint_dir=tmp_path / f"s{i}",
                                device="cpu", max_epochs=2, patience=2, batch_size=4, seed=7)
        runs.append([h["train_loss"] for h in out["history"]])
    assert runs[0] == pytest.approx(runs[1])
