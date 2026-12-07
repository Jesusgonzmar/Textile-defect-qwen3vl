"""Fase 9: el veredicto sale SIEMPRE del cabezal; la explicacion es opcional y desacoplada."""
import pytest
import torch
from PIL import Image

from conftest import make_backbone
from textile_defect.inference import predict
from textile_defect.models.classifier import TextileDefectClassifier, build_lora_config
from textile_defect.prompts import EXPLANATION_PROMPT_TEMPLATE, VERDICT_DESCRIPTION, build_messages
from textile_defect.training import train_fold as tf


@pytest.fixture
def trained(records, processor, tmp_path):
    m = TextileDefectClassifier(lora_config=build_lora_config(r=4, alpha=8), backbone=make_backbone(),
                                use_gradient_checkpointing=False)
    tf.train_one_fold(m, [r for r in records if r["fold"] != 0], [r for r in records if r["fold"] == 0], processor,
                      checkpoint_dir=tmp_path / "ck", device="cpu", lr_lora=5e-3, lr_head=1e-2,
                      max_epochs=10, patience=10, batch_size=4, seed=0)
    return m


def test_classify_matches_manual_softmax(records, processor, trained):
    path = records[0]["path"]
    r = predict.classify_image(trained, path, processor, "p", "cpu")
    inputs = processor.apply_chat_template(build_messages(Image.open(path).convert("RGB"), "p"))
    with torch.no_grad():
        probs = torch.softmax(trained(**inputs), dim=-1).squeeze(0)
    assert r["pred_id"] == int(probs.argmax())
    assert r["pred_label"] in {"OK", "NO_OK"}
    assert r["probabilities"]["NO_OK"] == pytest.approx(float(probs[0]), abs=1e-6)
    assert sum(r["probabilities"].values()) == pytest.approx(1.0)
    assert r["confidence"] == pytest.approx(max(r["probabilities"].values()))


def test_classify_never_generates_text(records, processor, trained, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("classify_image NO debe generar texto")

    monkeypatch.setattr(trained.backbone, "generate", boom)
    predict.classify_image(trained, records[0]["path"], processor, "p", "cpu")  # no lanza


def test_generate_explanation_decodes_only_new_tokens(records, processor, trained):
    text = predict.generate_explanation(trained, records[0]["path"], processor, "NO_OK", "cpu", max_new_tokens=5)
    assert isinstance(text, str) and text.startswith("t") and len(text.split()) <= 5


def test_explanation_prompt_carries_the_decided_verdict(records, processor, trained, monkeypatch):
    seen = []
    real = processor.apply_chat_template

    def spy(messages, *a, **k):
        seen.append(messages[-1]["content"][1]["text"])
        return real(messages, *a, **k)

    monkeypatch.setattr(processor, "apply_chat_template", spy)
    predict.generate_explanation(trained, records[0]["path"], processor, "OK", "cpu", max_new_tokens=2)
    assert seen == [EXPLANATION_PROMPT_TEMPLATE.format(descripcion=VERDICT_DESCRIPTION["OK"])]
    assert "defecto?" not in seen[0]  # anclado al veredicto: no vuelve a preguntar si hay defecto


def test_disable_adapter_changes_output(records, processor, trained):
    ids = processor.apply_chat_template(build_messages(Image.open(records[0]["path"]), "x"))
    with torch.no_grad():
        with_adapter = trained.backbone(**ids).logits
        with trained.backbone.disable_adapter():
            without = trained.backbone(**ids).logits
    assert not torch.allclose(with_adapter, without)  # el interruptor no es un no-op


def test_explanation_disables_adapter_by_default_and_not_when_asked(records, processor, trained, monkeypatch):
    states = []
    real_generate = trained.backbone.generate
    lora_layers = [m for m in trained.backbone.modules() if hasattr(m, "disable_adapters")]
    assert lora_layers

    def spy_generate(**kw):
        states.append(all(m.disable_adapters for m in lora_layers))
        return real_generate(**kw)

    monkeypatch.setattr(trained.backbone, "generate", spy_generate)
    path = records[0]["path"]
    predict.generate_explanation(trained, path, processor, "OK", "cpu", max_new_tokens=2)
    predict.generate_explanation(trained, path, processor, "OK", "cpu", use_adapter=True, max_new_tokens=2)
    assert states == [True, False]  # por defecto con el adaptador desactivado; con use_adapter=True, activo


def test_predict_verdict_before_explanation(monkeypatch, records, processor, trained):
    order = []
    monkeypatch.setattr(predict, "classify_image", lambda *a, **k: order.append("classify") or {"pred_label": "OK"})
    monkeypatch.setattr(predict, "generate_explanation", lambda *a, **k: order.append("explain") or "texto")
    out = predict.predict_with_explanation(trained, records[0]["path"], processor, "p", "cpu", explain=True)
    assert order == ["classify", "explain"] and out["explanation"] == "texto"
    order.clear()
    out = predict.predict_with_explanation(trained, records[0]["path"], processor, "p", "cpu", explain=False)
    assert order == ["classify"] and "explanation" not in out


def test_iter_image_paths(tmp_path):
    for name in ("a.jpg", "b.png", "c.txt"):
        (tmp_path / name).write_bytes(b"x")
    found = [p.name for p in predict._iter_image_paths(tmp_path)]
    assert sorted(found) == ["a.jpg", "b.png"]
    assert [p.name for p in predict._iter_image_paths(tmp_path / "a.jpg")] == ["a.jpg"]
