"""Fixtures compartidas: un backbone diminuto en CPU y un processor falso.

El Qwen3-VL-2B real necesita GPU y una descarga de varios GB, asi que los tests
ejercitan la logica propia del repositorio (splits, bucles, checkpoints,
salvaguardas, metricas) con un modelo diminuto de arquitectura Llama que soporta
``.generate()`` y ``peft`` igual que el real (RMSNorm, SwiGLU, GQA, mismos
nombres de modulo). Lo que NO se puede probar aqui esta documentado en el README.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from transformers import LlamaConfig, LlamaForCausalLM

from textile_defect import config as config_module

VOCAB = 64


def make_backbone(seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    return LlamaForCausalLM(cfg).eval()


class FakeBatch(dict):
    def to(self, device):
        return FakeBatch({k: v.to(device) for k, v in self.items()})


class FakeTokenizer:
    padding_side = "left"

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"t{int(i)}" for i in ids)


class FakeProcessor:
    """Convierte 'messages' en ids de tokens. El brillo de la imagen (4
    cuadrantes) se codifica en los ultimos tokens, de modo que un modelo puede
    aprender la etiqueta a partir de los pixeles."""

    def __init__(self):
        self.tokenizer = FakeTokenizer()

    @staticmethod
    def _encode(messages):
        content = messages[-1]["content"]
        image = next(c["image"] for c in content if c["type"] == "image")
        text = next(c["text"] for c in content if c["type"] == "text")
        arr = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        h, w = arr.shape
        quads = [arr[:h // 2, :w // 2], arr[:h // 2, w // 2:], arr[h // 2:, :w // 2], arr[h // 2:, w // 2:]]
        img_ids = [5 + int(q.mean() * (VOCAB - 10)) for q in quads]
        text_ids = [1] + [10 + (sum(map(ord, text)) + i) % 20 for i in range(3 + len(text) % 3)]
        return text_ids + img_ids

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True,
                            return_dict=True, return_tensors="pt", padding=False):
        batched = isinstance(messages[0], list)
        seqs = [self._encode(m) for m in (messages if batched else [messages])]
        max_len = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), max_len, dtype=torch.long)
        mask = torch.zeros(len(seqs), max_len, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, max_len - len(s):] = torch.tensor(s)  # padding a la IZQUIERDA
            mask[i, max_len - len(s):] = 1
        return FakeBatch({"input_ids": ids, "attention_mask": mask})


@pytest.fixture
def backbone_factory():
    return make_backbone


@pytest.fixture
def processor():
    return FakeProcessor()


def make_image(path, label_id: int, rng: np.random.Generator, size=(48, 40)):
    """NO_OK (0) -> imagen oscura, OK (1) -> imagen clara, mas ruido."""
    base = 70 if label_id == 0 else 190
    arr = np.clip(rng.normal(base, 15, (size[1], size[0], 3)), 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path, quality=95)


@pytest.fixture
def records(tmp_path):
    """24 registros sinteticos estilo dataset.json: 12 por clase, 3 folds, sin fugas."""
    rng = np.random.default_rng(0)
    out = []
    for i in range(24):
        label_id = i % 2
        p = tmp_path / f"img_{i:03d}.jpg"
        make_image(p, label_id, rng)
        out.append({
            "image_id": f"img_{i:03d}", "path": str(p),
            "label": "NO_OK" if label_id == 0 else "OK", "label_id": label_id,
            "group_id": f"img_{i:03d}", "split": "trainval", "fold": (i // 2) % 3,
            "width": 48, "height": 40,
        })
    return out


@pytest.fixture
def cfg_env(tmp_path, monkeypatch):
    """Apunta todo el paquete a un espacio de trabajo temporal via la configuracion."""
    cfg = {"paths": {
        "raw_dir": str(tmp_path / "data/raw"),
        "manifest": str(tmp_path / "data/processed/manifest.csv"),
        "duplicate_clusters": str(tmp_path / "data/processed/duplicate_clusters.json"),
        "processed_images": str(tmp_path / "data/final/images"),
        "splits_dir": str(tmp_path / "data/splits"),
        "dataset_json": str(tmp_path / "data/final/dataset.json"),
        "optuna_db": str(tmp_path / "models/optuna.db"),
        "optuna_trials": str(tmp_path / "models/trials"),
        "final_checkpoint": str(tmp_path / "models/final"),
        "reports_dir": str(tmp_path / "reports"),
    }}
    f = tmp_path / "cfg.yaml"
    f.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("TEXTILE_DEFECT_CONFIG", str(f))
    config_module._load.cache_clear()
    yield cfg
    config_module._load.cache_clear()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
