"""Configuracion central: un unico sitio para rutas, semilla e hiperparametros.

Los valores de abajo son los defaults (reflejados tambien en
``configs/default.yaml``). El YAML es opcional: si no existe (por ejemplo en
los tests) se usan los defaults incorporados aqui, y las claves ausentes de un
YAML propio caen tambien en ellos.

Para usar otra configuracion, exporta la variable de entorno
``TEXTILE_DEFECT_CONFIG`` apuntando a tu propio YAML. Las rutas relativas se
resuelven contra el directorio de trabajo actual: ejecuta los scripts desde la
raiz del repositorio (o desde tu copia en Drive, en Colab).
"""
from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "model": {
        "id": "Qwen/Qwen3-VL-2B-Instruct",
        # "float16", NO "bfloat16": una T4 gratuita de Colab (arquitectura
        # Turing) no tiene aceleracion por Tensor Core para bfloat16 - solo
        # Ampere+ la tiene (confirmado contra la ficha tecnica oficial de
        # NVIDIA). No es un detalle teorico: en ejecucion real sobre T4,
        # bfloat16 fue ~10-20x mas lento (un trial que parecia "colgado" tras
        # 1.5h, resuelto en ~40 min reales tras cambiar a float16), sin NaN en
        # ninguna perdida. Cambia esto a "bfloat16" solo en una GPU Ampere+
        # (A100, L4, RTX 30/40, H100).
        "dtype": "float16",
    },
    "paths": {
        "raw_dir": "data/raw",
        "manifest": "data/processed/manifest.csv",
        "duplicate_clusters": "data/processed/near_duplicate_clusters.json",
        "processed_images": "data/processed/images",
        "splits_dir": "data/splits",
        "dataset_json": "data/final/dataset.json",
        "optuna_db": "models/optuna_study.db",
        "optuna_trials": "models/optuna_trials",
        "final_checkpoint": "models/final_model",
        "reports_dir": "reports",
    },
    "audit": {
        "class_folders": {"ok": "OK", "no_ok": "NO_OK"},
        "duplicate_hash_distance": 5,  # distancia de Hamming phash <= 5 => probable casi-duplicado
        "valid_extensions": [".jpg", ".jpeg", ".png", ".bmp"],
    },
    "splits": {"n_test_splits": 5, "n_cv_folds": 5},
    "preprocess": {"max_long_side": 1280, "jpeg_quality": 90},
    "prompt_validation": {"n_sample_per_class": 60, "n_cv_folds": 5},
    "training": {
        "lr_lora": 2.0e-4,
        "lr_head": 5.0e-4,
        "max_epochs": 10,
        "patience": 3,
        "batch_size": 2,          # 4 se quedo sin memoria en una T4 de 16GB (ejecucion real)
        "grad_accum_steps": 1,     # >1 para simular un batch mayor sin mas VRAM (opt-in)
        "max_grad_norm": None,     # null = sin recorte de gradiente (comportamiento original)
    },
    "optuna": {
        "n_trials": 8,
        "max_epochs": 8,
        "patience": 2,
        "study_name": "textile_defect_qwen3vl",
    },
    "final": {
        "val_fraction": 0.12,
        "max_epochs": 15,
        "patience": 3,
        "test_batch_size": 4,
    },
}

DEFAULT_CONFIG_FILE = Path("configs/default.yaml")


def _deep_update(base: dict, new: dict) -> dict:
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


@lru_cache(maxsize=None)
def _load(path_str: str | None) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    path = Path(path_str) if path_str else DEFAULT_CONFIG_FILE
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        _deep_update(cfg, loaded)
    elif path_str:
        raise FileNotFoundError(f"No se encuentra el archivo de configuracion: {path}")
    return cfg


def get_config() -> dict[str, Any]:
    """Devuelve la configuracion activa (cacheada; no mutar el resultado)."""
    return _load(os.environ.get("TEXTILE_DEFECT_CONFIG"))


def get_path(name: str) -> Path:
    """Devuelve ``paths.<name>`` de la configuracion, como ``Path``."""
    return Path(get_config()["paths"][name])
