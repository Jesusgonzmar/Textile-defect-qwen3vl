"""Prompts fijados, configuracion, utilidades y coherencia general del repositorio."""
import ast
import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from textile_defect import config as config_module
from textile_defect import prompts, utils

ROOT = Path(__file__).resolve().parents[1]


def test_prompt_strings_are_pinned():
    """Los prompts definen el experimento: cambiarlos invalida los checkpoints ya entrenados."""
    assert prompts.DESCRIPTIVE_QUESTION == (
        "Analiza la textura de este tejido industrial. ¿Se observa algun defecto de "
        "fabricacion, como hilos sueltos, manchas, roturas, agujeros o irregularidades del tejido?"
    )
    assert prompts.DEFAULT_PROMPT == prompts.DESCRIPTIVE_QUESTION == prompts.PROMPT_B
    assert set(prompts.PROMPT_CANDIDATES) == {"A_minimo", "B_descriptivo", "C_con_rol"}
    assert prompts.PROMPT_CANDIDATES["A_minimo"]["user"] == "¿Este tejido tiene algun defecto?"
    assert prompts.PROMPT_CANDIDATES["C_con_rol"]["system"] == prompts.SYSTEM_PROMPT
    assert prompts.EXPLANATION_PROMPT_TEMPLATE.startswith("Un sistema de inspeccion de calidad")
    assert prompts.VERDICT_DESCRIPTION == {"OK": "sin defectos visibles", "NO_OK": "con un defecto de fabricacion"}


def test_train_fold_still_exposes_prompt_b():
    from textile_defect.training import train_fold

    assert train_fold.PROMPT_B == prompts.DEFAULT_PROMPT


def test_labels_are_consistent():
    assert prompts.LABEL_NAMES == {0: "NO_OK", 1: "OK"}
    assert prompts.LABEL2ID == {"NO_OK": 0, "OK": 1}
    assert all(prompts.LABEL2ID[v] == k for k, v in prompts.LABEL_NAMES.items())
    assert prompts.POSITIVE_CLASS == 0  # el defecto es la clase importante


def test_build_messages_structure():
    msgs = prompts.build_messages("IMG", "hola")
    assert [m["role"] for m in msgs] == ["user"]
    assert msgs[0]["content"][0] == {"type": "image", "image": "IMG"}
    assert msgs[0]["content"][1] == {"type": "text", "text": "hola"}
    with_system = prompts.build_messages("IMG", "hola", system_text="rol")
    assert [m["role"] for m in with_system] == ["system", "user"]


def test_yaml_matches_builtin_defaults():
    """configs/default.yaml y los defaults de config.py no pueden divergir en silencio."""
    path = ROOT / "configs" / "default.yaml"
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == config_module.DEFAULTS


def test_dtype_default_is_float16():
    assert config_module.DEFAULTS["model"]["dtype"] == "float16"


def test_env_override_merges_with_defaults(cfg_env):
    assert str(config_module.get_path("reports_dir")).endswith("reports")
    assert config_module.get_config()["seed"] == 42  # las claves no tocadas conservan su default
    assert config_module.get_config()["model"]["dtype"] == "float16"


def test_missing_config_raises(monkeypatch):
    monkeypatch.setenv("TEXTILE_DEFECT_CONFIG", "/nonexistent.yaml")
    config_module._load.cache_clear()
    with pytest.raises(FileNotFoundError):
        config_module.get_config()
    config_module._load.cache_clear()


def test_defaults_are_not_mutated_by_loading(cfg_env):
    config_module.get_config()["seed"] = 999  # el cache es compartido: se restaura al limpiar
    config_module._load.cache_clear()
    assert config_module.DEFAULTS["seed"] == 42


def test_set_seed_is_reproducible():
    import torch

    utils.set_seed(123)
    a = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    utils.set_seed(123)
    b = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert a == b


def test_free_memory_runs_without_gpu():
    utils.free_memory()  # no debe fallar en CPU


def test_all_modules_parse_and_have_docstrings():
    for p in (ROOT / "src").rglob("*.py"):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        if p.name != "__init__.py":
            assert ast.get_docstring(tree), f"{p.relative_to(ROOT)} sin docstring de modulo"


def test_no_hardcoded_bfloat16_default_left_in_the_package():
    """Regresion: el default de precision debe salir de la configuracion (float16 en T4),
    no de un torch.bfloat16 escrito a mano en el codigo."""
    for p in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "bfloat16" and p.name != "classifier.py":
                pytest.fail(f"torch.bfloat16 escrito a mano en {p.relative_to(ROOT)}:{node.lineno}")
