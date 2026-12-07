"""Fuente unica de verdad de todos los prompts que el proyecto envia al modelo.

Los prompts estan en espanol y se dejan deliberadamente intactos: los
checkpoints entrenados lo fueron con este texto exacto (``DEFAULT_PROMPT``), asi
que reescribirlo cambiaria en silencio lo que recibe el cabezal de
clasificacion. ``tests/test_prompts_config.py`` fija el texto exacto como test
de regresion.

Antes, cada fase (``prompt_validation.py``, ``train_fold.py``,
``error_analysis.py``, ``predict.py``) definia su propia copia casi identica de
``build_messages`` / el prompt. Centralizarlo aqui elimina ese riesgo de
divergencia silenciosa.
"""
from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = (
    "Eres un sistema de inspeccion de calidad en una fabrica textil, "
    "experto en detectar defectos de fabricacion."
)

DESCRIPTIVE_QUESTION = (
    "Analiza la textura de este tejido industrial. ¿Se observa algun "
    "defecto de fabricacion, como hilos sueltos, manchas, roturas, "
    "agujeros o irregularidades del tejido?"
)

# Candidatos comparados en la validacion de prompt (backbone congelado, probe lineal).
PROMPT_CANDIDATES: dict[str, dict[str, str | None]] = {
    "A_minimo": {"system": None, "user": "¿Este tejido tiene algun defecto?"},
    "B_descriptivo": {"system": None, "user": DESCRIPTIVE_QUESTION},
    "C_con_rol": {"system": SYSTEM_PROMPT, "user": DESCRIPTIVE_QUESTION},
}

# El prompt ganador de la validacion (ver reports/prompt_validation.json),
# usado en fine-tuning, evaluacion e inferencia.
DEFAULT_PROMPT = DESCRIPTIVE_QUESTION
PROMPT_B = DEFAULT_PROMPT  # alias retrocompatible con el nombre usado en Fase 4-5

# Usado solo por la explicacion en lenguaje natural, opcional y desacoplada.
EXPLANATION_PROMPT_TEMPLATE = (
    "Un sistema de inspeccion de calidad ha analizado este tejido y lo ha "
    "clasificado como {descripcion}. En una o dos frases, describe que "
    "caracteristicas visuales de la imagen son consistentes con esa "
    "clasificacion."
)
VERDICT_DESCRIPTION = {
    "OK": "sin defectos visibles",
    "NO_OK": "con un defecto de fabricacion",
}

# Convencion de etiquetas compartida por todos los modulos: defecto = 0 es la
# clase "positiva" porque no detectar un defecto es el error caro.
LABEL_NAMES = {0: "NO_OK", 1: "OK"}
LABEL2ID = {"NO_OK": 0, "OK": 1}
POSITIVE_CLASS = 0


def build_messages(image: Any, user_text: str, system_text: str | None = None) -> list[dict]:
    """``messages`` del chat template para una imagen: turno de sistema
    opcional + turno de usuario con imagen y texto."""
    messages: list[dict] = []
    if system_text:
        messages.append({"role": "system", "content": [{"type": "text", "text": system_text}]})
    messages.append({
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": user_text},
        ],
    })
    return messages
