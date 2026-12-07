"""
Validacion de prompt (paso previo a la Fase 4).

Compara varios prompts candidatos usando Qwen3-VL-2B-Instruct SIN
fine-tuning: extrae el hidden state de la ultima capa / ultimo token
para una muestra estratificada del dataset, y mide la separabilidad
de las dos clases con un clasificador lineal simple sobre esas
representaciones congeladas. El prompt con mejor F1 aqui es, con alta
probabilidad, el que mejor va a fine-tunear despues.

La metrica principal es el F1 de la clase DEFECTO (NO_OK, etiqueta 0),
coherente con el resto del pipeline (train_fold.py, final_evaluation.py).
Ojo: scoring="f1" a secas en scikit-learn puntua la clase 1 (OK), que
aqui es la clase NO importante; por eso se usa un scorer explicito con
pos_label=POSITIVE_CLASS. El F1 de la clase OK se guarda tambien como
dato complementario.

No se entrena ni se toca ningun peso del modelo. Coste: minutos, no
dias. Requiere GPU (T4 gratuito de Colab es suficiente) y una version
reciente de transformers:
    pip install -U "transformers>=4.57" accelerate
    # si Qwen3VLForConditionalGeneration no se encuentra:
    pip install git+https://github.com/huggingface/transformers
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from tqdm import tqdm

from textile_defect.config import get_config, get_path
from textile_defect.prompts import POSITIVE_CLASS, PROMPT_CANDIDATES, build_messages


def load_stratified_sample(dataset_json: Path | None = None, n_per_class: int | None = None) -> pd.DataFrame:
    cfg = get_config()
    dataset_json = dataset_json or get_path("dataset_json")
    n_sample = n_per_class or cfg["prompt_validation"]["n_sample_per_class"]
    records = json.loads(dataset_json.read_text())
    df = pd.DataFrame(records)
    df = df[df["split"] == "trainval"]  # el test jamas se toca para esto tampoco

    min_class_count = df["label"].value_counts().min()
    n_per_class = min(n_sample, min_class_count)
    if n_per_class < n_sample:
        print(f"Aviso: la clase minoritaria solo tiene {min_class_count} imagenes en "
              f"trainval; se reduce la muestra a {n_per_class} por clase.")

    return (
        df.groupby("label", group_keys=False)
        .sample(n=n_per_class, random_state=cfg["seed"])
        .reset_index(drop=True)
    )


def extract_hidden_state(model, processor, messages: list[dict]) -> np.ndarray:
    """Un solo forward pass (sin generar texto), guardando el hidden state
    de la ultima capa en la ultima posicion de la secuencia. Se procesa
    una imagen a la vez (batch=1) para que el indice 'ultima posicion'
    sea siempre correcto sin tener que lidiar con padding."""
    import torch

    with torch.no_grad():
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(model.device)

        outputs = model(**inputs, output_hidden_states=True)
        last_hidden = outputs.hidden_states[-1][:, -1, :]
        return last_hidden.float().cpu().numpy().squeeze(0)


def score_features(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int, max_folds: int) -> dict:
    """Probe lineal + validacion cruzada group-aware sobre rasgos ya extraidos.
    Separado de evaluate_prompt para poder probarlo sin ningun modelo."""
    n_splits = min(max_folds, pd.Series(groups).nunique(), int(np.bincount(y).min()))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scoring = {
        "f1_defect": make_scorer(f1_score, pos_label=POSITIVE_CLASS, zero_division=0),
        "f1_ok": make_scorer(f1_score, pos_label=1 - POSITIVE_CLASS, zero_division=0),
    }
    res = cross_validate(LogisticRegression(max_iter=2000), X, y, groups=groups, cv=cv, scoring=scoring)
    return {
        "n_cv_folds_used": n_splits,
        "f1_mean": float(res["test_f1_defect"].mean()),
        "f1_std": float(res["test_f1_defect"].std()),
        "f1_per_fold": res["test_f1_defect"].tolist(),
        "f1_ok_mean": float(res["test_f1_ok"].mean()),
    }


def evaluate_prompt(model, processor, prompt_name: str, prompt_cfg: dict, sample_df: pd.DataFrame) -> dict:
    features, labels, groups = [], [], []
    for row in tqdm(sample_df.itertuples(), total=len(sample_df), desc=prompt_name):
        image = Image.open(row.path).convert("RGB")
        messages = build_messages(image, prompt_cfg["user"], prompt_cfg["system"])
        features.append(extract_hidden_state(model, processor, messages))
        labels.append(row.label_id)
        groups.append(row.group_id)

    cfg = get_config()
    scores = score_features(np.stack(features), np.array(labels), np.array(groups),
                            seed=cfg["seed"], max_folds=cfg["prompt_validation"]["n_cv_folds"])
    return {
        "prompt_name": prompt_name,
        "prompt_text": prompt_cfg["user"],
        "system_prompt": prompt_cfg["system"],
        "n_samples": len(sample_df),
        "metric": "f1 de la clase defecto (NO_OK), probe lineal con validacion cruzada group-aware",
        **scores,
    }


def main() -> None:
    from transformers import AutoProcessor

    from textile_defect.models.classifier import MODEL_DTYPE, MODEL_ID, load_backbone

    print(f"Cargando {MODEL_ID} (congelado, sin fine-tuning, dtype={MODEL_DTYPE})...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = load_backbone(MODEL_ID, device_map="auto")
    model.eval()

    sample_df = load_stratified_sample()
    print(f"Muestra: {len(sample_df)} imagenes ({sample_df['label'].value_counts().to_dict()})")

    results = []
    for name, cfg in PROMPT_CANDIDATES.items():
        result = evaluate_prompt(model, processor, name, cfg, sample_df)
        results.append(result)
        print(f"{name}: F1(defecto) = {result['f1_mean']:.3f} +/- {result['f1_std']:.3f} "
              f"({result['n_cv_folds_used']} folds)")

    results.sort(key=lambda r: r["f1_mean"], reverse=True)
    print(f"\nMejor prompt: {results[0]['prompt_name']} (F1={results[0]['f1_mean']:.3f})")
    print("Usa ese texto de prompt, con su chat template correspondiente, en la Fase 4.")

    output_report = get_path("reports_dir") / "prompt_validation.json"
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Informe guardado en {output_report}")


if __name__ == "__main__":
    main()
