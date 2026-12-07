"""
Fase 7 - Reentrenamiento final + evaluacion sobre el test (UNA sola vez).

Toma los mejores hiperparametros de la Fase 6, reentrena un unico
modelo sobre todo el pool trainval (con una pequena porcion nueva
reservada solo para el trigger de early-stopping de esta tanda final,
DISTINTA de los folds de la Fase 6), y evalua ese modelo, una sola
vez, contra el test apartado desde la Fase 2.

Salvaguarda deliberada, no solo documentada sino aplicada en codigo:
si reports/final_test_evaluation.json ya existe, el script se niega a
sobreescribirlo salvo --force explicito. Evaluar contra el test mas
de una vez para "ver si mejora si cambio algo" invalida su funcion
como estimador no sesgado.

Verificado por ejecucion (sin GPU, con el backbone diminuto ya validado
en las Fases 4-6; ver tests/test_search_and_evaluation.py):
  1. El split final train/val (group-aware, estratificado) no filtra
     grupos entre las dos partes.
  2. compute_full_metrics(), comprobado contra una matriz de confusion
     calculada a mano, da precision/recall/F1/accuracy correctos.
  3. El pipeline completo (cargar mejores params -> split final ->
     entrenar -> evaluar UNA vez sobre test -> guardar informe) corre
     de principio a fin.
  4. La salvaguarda anti-doble-evaluacion: la primera ejecucion crea
     el informe; una segunda ejecucion sin --force lanza RuntimeError
     y NO sobreescribe nada; con --force si sobreescribe.
  5. Se evalua el MEJOR checkpoint guardado en disco, no el modelo que
     quedo en memoria tras el ultimo epoch (prueba con un checkpoint
     "amanado" a proposito).

NO verificado (requiere GPU + Qwen3-VL real): el entrenamiento y la
inferencia reales sobre imagenes de tejidos.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

from textile_defect.config import get_config, get_path
from textile_defect.prompts import POSITIVE_CLASS
from textile_defect.utils import free_memory


def final_report_path() -> Path:
    return get_path("reports_dir") / "final_test_evaluation.json"


def build_final_train_val_split(trainval_records: list[dict], val_fraction: float | None = None,
                                 seed: int | None = None) -> tuple[list[dict], list[dict]]:
    """Split nuevo, no reutiliza los folds de la Fase 6. Mismo criterio
    group-aware que en la Fase 2, para no reintroducir fuga aqui."""
    cfg = get_config()
    val_fraction = cfg["final"]["val_fraction"] if val_fraction is None else val_fraction
    seed = cfg["seed"] if seed is None else seed
    df = pd.DataFrame(trainval_records)
    n_splits = max(2, round(1 / val_fraction))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(sgkf.split(df, df["label"], groups=df["group_id"]))
    return df.iloc[train_idx].to_dict("records"), df.iloc[val_idx].to_dict("records")


def load_best_params(path: Path | None = None) -> dict:
    path = path or (get_path("reports_dir") / "optuna_best_params.json")
    if not path.exists():
        raise FileNotFoundError(f"No se encuentra {path}. Ejecuta primero la Fase 6.")
    return json.loads(path.read_text())["best_params"]


def compute_full_metrics(y_true: list[int], y_pred: list[int], positive_label: int = POSITIVE_CLASS) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label=positive_label, average="binary", zero_division=0,
    )
    accuracy = float(np.mean(np.array(y_true) == np.array(y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {
        "accuracy": accuracy,
        "f1_defect_class": float(f1),
        "precision_defect_class": float(precision),
        "recall_defect_class": float(recall),
        "confusion_matrix": {
            "orden_filas_y_columnas": ["NO_OK(0)", "OK(1)"],
            "nota": "filas = etiqueta real, columnas = prediccion. "
                    "matrix[0][1] = defectos reales marcados como OK (el error caro).",
            "matrix": cm,
        },
        "n_samples": len(y_true),
    }


def run_final_phase(trainval_records, test_records, processor, model_factory, bare_model_factory,
                    train_one_fold_fn, evaluate_fn, dataset_cls, collate_fn_builder, load_checkpoint_fn,
                    device, force: bool = False, max_epochs: int | None = None,
                    patience: int | None = None, report_path: Path | None = None,
                    checkpoint_dir: Path | None = None, best_params_path: Path | None = None) -> dict:
    fcfg = get_config()["final"]
    max_epochs = fcfg["max_epochs"] if max_epochs is None else max_epochs
    patience = fcfg["patience"] if patience is None else patience
    report_path = report_path or final_report_path()
    checkpoint_dir = checkpoint_dir or get_path("final_checkpoint")

    if report_path.exists() and not force:
        raise RuntimeError(
            f"{report_path} ya existe. El test se evalua UNA sola vez por diseno. "
            "Si de verdad hay que repetirlo (p.ej. tras corregir un bug real, no para "
            "'probar a ver si mejora'), pasa force=True y documenta el motivo."
        )

    best_params = load_best_params(best_params_path)
    final_train, final_val = build_final_train_val_split(trainval_records)
    print(f"Entrenamiento final: {len(final_train)} train / {len(final_val)} val "
          f"(reservado solo para early-stopping de esta tanda)")

    model = model_factory(lora_r=best_params["lora_r"], lora_alpha=best_params["lora_r"] * 2,
                          use_dora=best_params.get("use_dora", False))
    result = train_one_fold_fn(
        model, final_train, final_val, processor,
        checkpoint_dir=checkpoint_dir, device=device,
        lr_lora=best_params["lr_lora"], lr_head=best_params["lr_head"],
        max_epochs=max_epochs, patience=patience,
    )
    print(f"Entrenamiento final completado. F1 en el val de early-stopping (ULTIMO epoch "
          f"entrenado): {result['history'][-1]['val_f1']:.4f}")
    print(f"Mejor F1 durante el entrenamiento (el que se guardo en disco): {result['best_val_f1']:.4f}")

    # CRITICO: 'model' en memoria refleja el ULTIMO epoch entrenado, que
    # puede ser peor que el mejor por el propio funcionamiento del
    # early-stopping (para 'patience' epochs despues de la mejora). Se
    # descarta y se reconstruye un modelo fresco a partir del MEJOR
    # checkpoint guardado en disco antes de tocar el test.
    del model
    free_memory()
    model = bare_model_factory()
    model = load_checkpoint_fn(model, checkpoint_dir, device)
    print(f"Modelo recargado desde el MEJOR checkpoint en {checkpoint_dir} para la evaluacion.")

    print(f"\nEvaluando UNA VEZ sobre el test ({len(test_records)} imagenes)...")
    from torch.utils.data import DataLoader

    test_loader = DataLoader(
        dataset_cls(test_records), batch_size=fcfg["test_batch_size"], shuffle=False,
        collate_fn=collate_fn_builder(processor),
    )
    _, preds, labels = evaluate_fn(model, test_loader, device)
    metrics = compute_full_metrics(labels, preds)

    report = {
        "best_params_used": best_params,
        "final_train_size": len(final_train),
        "final_early_stop_val_size": len(final_val),
        "early_stop_val_f1": result["best_val_f1"],
        "test_metrics": metrics,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nInforme final (UNICO) guardado en {report_path}")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fase 7: reentrenamiento final + evaluacion unica en test")
    parser.add_argument("--force", action="store_true",
                        help="Sobreescribe una evaluacion de test previa. Usar con mucho cuidado.")
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoProcessor

    from textile_defect.models.classifier import MODEL_ID, TextileDefectClassifier, build_lora_config
    from textile_defect.training.train_fold import (
        TextileDataset,
        build_collate_fn,
        evaluate,
        load_checkpoint,
        train_one_fold,
    )

    records = json.loads(get_path("dataset_json").read_text())
    trainval_records = [r for r in records if r["split"] == "trainval"]
    test_records = [r for r in records if r["split"] == "test"]

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # La precision sale de la configuracion (float16 de serie) tanto en
    # model_factory como en bare_model_factory: IMPORTANTE que sea la misma, o
    # el adaptador entrenado en float16 se cargaria sobre un backbone en otra
    # precision. Al resolverse en TextileDefectClassifier, no puede divergir.
    def model_factory(lora_r, lora_alpha, use_dora=False):
        lora_cfg = build_lora_config(r=lora_r, alpha=lora_alpha, use_dora=use_dora)
        return TextileDefectClassifier(model_id=MODEL_ID, lora_config=lora_cfg)

    def bare_model_factory():
        # SIN lora_config: el backbone debe quedar sin envolver para que
        # load_checkpoint pueda aplicarle PeftModel.from_pretrained encima.
        return TextileDefectClassifier(model_id=MODEL_ID, lora_config=None)

    run_final_phase(trainval_records, test_records, processor, model_factory, bare_model_factory,
                    train_one_fold, evaluate, TextileDataset, build_collate_fn, load_checkpoint,
                    device, force=args.force)


if __name__ == "__main__":
    main()
