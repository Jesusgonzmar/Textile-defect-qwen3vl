"""
Fase 2 - Division del dataset en TEST (apartado, fijo desde el
principio) y TRAIN+VAL POOL con K folds estratificados y conscientes
de grupos (para que copias/casi-duplicados nunca queden repartidos
entre train y test, ni entre train y validacion de un fold).

Requiere haber ejecutado antes audit_dataset.py.

Salida:
  - data/splits/test.json          (NO se vuelve a tocar hasta evaluar)
  - data/splits/trainval_folds.json (cada fila lleva su numero de fold)
"""
import json

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from textile_defect.config import get_config, get_path

# Columnas que SON texto aunque parezcan numeros (p.ej. un archivo "0001.jpg" tiene
# image_id "0001", y un phash como "0000000000000000" no es el entero 0): pandas las
# convertiria a numero al leer y romperia los mapeos por id y los hashes.
TEXT_COLUMNS = {"image_id": str, "group_id": str, "phash": str, "path": str, "label": str}


def read_manifest(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=TEXT_COLUMNS)


def assign_group_ids(df: pd.DataFrame, dup_clusters: dict) -> pd.DataFrame:
    """Por defecto cada imagen es su propio grupo. Las imagenes que
    la auditoria detecto como casi-duplicadas comparten group_id para
    que nunca se separen entre splits."""
    group_id = {img_id: img_id for img_id in df["image_id"]}
    for representative, members in dup_clusters.items():
        for m in members:
            group_id[m] = representative
    df = df.copy()
    df["group_id"] = df["image_id"].map(group_id)
    return df


def carve_out_test(df: pd.DataFrame, n_splits: int | None = None, seed: int | None = None):
    cfg = get_config()
    n_splits = n_splits or cfg["splits"]["n_test_splits"]
    seed = cfg["seed"] if seed is None else seed
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(sgkf.split(df, df["label"], groups=df["group_id"]))
    return df.iloc[trainval_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def assign_cv_folds(trainval_df: pd.DataFrame, n_folds: int | None = None, seed: int | None = None) -> pd.DataFrame:
    cfg = get_config()
    n_folds = n_folds or cfg["splits"]["n_cv_folds"]
    seed = cfg["seed"] if seed is None else seed
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    trainval_df = trainval_df.copy()
    trainval_df["fold"] = -1
    splits = sgkf.split(trainval_df, trainval_df["label"], groups=trainval_df["group_id"])
    for fold, (_, val_idx) in enumerate(splits):
        trainval_df.loc[trainval_df.index[val_idx], "fold"] = fold
    return trainval_df


def assert_no_group_leakage(test_df: pd.DataFrame, trainval_df: pd.DataFrame) -> None:
    overlap = set(test_df["group_id"]) & set(trainval_df["group_id"])
    assert not overlap, f"FUGA DE DATOS: grupos compartidos entre test y trainval: {overlap}"
    print("Comprobacion de fuga de datos (test vs trainval): OK, sin solapamiento")


def assert_folds_group_disjoint(trainval_df: pd.DataFrame) -> None:
    """Un mismo grupo no puede aparecer en dos folds distintos: si no,
    la validacion de un fold compartiria casi-duplicados con el train
    de otro."""
    folds_per_group = trainval_df.groupby("group_id")["fold"].nunique()
    bad = folds_per_group[folds_per_group > 1]
    assert bad.empty, f"FUGA DE DATOS: grupos repartidos en varios folds: {bad.index.tolist()[:5]}"
    print("Comprobacion de fuga de datos (entre folds): OK")


def report(name: str, df: pd.DataFrame) -> None:
    print(f"\n{name}: {len(df)} imagenes, {df['group_id'].nunique()} grupos")
    print(df["label"].value_counts(normalize=True).round(3))


def main() -> None:
    n_cv_folds = get_config()["splits"]["n_cv_folds"]
    out_dir = get_path("splits_dir")

    df = read_manifest(get_path("manifest"))
    dup_clusters = json.loads(get_path("duplicate_clusters").read_text())
    df = assign_group_ids(df, dup_clusters)

    trainval_df, test_df = carve_out_test(df)
    trainval_df = assign_cv_folds(trainval_df)
    assert_no_group_leakage(test_df, trainval_df)
    assert_folds_group_disjoint(trainval_df)

    report("TEST (apartado)", test_df)
    report("TRAIN+VAL POOL", trainval_df)
    for f in range(n_cv_folds):
        report(f"  fold {f} (validacion)", trainval_df[trainval_df.fold == f])

    out_dir.mkdir(parents=True, exist_ok=True)
    test_df.to_json(out_dir / "test.json", orient="records", indent=2, force_ascii=False)
    trainval_df.to_json(out_dir / "trainval_folds.json", orient="records", indent=2, force_ascii=False)
    print(f"\nGuardado en {out_dir}/test.json y {out_dir}/trainval_folds.json")


if __name__ == "__main__":
    main()
