"""
Verificacion independiente de los splits: ¿hay casi-duplicados repartidos
entre particiones distintas?

audit_dataset.find_near_duplicates() agrupa de forma voraz desde un ancla y
no es transitiva (si A~B y B~C pero A no es cercana a C, C puede quedar fuera
del grupo de A). Este script NO reutiliza ese agrupamiento: recalcula TODAS
las distancias phash por parejas (sin anclas), construye las componentes
conexas completas con union-find, y comprueba que cada componente cae en una
unica particion (test, o un unico fold de validacion cruzada). Hay fuga si y
solo si existe alguna pareja cercana repartida entre particiones; las
componentes sirven para informar de TODAS las imagenes implicadas, no solo
de la pareja.

Salida: codigo de retorno 0 si todo esta limpio, 1 si hay fuga. Pensado para
ejecutarse tras la Fase 2 (y en CI sobre datos sinteticos).

    python -m textile_defect.data.verify_splits
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from textile_defect.config import get_config, get_path
from textile_defect.data.splits import TEXT_COLUMNS

_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _hex_to_uint64(hashes: list[str]) -> np.ndarray:
    return np.array([int(h, 16) for h in hashes], dtype=np.uint64)


def _hamming_row(hashes: np.ndarray, i: int) -> np.ndarray:
    """Distancia de Hamming entre hashes[i] y hashes[i+1:], vectorizada."""
    xor = np.bitwise_xor(hashes[i + 1:], hashes[i])
    as_bytes = xor.view(np.uint8).reshape(-1, 8)
    return _POPCOUNT8[as_bytes].sum(axis=1)


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def partition_labels(test_df: pd.DataFrame, trainval_df: pd.DataFrame) -> pd.DataFrame:
    """Une test y trainval en un solo DataFrame con una columna 'partition'
    ('test' o 'fold<k>')."""
    test = test_df.copy()
    test["partition"] = "test"
    trainval = trainval_df.copy()
    trainval["partition"] = "fold" + trainval["fold"].astype(int).astype(str)
    return pd.concat([test, trainval], ignore_index=True)


def find_cross_partition_leaks(df: pd.DataFrame, max_distance: int | None = None) -> list[dict]:
    """Devuelve una lista de fugas: cada una es una componente conexa de
    casi-duplicados (cierre transitivo completo) cuyas imagenes viven en mas de
    una particion. Lista vacia = splits limpios.

    df necesita las columnas: image_id, phash, partition."""
    if max_distance is None:
        max_distance = get_config()["audit"]["duplicate_hash_distance"]

    n = len(df)
    hashes = _hex_to_uint64(df["phash"].tolist())
    uf = _UnionFind(n)
    for i in range(n - 1):
        distances = _hamming_row(hashes, i)
        for offset in np.nonzero(distances <= max_distance)[0]:
            uf.union(i, i + 1 + int(offset))

    components: dict[int, list[int]] = {}
    for i in range(n):
        components.setdefault(uf.find(i), []).append(i)

    leaks = []
    for members in components.values():
        if len(members) < 2:
            continue
        partitions = sorted({df.iloc[m]["partition"] for m in members})
        if len(partitions) > 1:
            leaks.append({
                "image_ids": [df.iloc[m]["image_id"] for m in members],
                "partitions": partitions,
                "involves_test": "test" in partitions,
            })
    return leaks


def main() -> int:
    splits_dir = get_path("splits_dir")
    test_df = pd.read_json(splits_dir / "test.json", dtype=TEXT_COLUMNS)
    trainval_df = pd.read_json(splits_dir / "trainval_folds.json", dtype=TEXT_COLUMNS)
    df = partition_labels(test_df, trainval_df)

    print(f"Verificando {len(df)} imagenes (distancia phash <= "
          f"{get_config()['audit']['duplicate_hash_distance']}, cierre transitivo completo)...")
    leaks = find_cross_partition_leaks(df)

    if not leaks:
        print("OK: ningun grupo de casi-duplicados cruza particiones.")
        return 0

    n_test = sum(1 for leak in leaks if leak["involves_test"])
    print(f"FUGA: {len(leaks)} grupo(s) de casi-duplicados cruzan particiones "
          f"({n_test} de ellos afectan al TEST).")
    for leak in leaks[:10]:
        print(f"  {leak['image_ids']} -> {leak['partitions']}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
