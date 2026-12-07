"""
Fase 1 - Auditoria del dataset.

Recorre data/raw/{ok,no_ok}, valida que cada imagen se pueda abrir,
calcula metadatos (resolucion, tamano) y un hash perceptual (phash)
para detectar posibles duplicados o casi-duplicados ANTES de generar
el JSON final o hacer cualquier split.

Salida:
  - data/processed/manifest.csv
  - data/processed/near_duplicate_clusters.json
  - resumen impreso por pantalla

Limitacion conocida (y por eso existe data/verify_splits.py): el
agrupamiento de find_near_duplicates() es "voraz" desde un ancla y NO es
transitivo - si A~B y B~C pero A no es cercana a C, C puede quedar fuera
del grupo de A. verify_splits.py audita despues el split final contra el
cierre transitivo completo, para que esa limitacion no se convierta en
fuga de datos sin que nadie se entere.
"""
import json
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image
from tqdm import tqdm

from textile_defect.config import get_config, get_path


def scan_images(raw_dir: Path | None = None) -> pd.DataFrame:
    cfg = get_config()["audit"]
    raw_dir = raw_dir or get_path("raw_dir")
    valid_ext = {e.lower() for e in cfg["valid_extensions"]}

    records = []
    for folder, label in cfg["class_folders"].items():
        folder_path = raw_dir / folder
        if not folder_path.exists():
            raise FileNotFoundError(f"No existe {folder_path}; revisa paths.raw_dir / audit.class_folders")

        for img_path in tqdm(sorted(folder_path.glob("*")), desc=folder):
            if img_path.suffix.lower() not in valid_ext:
                continue
            try:
                with Image.open(img_path) as img:
                    img.verify()  # detecta archivos corruptos/truncados
                with Image.open(img_path) as img:
                    img = img.convert("RGB")
                    width, height = img.size
                    phash = str(imagehash.phash(img))
            except Exception as e:
                print(f"[CORRUPTO - excluido] {img_path}: {e}")
                continue

            records.append({
                "image_id": img_path.stem,
                "path": str(img_path),
                "label": label,
                "width": width,
                "height": height,
                "file_size_kb": round(img_path.stat().st_size / 1024, 1),
                "phash": phash,
            })

    if not records:
        raise RuntimeError("No se ha leido ninguna imagen valida. Revisa las rutas.")
    df = pd.DataFrame(records)
    assert_unique_image_ids(df)
    return df


def assert_unique_image_ids(df: pd.DataFrame) -> None:
    """image_id es el nombre de archivo sin extension. Si dos carpetas
    (ok/ y no_ok/) contienen archivos con el mismo nombre, image_id
    colisionaria: se pisarian entre si en data/processed/images/ y en
    cualquier mapeo por image_id (p.ej. los group_id). Mejor fallar
    aqui, de forma clara, que corromper el dataset en silencio."""
    dupes = df["image_id"][df["image_id"].duplicated()].unique().tolist()
    if dupes:
        raise ValueError(
            f"image_id duplicados ({len(dupes)}), p.ej. {dupes[:5]}. Renombra los archivos "
            "para que cada nombre (sin extension) sea unico en todo el dataset."
        )


def find_near_duplicates(df: pd.DataFrame, max_distance: int | None = None) -> dict:
    """Agrupamiento simple por distancia de Hamming entre phashes.
    No es un clustering exhaustivo ni transitivo (ver la nota del
    modulo), pero es suficiente para una primera pasada; verify_splits.py
    comprueba el resultado final."""
    if max_distance is None:
        max_distance = get_config()["audit"]["duplicate_hash_distance"]
    hashes = [imagehash.hex_to_hash(h) for h in df["phash"]]
    clusters = {}
    visited = set()
    for i in range(len(hashes)):
        if i in visited:
            continue
        cluster = [i]
        for j in range(i + 1, len(hashes)):
            if j in visited:
                continue
            if hashes[i] - hashes[j] <= max_distance:
                cluster.append(j)
                visited.add(j)
        if len(cluster) > 1:
            clusters[df.iloc[i]["image_id"]] = df.iloc[cluster]["image_id"].tolist()
            visited.add(i)
    return clusters


def summarize(df: pd.DataFrame, dup_clusters: dict) -> None:
    print("\n=== RESUMEN DE LA AUDITORIA ===")
    print(df["label"].value_counts())
    print(f"\nResolucion - ancho: min={df.width.min()} max={df.width.max()} media={df.width.mean():.0f}")
    print(f"Resolucion - alto : min={df.height.min()} max={df.height.max()} media={df.height.mean():.0f}")
    print(f"\nPosibles grupos de casi-duplicados: {len(dup_clusters)}")
    total_affected = sum(len(v) for v in dup_clusters.values())
    print(f"Imagenes implicadas: {total_affected} / {len(df)}")
    if dup_clusters:
        print("\nEjemplos (hasta 5 grupos):")
        for k, v in list(dup_clusters.items())[:5]:
            print(f"  {k} ~ {v}")


def main() -> None:
    manifest_path = get_path("manifest")
    duplicates_path = get_path("duplicate_clusters")

    df = scan_images()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest_path, index=False)

    dup_clusters = find_near_duplicates(df)
    duplicates_path.write_text(json.dumps(dup_clusters, indent=2, ensure_ascii=False))

    summarize(df, dup_clusters)
    print(f"\nManifest guardado en: {manifest_path}")
    print(f"Duplicados guardados en: {duplicates_path}")


if __name__ == "__main__":
    main()
