"""Fases 1-3 y la verificacion independiente de los splits."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from textile_defect.data import audit_dataset, build_final_dataset, splits, verify_splits


def _make_raw(root, n=12, dup=True):
    rng = np.random.default_rng(1)
    for cls in ("ok", "no_ok"):
        (root / cls).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            # texturas distintas para que el phash difiera entre imagenes
            arr = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(root / cls / f"{cls}_{i}.png")
    if dup:  # copia exacta -> pareja de casi-duplicados
        Image.open(root / "ok" / "ok_0.png").save(root / "ok" / "ok_copy.png")


def test_scan_and_duplicates(tmp_path):
    raw = tmp_path / "raw"
    _make_raw(raw)
    (raw / "ok" / "broken.jpg").write_bytes(b"esto no es una imagen")
    df = audit_dataset.scan_images(raw)
    assert len(df) == 25 and "broken" not in set(df.image_id)
    clusters = audit_dataset.find_near_duplicates(df, max_distance=2)
    members = {m for v in clusters.values() for m in v}
    assert {"ok_0", "ok_copy"} <= members


def test_scan_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        audit_dataset.scan_images(tmp_path / "no_existe")


def test_duplicate_stems_rejected(tmp_path):
    raw = tmp_path / "raw"
    _make_raw(raw, n=2, dup=False)
    Image.new("RGB", (32, 32), "red").save(raw / "no_ok" / "ok_0.png")  # mismo nombre que ok/ok_0
    with pytest.raises(ValueError):
        audit_dataset.scan_images(raw)


def test_splits_have_no_group_leakage(tmp_path):
    raw = tmp_path / "raw"
    _make_raw(raw, n=30)
    df = audit_dataset.scan_images(raw)
    clusters = audit_dataset.find_near_duplicates(df, max_distance=2)
    df = splits.assign_group_ids(df, clusters)
    trainval, test = splits.carve_out_test(df, n_splits=5, seed=0)
    splits.assert_no_group_leakage(test, trainval)
    trainval = splits.assign_cv_folds(trainval, n_folds=4, seed=0)
    splits.assert_folds_group_disjoint(trainval)
    assert set(trainval.fold) == {0, 1, 2, 3}
    for f in range(4):
        v = trainval[trainval.fold == f]
        t = trainval[trainval.fold != f]
        assert not set(v.group_id) & set(t.group_id)
    # la pareja duplicada siempre va junta
    g = df.set_index("image_id").group_id
    assert g["ok_0"] == g["ok_copy"]


def test_leakage_guards_raise():
    a = pd.DataFrame({"group_id": ["x", "y"]})
    b = pd.DataFrame({"group_id": ["y", "z"]})
    with pytest.raises(AssertionError):
        splits.assert_no_group_leakage(a, b)
    with pytest.raises(AssertionError):  # un mismo grupo en dos folds distintos
        splits.assert_folds_group_disjoint(pd.DataFrame({"group_id": ["g", "g"], "fold": [0, 1]}))


def test_build_final_dataset_resizes_and_never_upscales(cfg_env, tmp_path):
    big, small = tmp_path / "big.jpg", tmp_path / "small.jpg"
    Image.new("RGB", (3000, 1500), "blue").save(big)
    Image.new("RGB", (300, 200), "red").save(small)
    df = pd.DataFrame([
        {"image_id": "big", "path": str(big), "label": "OK", "group_id": "big", "split": "test", "fold": -1},
        {"image_id": "small", "path": str(small), "label": "NO_OK", "group_id": "small", "split": "trainval", "fold": 0},
    ])
    recs = {r["image_id"]: r for r in build_final_dataset.build_final_dataset(df)}
    assert (recs["big"]["width"], recs["big"]["height"]) == (1280, 640)  # mantiene la proporcion
    assert (recs["small"]["width"], recs["small"]["height"]) == (300, 200)  # nunca se agranda
    assert recs["big"]["label_id"] == 1 and recs["small"]["label_id"] == 0
    build_final_dataset.validate(list(recs.values()), df)


def test_build_final_dataset_skips_missing_files(cfg_env, tmp_path, capsys):
    df = pd.DataFrame([{"image_id": "x", "path": str(tmp_path / "nope.jpg"), "label": "OK",
                        "group_id": "x", "split": "test", "fold": -1}])
    assert build_final_dataset.build_final_dataset(df) == []
    assert "FALTA" in capsys.readouterr().out


# ---------------------------------------------------------------- verify_splits

def _bits(n_bits: int, start: int = 0) -> str:
    """phash de 64 bits (hex) con n_bits bits a 1 a partir del bit 'start'."""
    value = sum(1 << (start + i) for i in range(n_bits))
    return f"{value:016x}"


def test_verify_splits_detects_cross_partition_pair():
    df = pd.DataFrame({
        "image_id": ["a", "b", "c"],
        "phash": [_bits(0), _bits(1), "ffffffff00000000"],
        "partition": ["fold0", "test", "test"],
    })
    leaks = verify_splits.find_cross_partition_leaks(df, max_distance=2)
    assert len(leaks) == 1
    assert set(leaks[0]["image_ids"]) == {"a", "b"} and leaks[0]["involves_test"]


def test_verify_splits_catches_what_greedy_clustering_misses():
    # A~B (5 bits) y B~C (5 bits), pero A y C distan 10: el agrupamiento voraz de
    # la auditoria deja fuera a C del grupo de A; verify_splits debe verlo igualmente.
    a, b, c = _bits(0), _bits(5), _bits(10)
    df = pd.DataFrame({"image_id": ["A", "B", "C"], "phash": [a, b, c],
                       "partition": ["fold0", "fold0", "fold1"]})
    assert audit_dataset.find_near_duplicates(
        df.assign(label="OK"), max_distance=5) == {"A": ["A", "B"]}  # C queda fuera
    leaks = verify_splits.find_cross_partition_leaks(df, max_distance=5)
    assert len(leaks) == 1 and set(leaks[0]["image_ids"]) == {"A", "B", "C"}
    assert not leaks[0]["involves_test"]


def test_verify_splits_clean_when_duplicates_stay_together():
    df = pd.DataFrame({"image_id": ["a", "b", "c"], "phash": [_bits(0), _bits(1), "ffffffff00000000"],
                       "partition": ["fold0", "fold0", "test"]})
    assert verify_splits.find_cross_partition_leaks(df, max_distance=2) == []


def test_verify_splits_main_exit_codes(cfg_env, tmp_path):
    from conftest import write_json

    base = {"label": "OK", "group_id": "g", "fold": 0}
    clean_test = [{**base, "image_id": "t", "phash": "ffffffff00000000", "fold": -1}]
    trainval = [{**base, "image_id": "v", "phash": _bits(0)}]
    write_json(tmp_path / "data/splits/test.json", clean_test)
    write_json(tmp_path / "data/splits/trainval_folds.json", trainval)
    assert verify_splits.main() == 0

    leaky_test = [{**base, "image_id": "t", "phash": _bits(1), "fold": -1}]  # casi-duplicado de 'v'
    write_json(tmp_path / "data/splits/test.json", leaky_test)
    assert verify_splits.main() == 1


def test_numeric_looking_ids_and_hashes_survive_csv_and_json_round_trips(cfg_env, tmp_path):
    """Regresion: pandas convierte en numero las columnas que lo parecen. Un archivo '0001.jpg'
    (image_id '0001') o un phash '0000000000000000' no deben perder ceros ni dejar de ser texto,
    o se rompen el mapeo de duplicados a group_id y la lectura de hashes."""
    from conftest import write_json

    df = pd.DataFrame({"image_id": ["0001", "0002", "0003"], "path": ["a", "b", "c"], "label": ["OK", "OK", "NO_OK"],
                       "phash": ["0000000000000000", "0000000000000001", "ffffffffffffffff"],
                       "width": 1, "height": 1, "file_size_kb": 1.0})
    csv = tmp_path / "manifest.csv"
    df.to_csv(csv, index=False)
    back = splits.read_manifest(csv)
    assert back["image_id"].tolist() == ["0001", "0002", "0003"]
    assert back["phash"].tolist() == df["phash"].tolist()

    grouped = splits.assign_group_ids(back, {"0001": ["0001", "0002"]})
    assert grouped["group_id"].tolist() == ["0001", "0001", "0003"]  # el duplicado "0002" cae en el grupo "0001"

    write_json(tmp_path / "data/splits/test.json", grouped.iloc[[2]].assign(fold=-1).to_dict("records"))
    write_json(tmp_path / "data/splits/trainval_folds.json", grouped.iloc[[0, 1]].assign(fold=0).to_dict("records"))
    assert verify_splits.main() == 0  # los hashes '000...' se leen como texto, no como el entero 0
    final = build_final_dataset.load_splits()
    assert set(final["image_id"]) == {"0001", "0002", "0003"}
