"""Generador de informe y validacion de prompt (metrica de la clase defecto)."""
import numpy as np

from conftest import write_json
from textile_defect.evaluation import prompt_validation, report


def _fake_artifacts(tmp_path):
    rd = tmp_path / "reports"
    write_json(rd / "final_test_evaluation.json", {"test_metrics": {
        "accuracy": 0.9, "f1_defect_class": 0.88, "precision_defect_class": 0.9, "recall_defect_class": 0.86,
        "confusion_matrix": {"matrix": [[6, 1], [1, 8]]}, "n_samples": 16}})
    rng = np.random.default_rng(0)
    per = [{"true_id": i % 2, "prob_no_ok": float(np.clip(0.7 - 0.4 * (i % 2) + rng.normal(0, .15), 0, 1))}
           for i in range(40)]
    write_json(rd / "error_analysis.json", {"summary": {"error_rate": .1, "false_negative_rate_among_defects": .14,
                                                         "false_positive_rate_among_ok": .1}, "per_image": per})
    write_json(rd / "prompt_validation.json", [{"prompt_name": "B", "f1_mean": .8, "f1_std": .05}])
    write_json(rd / "optuna_best_params.json", {"best_value": .8, "best_params": {"lora_r": 8, "lr_lora": 1e-4},
                                                "n_trials_completed": 2, "n_trials_pruned": 1,
                                                "trials": [{"number": 0, "state": "COMPLETE", "value": .7, "params": {}},
                                                           {"number": 1, "state": "PRUNED", "value": None, "params": {}},
                                                           {"number": 2, "state": "COMPLETE", "value": .8, "params": {}}]})
    write_json(tmp_path / "models/final/history.json", [{"epoch": 0, "train_loss": .7, "val_f1": .5},
                                                         {"epoch": 1, "train_loss": .4, "val_f1": .8}])
    write_json(tmp_path / "data/final/dataset.json", [
        {"group_id": "a", "split": "test", "label_id": 0}, {"group_id": "b", "split": "trainval", "label_id": 1}])
    return rd


def test_report_generates_everything(cfg_env, tmp_path):
    rd = _fake_artifacts(tmp_path)
    md = report.generate()
    assert "90.0%" in md and "ROC AUC" in md and "Defectos no detectados: **1**" in md
    for f in ("confusion_matrix", "roc", "pr", "probability_histogram", "training_curves",
              "prompt_comparison", "optuna"):
        assert (rd / "figures" / f"{f}.png").stat().st_size > 1000
    assert (rd / "RESULTS.md").read_text(encoding="utf-8") == md


def test_report_with_nothing_does_not_crash(cfg_env):
    assert "Todavia no hay archivos de resultados" in report.generate()


def test_report_single_class_test_skips_roc(cfg_env, tmp_path):
    rd = tmp_path / "reports"
    write_json(rd / "error_analysis.json", {"summary": {"error_rate": 0, "false_negative_rate_among_defects": None,
                                                         "false_positive_rate_among_ok": 0},
                                            "per_image": [{"true_id": 1, "prob_no_ok": 0.1}] * 5})
    assert "n/d" in report.generate()  # sin defectos en test: tasa no definida, no se inventa


def test_readme_injection(tmp_path):
    r = tmp_path / "README.md"
    r.write_text(f"top\n{report.START}\nold\n{report.END}\nbottom\n")
    assert report.inject_readme(r, "NEW")
    assert r.read_text() == f"top\n{report.START}\nNEW\n{report.END}\nbottom\n"
    r.write_text("sin marcas")
    assert not report.inject_readme(r, "x")


def test_prompt_probe_separates_signal():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 30)
    X = rng.normal(size=(60, 8)) + y[:, None] * 3
    out = prompt_validation.score_features(X, y, np.arange(60), seed=5, max_folds=5)
    assert out["f1_mean"] > 0.9 and out["n_cv_folds_used"] == 5
    Xn = rng.normal(size=(60, 8))
    assert prompt_validation.score_features(Xn, y, np.arange(60), seed=5, max_folds=5)["f1_mean"] < 0.8


def test_prompt_validation_scores_the_defect_class_not_the_ok_class():
    """Regresion: scoring='f1' de sklearn puntua la clase 1 (OK). Aqui la metrica principal
    debe ser la clase DEFECTO (0): con sesgo hacia OK, ambas F1 difieren a proposito."""
    rng = np.random.default_rng(1)
    y = np.array([0] * 10 + [1] * 50)  # pocos defectos
    X = rng.normal(size=(60, 4)) + y[:, None] * 0.3  # senal debil: el probe tiende a decir "OK"
    out = prompt_validation.score_features(X, y, np.arange(60), seed=0, max_folds=5)
    assert out["f1_ok_mean"] > out["f1_mean"]  # f1_mean (defecto) es la peor: no se infla con la clase mayoritaria


def test_report_english_uk_version(cfg_env, tmp_path):
    """La version inglesa usa sus propios textos, su propio archivo y su propia carpeta de figuras."""
    rd = _fake_artifacts(tmp_path)
    md_en = report.generate(lang="en")
    assert "Missed defects: **1**" in md_en and "Held-out test set" in md_en
    assert "Defectos no detectados" not in md_en and "Resultados" not in md_en
    assert (rd / "RESULTS.en.md").read_text(encoding="utf-8") == md_en
    assert "reports/figures/en/confusion_matrix.png" in md_en
    for f in ("confusion_matrix", "roc", "pr", "probability_histogram", "training_curves",
              "prompt_comparison", "optuna"):
        assert (rd / "figures" / "en" / f"{f}.png").stat().st_size > 1000
    # el espanol sigue intacto y sin mezclar idiomas
    md_es = report.generate()
    assert "Defectos no detectados: **1**" in md_es and "Missed defects" not in md_es
    assert "reports/figures/en/" not in md_es


def test_report_empty_and_unknown_language(cfg_env):
    assert "No result files yet" in report.generate(lang="en")
    assert report.pct(None, "en") == "n/a" and report.pct(None, "es") == "n/d"
    import pytest
    with pytest.raises(ValueError):
        report.generate(lang="fr")


def test_report_cli_injects_both_readmes(cfg_env, tmp_path):
    _fake_artifacts(tmp_path)
    marks = f"{report.START}\nold\n{report.END}\n"
    es, en = tmp_path / "README.md", tmp_path / "README.en.md"
    es.write_text(f"# Hola\n{marks}fin\n", encoding="utf-8")
    en.write_text(f"# Hello\n{marks}end\n", encoding="utf-8")
    report.main(["--update-readme", "--readme", str(es)])
    assert "Defectos no detectados" in es.read_text(encoding="utf-8") and "Missed defects" not in es.read_text(encoding="utf-8")
    assert "Missed defects" in en.read_text(encoding="utf-8") and "Defectos no detectados" not in en.read_text(encoding="utf-8")
    assert es.read_text(encoding="utf-8").endswith("fin\n") and en.read_text(encoding="utf-8").endswith("end\n")
