"""Fases 6-8: Optuna + K-fold, evaluacion final unica, analisis de errores."""
import json

import optuna
import pytest
import torch

from conftest import make_backbone
from textile_defect.evaluation import error_analysis
from textile_defect.evaluation import final_evaluation as fe
from textile_defect.models.classifier import TextileDefectClassifier, build_lora_config
from textile_defect.training import optuna_search as os_
from textile_defect.training import train_fold as tf


def model_factory(lora_r=4, lora_alpha=8, use_dora=False):
    return TextileDefectClassifier(lora_config=build_lora_config(r=lora_r, alpha=lora_alpha, use_dora=use_dora),
                                   backbone=make_backbone(), use_gradient_checkpointing=False)


def bare_factory():
    return TextileDefectClassifier(lora_config=None, backbone=make_backbone(), use_gradient_checkpointing=False)


def fast_train(*a, **kw):
    kw.update(max_epochs=2, patience=2)
    return tf.train_one_fold(*a, batch_size=4, **kw)


# ------------------------------------------------------------------ Fase 6: Optuna

def test_objective_and_study_persist(cfg_env, records, processor, tmp_path):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folds = sorted({r["fold"] for r in records})

    def obj(trial):
        return os_.objective(trial, records, folds, processor, "cpu", model_factory, fast_train,
                             checkpoint_root=tmp_path / "trials")

    study = os_.run_study(obj, n_folds=len(folds), n_trials=2, study_db=tmp_path / "s.db")
    assert len(study.trials) == 2 and all(0 <= t.value <= 1 for t in study.trials if t.value is not None)
    # reanudable: reabrir el estudio desde el mismo .db conserva y amplia los trials
    study = os_.run_study(obj, n_folds=len(folds), n_trials=1, study_db=tmp_path / "s.db")
    assert len(study.trials) == 3
    out = tmp_path / "best.json"
    os_.save_best_params(study, out)
    data = json.loads(out.read_text())
    assert {"best_params", "best_value", "trials"} <= set(data) and len(data["trials"]) == 3


def test_pruner_resource_matches_report_granularity(tmp_path):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = os_.run_study(lambda t: 0.5, n_folds=5, n_trials=1, study_db=tmp_path / "p.db")
    assert isinstance(study.pruner, optuna.pruners.HyperbandPruner)
    assert study.pruner._max_resource == 5  # folds (step=fold_idx), NO epochs


class _StubTrial:
    """Trial minimo para probar el contrato de objective(): report por fold y poda."""

    number = 0

    def __init__(self, prune_after_report=False):
        self.reports, self.prune_after_report = [], prune_after_report

    def suggest_categorical(self, name, choices):
        return choices[0]

    def suggest_float(self, name, low, high, log=False):
        return low

    def report(self, value, step):
        self.reports.append((step, value))

    def should_prune(self):
        return self.prune_after_report


def test_objective_reports_per_fold_and_prunes(records, processor, tmp_path):
    folds = sorted({r["fold"] for r in records})
    f1s = iter([0.2, 0.4, 0.6])

    def fake_train(model, train, val, processor, **kw):
        return {"best_val_f1": next(f1s), "history": []}

    trial = _StubTrial()
    value = os_.objective(trial, records, folds, processor, "cpu", model_factory, fake_train,
                          checkpoint_root=tmp_path)
    assert value == pytest.approx(0.4)
    assert [s for s, _ in trial.reports] == folds  # step = indice de fold
    assert [v for _, v in trial.reports] == pytest.approx([0.2, 0.3, 0.4])  # media acumulada

    f1s = iter([0.1, 0.1, 0.1])
    pruned = _StubTrial(prune_after_report=True)
    with pytest.raises(optuna.TrialPruned):
        os_.objective(pruned, records, folds, processor, "cpu", model_factory, fake_train, checkpoint_root=tmp_path)
    assert len(pruned.reports) == 1  # se poda tras el primer fold, sin entrenar los demas


def test_objective_frees_memory_even_if_training_crashes(records, processor, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(os_, "free_memory", lambda: calls.append(1))

    def crash(*a, **kw):
        raise RuntimeError("OOM simulado")

    with pytest.raises(RuntimeError):
        os_.objective(_StubTrial(), records, [0, 1, 2], processor, "cpu", model_factory, crash,
                      checkpoint_root=tmp_path)
    assert calls == [1]


def test_folds_never_mix_train_and_val(records, processor, tmp_path):
    seen = []

    def spy(model, train, val, processor, **kw):
        seen.append(({r["fold"] for r in train}, {r["fold"] for r in val}))
        return {"best_val_f1": 0.5, "history": []}

    os_.objective(_StubTrial(), records, [0, 1, 2], processor, "cpu", model_factory, spy, checkpoint_root=tmp_path)
    for train_folds, val_folds in seen:
        assert len(val_folds) == 1 and not train_folds & val_folds


# ----------------------------------------------------------- Fase 7: evaluacion final

def test_final_split_has_no_group_leakage(cfg_env, records):
    for i, r in enumerate(records):  # grupos de 2
        r["group_id"] = f"g{i // 2}"
    train, val = fe.build_final_train_val_split(records, val_fraction=0.25, seed=0)
    assert not {r["group_id"] for r in train} & {r["group_id"] for r in val}
    assert len(train) + len(val) == len(records)


def test_compute_full_metrics_matches_hand_calc():
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 1, 1, 1, 1, 1, 0, 1]
    m = fe.compute_full_metrics(y_true, y_pred)
    assert m["confusion_matrix"]["matrix"] == [[3, 1], [1, 5]]
    assert m["recall_defect_class"] == pytest.approx(3 / 4)
    assert m["precision_defect_class"] == pytest.approx(3 / 4)
    assert m["f1_defect_class"] == pytest.approx(3 / 4)
    assert m["accuracy"] == pytest.approx(0.8)


def _best_params_file(tmp_path):
    p = tmp_path / "best.json"
    p.write_text(json.dumps({"best_params": {"lora_r": 4, "use_dora": False, "lr_lora": 5e-3, "lr_head": 1e-2}}))
    return p


def _run_final(records, processor, tmp_path, force=False, train_fn=fast_train, eval_fn=tf.evaluate):
    train = [r for r in records if r["fold"] != 0]
    test = [r for r in records if r["fold"] == 0]
    return fe.run_final_phase(
        train, test, processor, model_factory, bare_factory, train_fn, eval_fn, tf.TextileDataset,
        tf.build_collate_fn, tf.load_checkpoint, "cpu", force=force,
        checkpoint_dir=tmp_path / "final", report_path=tmp_path / "final.json",
        best_params_path=_best_params_file(tmp_path),
    )


def test_final_phase_end_to_end_and_test_once_guard(cfg_env, records, processor, tmp_path):
    for i, r in enumerate(records):
        r["group_id"] = f"g{i}"
    rep = _run_final(records, processor, tmp_path)
    assert (tmp_path / "final.json").exists() and rep["test_metrics"]["n_samples"] == 8
    before = (tmp_path / "final.json").read_text()
    with pytest.raises(RuntimeError, match="UNA sola vez"):
        _run_final(records, processor, tmp_path)
    assert (tmp_path / "final.json").read_text() == before  # NO se sobreescribio
    _run_final(records, processor, tmp_path, force=True)  # el override explicito si funciona


def test_final_phase_evaluates_the_best_checkpoint_not_the_last_epoch(cfg_env, records, processor, tmp_path):
    for i, r in enumerate(records):
        r["group_id"] = f"g{i}"

    def rigged_train(model, train, val, processor, checkpoint_dir, **kw):
        with torch.no_grad():
            model.classifier.weight.fill_(1.0)
        tf.save_checkpoint(model, checkpoint_dir, 0.9, 0)  # el MEJOR checkpoint (pesos = 1.0)
        with torch.no_grad():
            model.classifier.weight.fill_(99.0)  # el modelo en memoria "empeora" despues
        return {"best_val_f1": 0.9, "history": [{"epoch": 0, "train_loss": 1.0, "val_f1": 0.1}]}

    seen = []

    def spy_eval(model, loader, device):
        seen.append(model.classifier.weight.mean().item())
        return tf.evaluate(model, loader, device)

    _run_final(records, processor, tmp_path, train_fn=rigged_train, eval_fn=spy_eval)
    assert seen == [pytest.approx(1.0)]  # se evaluo el checkpoint de disco, no los pesos 99.0 de memoria


def test_best_params_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        fe.load_best_params(tmp_path / "nope.json")


def test_final_phase_refuses_before_training_if_report_exists(cfg_env, records, processor, tmp_path):
    (tmp_path / "final.json").write_text("{}")
    trained = []

    def spy_train(*a, **kw):
        trained.append(1)
        return fast_train(*a, **kw)

    with pytest.raises(RuntimeError):
        _run_final(records, processor, tmp_path, train_fn=spy_train)
    assert trained == []  # la salvaguarda salta ANTES de gastar GPU en entrenar


# --------------------------------------------------------- Fase 8: analisis de errores

@pytest.fixture
def trained(records, processor, tmp_path):
    train = [r for r in records if r["fold"] != 0]
    m = model_factory()
    tf.train_one_fold(m, train, [r for r in records if r["fold"] == 0], processor, checkpoint_dir=tmp_path / "ck",
                      device="cpu", lr_lora=5e-3, lr_head=1e-2, max_epochs=10, patience=10, batch_size=4, seed=0)
    return m


def test_error_analysis_classification_and_export(cfg_env, records, processor, trained, tmp_path):
    test = [r for r in records if r["fold"] == 0]
    out = error_analysis.run_error_analysis(trained, test, processor, "p", "cpu",
                                            report_path=tmp_path / "ea.json", samples_dir=tmp_path / "samples")
    res = out["per_image"]
    for r in res:
        expected = ("correct" if r["true_id"] == r["pred_id"]
                    else "false_negative" if r["true_id"] == 0 else "false_positive")
        assert r["error_type"] == expected and 0 <= r["prob_no_ok"] <= 1
        assert (r["prob_no_ok"] > 0.5) == (r["pred_id"] == 0)
    s = out["summary"]
    assert sum(s["counts"].values()) == len(test)
    n_fn = sum(r["error_type"] == "false_negative" for r in res)
    assert len(list((tmp_path / "samples" / "false_negative").glob("*.jpg"))) == n_fn
    assert json.loads((tmp_path / "ea.json").read_text())["summary"] == s


def test_summarize_hand_calc():
    res = [
        {"true_id": 0, "error_type": "correct", "width": 10, "height": 10},
        {"true_id": 0, "error_type": "false_negative", "width": 20, "height": 20},
        {"true_id": 1, "error_type": "false_positive", "width": 30, "height": 30},
        {"true_id": 1, "error_type": "correct", "width": 40, "height": 40},
    ]
    s = error_analysis.summarize(res)
    assert s["error_rate"] == 0.5 and s["false_negative_rate_among_defects"] == 0.5
    assert s["false_positive_rate_among_ok"] == 0.5 and s["avg_width_correct"] == 25


def test_summarize_empty_does_not_divide_by_zero():
    s = error_analysis.summarize([])
    assert s["error_rate"] == 0.0 and s["false_negative_rate_among_defects"] is None
