"""Generador de informe: convierte los JSON que produce el pipeline en figuras y
un resumen en Markdown, en espanol (por defecto) e ingles britanico.

Lee lo que exista en ``reports/`` (y ``data/final/dataset.json``) y se salta en
silencio lo que falte, asi que se puede ejecutar tras cualquier fase. NUNCA
inventa cifras: cada figura y cada tabla sale de un archivo generado por el
pipeline. Las curvas ROC / PR son descriptivas; no se ajusta ningun umbral sobre
el test.

Salidas (en ``reports/``):
  - espanol: RESULTS.md        y figures/*.png
  - ingles:  RESULTS.en.md     y figures/en/*.png

Con ``--update-readme`` el resumen se inyecta entre las marcas
``<!-- RESULTS:START -->`` y ``<!-- RESULTS:END -->`` de README.md (espanol) y,
si existe, de README.en.md (ingles).

    python -m textile_defect.evaluation.report [--update-readme] [--lang es|en|both]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve  # noqa: E402

from textile_defect.config import get_path  # noqa: E402

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
C_DEFECT, C_OK = "#c0392b", "#2c7fb8"
LANGS = ("es", "en")

# Todos los textos visibles (figuras y Markdown) en un solo sitio, por idioma.
STR = {
    "es": {
        "pred": "Prediccion", "real": "Real", "cm_title": "Matriz de confusion (test)",
        "fpr": "Tasa de falsos positivos", "tpr": "Tasa de verdaderos positivos (recall de defecto)",
        "roc_title": "ROC (test)", "recall_def": "Recall (defecto)", "prec_def": "Precision (defecto)",
        "pr_title": "Precision-recall (test)", "prevalence": "prevalencia",
        "true_defect": "defecto real", "true_ok": "OK real", "p_defect": "P(defecto)", "images": "Imagenes",
        "hist_title": "Probabilidad de defecto predicha (test)",
        "train_loss": "perdida de train", "train_loss_y": "Perdida de train", "val_f1": "F1 val (defecto)",
        "val_f1_y": "F1 de validacion (defecto)", "final_training": "Entrenamiento final",
        "probe_f1": "F1 del probe lineal (defecto)", "prompt_cmp": "Comparacion de prompts (rasgos congelados)",
        "complete": "completo", "best_so_far": "mejor hasta ahora", "pruned": "podado",
        "cv_f1": "F1 medio CV (defecto)", "optuna_title": "Busqueda con Optuna",
        "na": "n/d",
        "h_results": "Resultados",
        "generated": "_Generado por `textile-report` a partir de los JSON de `reports/`. Nada de aqui se escribe a mano._",
        "h_dataset": "Dataset",
        "dataset_line": "{n_images} imagenes en {n_groups} grupos (consciente de duplicados).",
        "t_splits": "| Particion | Imagenes | NO_OK | OK |",
        "h_prompts": "Seleccion de prompt (rasgos congelados, CV group-aware)",
        "t_prompts": "| Prompt | F1 defecto (media ± desv.) |",
        "h_optuna": "Busqueda de hiperparametros (Optuna, K-fold)",
        "optuna_line": "Mejor F1 medio CV (defecto): **{best:.3f}** ({done} trials completos, {pruned} podados).",
        "t_params": "| Parametro | Mejor valor |",
        "h_test": "Test apartado (evaluado una sola vez)",
        "t_metrics": "| Metrica | Valor |",
        "m_f1": "F1 (defecto)", "m_prec": "Precision (defecto)", "m_rec": "Recall (defecto)",
        "m_ap": "Precision media (AP)", "m_n": "Imagenes de test",
        "cm_line": ("Matriz de confusion (filas = real, columnas = prediccion, orden NO_OK, OK): "
                    "`{r0}`, `{r1}`. Defectos no detectados: **{fn}**; falsas alarmas: **{fp}**."),
        "h_errors": "Analisis de errores",
        "errors_line": ("Tasa de error global {err}; defectos no detectados (falsos negativos) {fn} de los defectos; "
                        "falsas alarmas {fp} de las imagenes OK."),
        "empty": "Todavia no hay archivos de resultados. Ejecuta antes el pipeline (ver el README).",
    },
    "en": {
        "pred": "Predicted", "real": "Actual", "cm_title": "Confusion matrix (test)",
        "fpr": "False positive rate", "tpr": "True positive rate (defect recall)",
        "roc_title": "ROC (test)", "recall_def": "Recall (defect)", "prec_def": "Precision (defect)",
        "pr_title": "Precision-recall (test)", "prevalence": "prevalence",
        "true_defect": "actual defect", "true_ok": "actual OK", "p_defect": "P(defect)", "images": "Images",
        "hist_title": "Predicted defect probability (test)",
        "train_loss": "training loss", "train_loss_y": "Training loss", "val_f1": "validation F1 (defect)",
        "val_f1_y": "Validation F1 (defect)", "final_training": "Final training",
        "probe_f1": "Linear-probe F1 (defect)", "prompt_cmp": "Prompt comparison (frozen features)",
        "complete": "completed", "best_so_far": "best so far", "pruned": "pruned",
        "cv_f1": "Mean CV F1 (defect)", "optuna_title": "Optuna search",
        "na": "n/a",
        "h_results": "Results",
        "generated": "_Generated by `textile-report` from the JSON files in `reports/`. Nothing here is written by hand._",
        "h_dataset": "Dataset",
        "dataset_line": "{n_images} images in {n_groups} groups (duplicate-aware).",
        "t_splits": "| Split | Images | NO_OK | OK |",
        "h_prompts": "Prompt selection (frozen features, group-aware CV)",
        "t_prompts": "| Prompt | Defect F1 (mean ± s.d.) |",
        "h_optuna": "Hyperparameter search (Optuna, K-fold)",
        "optuna_line": "Best mean CV F1 (defect): **{best:.3f}** ({done} completed trials, {pruned} pruned).",
        "t_params": "| Parameter | Best value |",
        "h_test": "Held-out test set (evaluated once)",
        "t_metrics": "| Metric | Value |",
        "m_f1": "F1 (defect)", "m_prec": "Precision (defect)", "m_rec": "Recall (defect)",
        "m_ap": "Average precision (AP)", "m_n": "Test images",
        "cm_line": ("Confusion matrix (rows = actual, columns = predicted, order NO_OK, OK): "
                    "`{r0}`, `{r1}`. Missed defects: **{fn}**; false alarms: **{fp}**."),
        "h_errors": "Error analysis",
        "errors_line": ("Overall error rate {err}; missed defects (false negatives) {fn} of the defects; "
                        "false alarms {fp} of the OK images."),
        "empty": "No result files yet. Run the pipeline first (see the README).",
    },
}


def _check_lang(lang: str) -> str:
    if lang not in LANGS:
        raise ValueError(f"Idioma no soportado / unsupported language: {lang!r} (usa / use {LANGS})")
    return lang


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path.name


def plot_confusion(matrix, out: Path, lang: str = "es") -> str:
    t = STR[_check_lang(lang)]
    m = np.array(matrix)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(m, cmap="Blues")
    names = ["NO_OK", "OK"]
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel(t["pred"])
    ax.set_ylabel(t["real"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(m[i, j]), ha="center", va="center",
                    color="white" if m[i, j] > m.max() / 2 else "black", fontsize=14)
    ax.set_title(t["cm_title"])
    return _save(fig, out)


def plot_roc_pr(per_image: list[dict], out_dir: Path, lang: str = "es") -> dict:
    t = STR[_check_lang(lang)]
    y = np.array([1 if r["true_id"] == 0 else 0 for r in per_image])  # 1 = defecto
    s = np.array([r["prob_no_ok"] for r in per_image])
    if y.min() == y.max():  # una sola clase en test: ROC/PR no estan definidas
        return {}
    fpr, tpr, _ = roc_curve(y, s)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.plot(fpr, tpr, color=C_DEFECT, lw=2, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(xlabel=t["fpr"], ylabel=t["tpr"], title=t["roc_title"])
    ax.legend(loc="lower right")
    roc_file = _save(fig, out_dir / "roc.png")

    prec, rec, _ = precision_recall_curve(y, s)
    ap = average_precision_score(y, s)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.plot(rec, prec, color=C_DEFECT, lw=2, label=f"AP = {ap:.3f}")
    ax.axhline(y.mean(), ls="--", color="grey", lw=1, label=f"{t['prevalence']} = {y.mean():.2f}")
    ax.set(xlabel=t["recall_def"], ylabel=t["prec_def"], title=t["pr_title"], ylim=(0, 1.02))
    ax.legend(loc="lower left")
    pr_file = _save(fig, out_dir / "pr.png")

    fig, ax = plt.subplots(figsize=(5, 3.6))
    bins = np.linspace(0, 1, 21)
    ax.hist(s[y == 1], bins=bins, alpha=0.7, color=C_DEFECT, label=t["true_defect"])
    ax.hist(s[y == 0], bins=bins, alpha=0.7, color=C_OK, label=t["true_ok"])
    ax.set(xlabel=t["p_defect"], ylabel=t["images"], title=t["hist_title"])
    ax.legend()
    hist_file = _save(fig, out_dir / "probability_histogram.png")
    return {"roc_auc": float(roc_auc), "average_precision": float(ap),
            "files": [roc_file, pr_file, hist_file]}


def plot_training_curves(history: list[dict], out: Path, lang: str = "es") -> str:
    t = STR[_check_lang(lang)]
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(ep, [h["train_loss"] for h in history], color=C_OK, marker="o", label=t["train_loss"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel(t["train_loss_y"])
    ax2 = ax.twinx()
    ax2.plot(ep, [h["val_f1"] for h in history], color=C_DEFECT, marker="s", label=t["val_f1"])
    ax2.set_ylabel(t["val_f1_y"])
    ax2.set_ylim(0, 1.02)
    ax.set_title(t["final_training"])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right")
    return _save(fig, out)


def plot_prompts(results: list[dict], out: Path, lang: str = "es") -> str:
    t = STR[_check_lang(lang)]
    names = [r["prompt_name"] for r in results]
    means = [r["f1_mean"] for r in results]
    stds = [r["f1_std"] for r in results]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.bar(names, means, yerr=stds, color=C_OK, capsize=4)
    ax.set(ylabel=t["probe_f1"], title=t["prompt_cmp"], ylim=(0, 1.05))
    return _save(fig, out)


def plot_optuna(trials: list[dict], out: Path, lang: str = "es") -> str:
    t = STR[_check_lang(lang)]
    done = [x for x in trials if x["state"] == "COMPLETE" and x["value"] is not None]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.scatter([x["number"] for x in done], [x["value"] for x in done], color=C_OK, label=t["complete"])
    if done:
        best = np.maximum.accumulate([x["value"] for x in done])
        ax.step([x["number"] for x in done], best, where="post", color=C_DEFECT, label=t["best_so_far"])
    pruned = [x for x in trials if x["state"] == "PRUNED"]
    if pruned:
        ax.scatter([x["number"] for x in pruned], [0] * len(pruned), marker="x", color="grey", label=t["pruned"])
    ax.set(xlabel="Trial", ylabel=t["cv_f1"], title=t["optuna_title"])
    ax.legend()
    return _save(fig, out)


def dataset_stats(records: list[dict]) -> dict:
    stats: dict = {"n_images": len(records), "n_groups": len({r["group_id"] for r in records}), "splits": {}}
    for split in sorted({r["split"] for r in records}):
        sub = [r for r in records if r["split"] == split]
        stats["splits"][split] = {
            "n": len(sub),
            "NO_OK": sum(r["label_id"] == 0 for r in sub),
            "OK": sum(r["label_id"] == 1 for r in sub),
        }
    return stats


def pct(x, lang: str = "es") -> str:
    return STR[_check_lang(lang)]["na"] if x is None else f"{100 * x:.1f}%"


def results_filename(lang: str = "es") -> str:
    return "RESULTS.md" if _check_lang(lang) == "es" else "RESULTS.en.md"


def figures_subdir(lang: str = "es") -> str:
    return "figures" if _check_lang(lang) == "es" else "figures/en"


def build_markdown(stats, prompts, optuna_rep, final, errors, extra, figs: list[str], lang: str = "es") -> str:
    t = STR[_check_lang(lang)]
    lines = [f"## {t['h_results']}", "", t["generated"], ""]
    n_header = len(lines)
    if stats:
        lines += [f"### {t['h_dataset']}", "",
                  t["dataset_line"].format(n_images=stats["n_images"], n_groups=stats["n_groups"]), "",
                  t["t_splits"], "|---|---:|---:|---:|"]
        lines += [f"| {k} | {v['n']} | {v['NO_OK']} | {v['OK']} |" for k, v in stats["splits"].items()]
        lines.append("")
    if prompts:
        lines += [f"### {t['h_prompts']}", "", t["t_prompts"], "|---|---:|"]
        lines += [f"| {r['prompt_name']} | {r['f1_mean']:.3f} ± {r['f1_std']:.3f} |" for r in prompts]
        lines.append("")
    if optuna_rep:
        lines += [f"### {t['h_optuna']}", "",
                  t["optuna_line"].format(best=optuna_rep["best_value"], done=optuna_rep["n_trials_completed"],
                                          pruned=optuna_rep["n_trials_pruned"]), "",
                  t["t_params"], "|---|---|"]
        lines += [f"| `{k}` | {v:.3g} |" if isinstance(v, float) else f"| `{k}` | {v} |"
                  for k, v in optuna_rep["best_params"].items()]
        lines.append("")
    if final:
        m = final["test_metrics"]
        cm = m["confusion_matrix"]["matrix"]
        lines += [f"### {t['h_test']}", "",
                  t["t_metrics"], "|---|---:|",
                  f"| Accuracy | {pct(m['accuracy'], lang)} |",
                  f"| {t['m_f1']} | {pct(m['f1_defect_class'], lang)} |",
                  f"| {t['m_prec']} | {pct(m['precision_defect_class'], lang)} |",
                  f"| {t['m_rec']} | {pct(m['recall_defect_class'], lang)} |"]
        if extra:
            lines += [f"| ROC AUC | {extra['roc_auc']:.3f} |",
                      f"| {t['m_ap']} | {extra['average_precision']:.3f} |"]
        lines += [f"| {t['m_n']} | {m['n_samples']} |", "",
                  t["cm_line"].format(r0=cm[0], r1=cm[1], fn=cm[0][1], fp=cm[1][0]), ""]
    if errors:
        s = errors["summary"]
        lines += [f"### {t['h_errors']}", "",
                  t["errors_line"].format(err=pct(s["error_rate"], lang),
                                          fn=pct(s["false_negative_rate_among_defects"], lang),
                                          fp=pct(s["false_positive_rate_among_ok"], lang)), ""]
    for f in figs:
        lines.append(f"![{f}](reports/{figures_subdir(lang)}/{f})")
    if figs:
        lines.append("")
    if len(lines) == n_header:
        lines.append(t["empty"])
    return "\n".join(lines)


def inject_readme(readme: Path, block: str) -> bool:
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        return False
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{block}\n{END}{tail}", encoding="utf-8")
    return True


def english_readme_path(readme: Path) -> Path:
    """README.md -> README.en.md (junto al original)."""
    return readme.with_name(f"{readme.stem}.en{readme.suffix}")


def generate(reports_dir: Path | None = None, dataset_json: Path | None = None,
             history_path: Path | None = None, lang: str = "es") -> str:
    _check_lang(lang)
    reports_dir = reports_dir or get_path("reports_dir")
    dataset_json = dataset_json or get_path("dataset_json")
    history_path = history_path or (get_path("final_checkpoint") / "history.json")
    fig_dir = reports_dir / figures_subdir(lang)
    figs: list[str] = []

    records = _load(dataset_json)
    stats = dataset_stats(records) if records else None
    prompts = _load(reports_dir / "prompt_validation.json")
    optuna_rep = _load(reports_dir / "optuna_best_params.json")
    final = _load(reports_dir / "final_test_evaluation.json")
    errors = _load(reports_dir / "error_analysis.json")
    history = _load(history_path)

    extra: dict = {}
    if final:
        figs.append(plot_confusion(final["test_metrics"]["confusion_matrix"]["matrix"],
                                   fig_dir / "confusion_matrix.png", lang))
    if errors:
        extra = plot_roc_pr(errors["per_image"], fig_dir, lang)
        figs += extra.get("files", [])
    if history:
        figs.append(plot_training_curves(history, fig_dir / "training_curves.png", lang))
    if prompts:
        figs.append(plot_prompts(prompts, fig_dir / "prompt_comparison.png", lang))
    if optuna_rep and optuna_rep.get("trials"):
        figs.append(plot_optuna(optuna_rep["trials"], fig_dir / "optuna.png", lang))

    md = build_markdown(stats, prompts, optuna_rep, final, errors, extra or None, figs, lang)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / results_filename(lang)).write_text(md, encoding="utf-8")
    return md


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--update-readme", action="store_true",
                        help="Inyecta el resumen en README.md y README.en.md / Injects the summary into the READMEs")
    parser.add_argument("--readme", type=Path, default=Path("README.md"),
                        help="README en espanol; el ingles es README.en.md junto a el")
    parser.add_argument("--lang", choices=[*LANGS, "both"], default="both")
    args = parser.parse_args(argv)

    for lang in LANGS if args.lang == "both" else (args.lang,):
        md = generate(lang=lang)
        print(f"\n===== {results_filename(lang)} =====\n{md}")
        if args.update_readme:
            readme = args.readme if lang == "es" else english_readme_path(args.readme)
            if not readme.exists():
                print(f"\n[{lang}] No existe / not found: {readme}")
            elif inject_readme(readme, md):
                print(f"\n[{lang}] README actualizado / updated: {readme}")
            else:
                print(f"\n[{lang}] No se encuentran las marcas / markers not found: {START} / {END} en/in {readme}")


if __name__ == "__main__":
    main()
