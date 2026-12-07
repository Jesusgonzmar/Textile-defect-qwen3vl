"""Documentacion bilingue (espanol / ingles britanico): que no se desincronice ni se rompan enlaces."""
import json
import re
from pathlib import Path

import pytest

from textile_defect.evaluation import report

ROOT = Path(__file__).resolve().parents[1]
# (version en espanol, version en ingles)
PAIRS = [
    ("README.md", "README.en.md"),
    ("CHANGELOG.md", "CHANGELOG.en.md"),
    ("docs/DESIGN.md", "docs/DESIGN.en.md"),
    ("docs/MODEL_CARD.md", "docs/MODEL_CARD.en.md"),
    ("data/README.md", "data/README.en.md"),
]
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
HEADING = re.compile(r"^(#{1,6}) ", re.M)


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _outside_code(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.S)


@pytest.mark.parametrize("es,en", PAIRS)
def test_both_languages_exist_with_same_structure(es, en):
    t_es, t_en = _text(es), _text(en)
    # mismos encabezados (nivel y numero): si uno gana una seccion, el otro tambien
    levels = lambda t: [m.group(1) for m in HEADING.finditer(_outside_code(t))]  # noqa: E731
    assert levels(t_es) == levels(t_en), f"{es} y {en} no tienen la misma estructura de secciones"
    # cada version enlaza a la otra (selector de idioma)
    assert Path(en).name in t_es and Path(es).name in t_en
    assert "Languages" in t_es and "Languages" in t_en


def test_both_readmes_have_exactly_one_results_block():
    for rel in ("README.md", "README.en.md"):
        t = _text(rel)
        assert t.count(report.START) == 1 and t.count(report.END) == 1, rel
        assert t.index(report.START) < t.index(report.END)


def test_relative_links_resolve():
    md_files = [p for p in ROOT.rglob("*.md") if not set(p.relative_to(ROOT).parts) & {".git", ".pytest_cache", ".ruff_cache"}]
    assert len(md_files) >= 14
    broken = []
    for p in md_files:
        for target in LINK.findall(_outside_code(p.read_text(encoding="utf-8"))):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            if not (p.parent / target.split("#")[0]).exists():
                broken.append(f"{p.relative_to(ROOT)} -> {target}")
    assert not broken, broken


def _notebook(name: str) -> dict:
    return json.loads(_text(f"notebooks/{name}"))


def test_notebooks_have_identical_code_in_both_languages():
    es, en = _notebook("colab_pipeline.ipynb"), _notebook("colab_pipeline.en.ipynb")
    kinds = lambda nb: [c["cell_type"] for c in nb["cells"]]  # noqa: E731
    code = lambda nb: ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]  # noqa: E731
    assert kinds(es) == kinds(en)
    assert code(es) == code(en)
    # el primer paso de memoria para la T4 debe seguir en la primera celda de codigo
    assert "expandable_segments:True" in code(es)[0]
    # no se ha dejado ninguna salida de ejecucion guardada
    assert all(not c.get("outputs") for nb in (es, en) for c in nb["cells"] if c["cell_type"] == "code")


def test_ci_and_templates_are_bilingual():
    for rel in (".github/workflows/ci.yml", ".github/pull_request_template.md",
                ".github/ISSUE_TEMPLATE/bug_report.md", ".github/ISSUE_TEMPLATE/feature_request.md"):
        t = _text(rel)
        assert " / " in t, f"{rel} deberia tener texto en espanol e ingles"
    for rel in ("SECURITY.md", "CONTRIBUTING.md"):
        t = _text(rel)
        assert "## Espanol" in t and "## English (UK)" in t
