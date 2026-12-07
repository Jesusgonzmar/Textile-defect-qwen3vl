# Contribuir / Contributing

**Idiomas / Languages:** [Español](#espanol) · [English (UK)](#english-uk)

## Espanol

Gracias por tu interes. Es un codigo orientado a investigacion, asi que la **correccion y la
honestidad de la evaluacion** van primero.

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

Normas

- Abre una issue antes de cambios grandes.
- Anade o actualiza tests para cualquier cambio de comportamiento; la bateria corre en CPU con un modelo diminuto.
- No cambies los prompts de `prompts.py` a la ligera: definen el experimento (un test los fija) e invalidan los checkpoints ya entrenados.
- No ajustes nada con el conjunto de test. No debilites la guarda de "test una sola vez" de `final_evaluation`.
- Si cambias la precision (`model.dtype`), hazlo en `configs/default.yaml`, nunca con un `torch.bfloat16` suelto en el codigo: un test lo detecta.
- Mantén el comportamiento nuevo como opcional (opt-in) con valores por defecto compatibles y anotalo en `CHANGELOG.md` y `CHANGELOG.en.md`.
- La documentacion es bilingue: si cambias un `.md` que tiene version `.en.md` (README, `docs/`, `data/README`, `CHANGELOG`), actualiza **las dos**. `tests/test_docs.py` avisa si dejan de coincidir.

## English (UK)

Thank you for your interest. This is a research-oriented codebase, so the **correctness and
honesty of the evaluation** come first.

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

Guidelines

- Open an issue before making large changes.
- Add or update tests for any change in behaviour; the suite runs on CPU with a tiny model.
- Do not change the prompts in `prompts.py` casually: they define the experiment (a test pins them) and invalidate checkpoints that have already been trained.
- Never tune anything on the test set. Do not weaken the "test set only once" guard in `final_evaluation`.
- If you change the precision (`model.dtype`), do it in `configs/default.yaml`, never with a stray `torch.bfloat16` in the code: a test catches it.
- Keep new behaviour opt-in, with backwards-compatible defaults, and record it in `CHANGELOG.md` and `CHANGELOG.en.md`.
- The documentation is bilingual: if you change a `.md` file that has an `.en.md` version (README, `docs/`, `data/README`, `CHANGELOG`), update **both**. `tests/test_docs.py` warns you if they stop matching.
