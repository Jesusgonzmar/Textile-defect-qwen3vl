# Detección de defectos en tejidos textiles con Qwen3-VL-2B

[![CI](https://github.com/Jesusgonzmar/textile-defect-qwen3vl/actions/workflows/ci.yml/badge.svg)](https://github.com/Jesusgonzmar/textile-defect-qwen3vl/actions/workflows/ci.yml)
[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

**Idiomas / Languages:** Español (este archivo) · [English (UK)](README.en.md)

Trabajo de Fin de Grado: clasificacion binaria (**OK / NO_OK**) de fotografias de
tejidos industriales mediante fine-tuning con **LoRA/DoRA** de un modelo de visión y
lenguaje (**Qwen3-VL-2B-Instruct**), con selección de hiperparametros con **Optuna**,
**validación cruzada estratificada y consciente de grupos** y **early stopping**, todo
ejecutable en la **T4 gratuita de Google Colab**.

> El objetivo del repositorio no es solo una cifra, sino que la cifra sea **creible**:
> particiones sin fugas de datos (casi-duplicados incluidos), test que se evalua **una
> sola vez** por diseno, y metrica centrada en la clase importante (el defecto).

## Decisiones de diseno clave

| Decisión | Motivo |
|---|---|
| El veredicto sale de un **cabezal lineal sobre el hidden state** del ultimo token, nunca de texto generado | Salida determinista y calibrable; el texto de un LLM no es un clasificador fiable |
| `padding_side="left"` | Garantiza que la posicion `[-1]` sea siempre el ultimo token real de cada muestra |
| Splits con `StratifiedGroupKFold` + hash perceptual | Imagenes casi-duplicadas jamas quedan repartidas entre train y test |
| `verify_splits` recalcula todas las distancias por parejas | Audita de forma independiente el agrupamiento voraz de la auditoria |
| Test evaluado **una vez**, sobre el **mejor checkpoint** guardado en disco | Evita "mirar el test" repetidamente y evaluar un modelo del ultimo epoch en vez del mejor |
| F1 de la clase **defecto** como metrica principal + pesos de clase | No dejar pasar un defecto es el error caro |
| `float16` (no `bfloat16`) por defecto | La T4 no acelera bfloat16: ~10-20x mas lento en ejecucion real |
| Explicacion en lenguaje natural **desacoplada** del veredicto (`disable_adapter()`) | La explicacion nunca puede contradecir ni cambiar la decision |

El razonamiento completo, y lo que **no** esta verificado, esta en [`docs/DESIGN.md`](docs/DESIGN.md).

## Estructura

```
src/textile_defect/
  config.py  prompts.py  utils.py     configuracion central, prompts fijados, utilidades
  data/        audit_dataset  splits  build_final_dataset  verify_splits        (Fases 1-3)
  models/      classifier                                                       (Fase 4)
  training/    train_fold  optuna_search                                        (Fases 5-6)
  evaluation/  prompt_validation  final_evaluation  error_analysis  report      (Fases 7-8)
  inference/   predict                                                          (Fase 9)
configs/default.yaml      hiperparametros y rutas (todo opcional)
notebooks/                colab_pipeline.ipynb (es) y colab_pipeline.en.ipynb (en): ejecucion completa en Colab
tests/                    bateria de tests en CPU (modelo Llama diminuto)
docs/                     DESIGN.md, MODEL_CARD.md (y sus versiones .en.md en ingles)
data/splits/              test.json y trainval_folds.json (versionados: la particion es auditable)
```

Los datos (`data/raw`, `data/processed`), los checkpoints (`models/`) **no** estan en git: viven en Google Drive.

## Estado del proyecto

- [x] Fase 1 - Auditoria del dataset (hash perceptual, archivos corruptos, ids unicos)
- [x] Fase 2 - Division train/val/test consciente de grupos + verificacion independiente
- [x] Fase 3 - Preprocesado de imagenes y JSON final
- [x] Fase 4 - Arquitectura del clasificador (Qwen3-VL + LoRA/DoRA + cabezal)
- [x] Fase 5 - Bucle de entrenamiento (early stopping, checkpoint del mejor epoch)
- [x] Fase 6 - Busqueda de hiperparametros (Optuna + K-fold + HyperbandPruner, reanudable en SQLite)
- [x] Fase 7 - Reentrenamiento final y evaluacion unica sobre test
- [x] Fase 8 - Analisis de errores
- [x] Fase 9 - Inferencia + explicacion opcional desacoplada
- [ ] **Ejecución completa sobre el dataset real y resultados finales** (pendiente)

## Instalacion

```bash
git clone https://github.com/Jesusgonzmar/textile-defect-qwen3vl.git
cd textile-defect-qwen3vl
pip install -e ".[dev]"        # en Colab, torch ya viene instalado
```

## Como ejecutar (Google Colab, T4 gratuita)

Lo mas comodo es [`notebooks/colab_pipeline.ipynb`](notebooks/colab_pipeline.ipynb) (version inglesa: [`colab_pipeline.en.ipynb`](notebooks/colab_pipeline.en.ipynb)). A mano:

```python
# PRIMERA celda, antes de importar torch (fragmentacion de memoria con resolucion dinamica)
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
```

```bash
make audit      # Fase 1  -> data/processed/manifest.csv
make splits     # Fase 2  -> data/splits/*.json
make build      # Fase 3  -> data/final/dataset.json
make verify     #           auditoria independiente de fugas (exit 1 si hay)
python -m textile_defect.models.classifier   # comprueba los target_modules de LoRA contra el modelo real
make prompts    # validacion de prompt (backbone congelado)
make optuna     # Fase 6  (reanudable: si Colab desconecta, vuelve a ejecutarlo)
make final      # Fase 7  (evalua el test UNA vez; --force solo para repetirlo a conciencia)
make errors     # Fase 8
make report     # figuras + RESULTS.md / RESULTS.en.md + tabla de abajo (en ambos README)
```

Inferencia sobre imagenes nuevas:

```bash
python -m textile_defect.inference.predict ruta/a/imagen_o_carpeta [--explain]
```

## Tests

```bash
make test       # bateria completa en CPU, sin descargar el modelo real
make lint
```

Los tests ejercitan la logica propia del repositorio con un backbone Llama diminuto. **No**
cubren la carga real de Qwen3-VL ni el procesado de imagenes reales de resolucion dinamica;
eso solo se puede comprobar en Colab (ver `docs/DESIGN.md`, seccion "No verificado").

## Resultados

<!-- RESULTS:START -->
Todavia no hay resultados: el pipeline esta completo y probado, pero aun no se ha ejecutado
sobre el dataset real. `make report` rellenara esta seccion a partir de los JSON de `reports/`.
<!-- RESULTS:END -->

## Documentacion bilingue

El README, los documentos de `docs/`, `data/README.md`, el `CHANGELOG` y el notebook existen en **espanol** y en **ingles britanico** (`*.en.md`). `make report` rellena la seccion de resultados de **los dos** README, con figuras en cada idioma (`reports/figures/` y `reports/figures/en/`). Un test (`tests/test_docs.py`) vigila que ambos idiomas no se desincronicen. Los comentarios del codigo y los mensajes de la consola estan en espanol.

## Reproducibilidad

Semilla fija (`seed: 42` en `configs/default.yaml`). Las particiones estan versionadas. La
configuracion (rutas, hiperparametros, precision) vive en un unico YAML; otra configuracion
se usa con `TEXTILE_DEFECT_CONFIG=mi.yaml`.

## Limitaciones

Ver [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md). En resumen: un modelo de 2B parametros
ajustado a un dominio concreto no es una garantia de calidad industrial; su rendimiento fuera
del tipo de tejido y la iluminacion del dataset no esta medido.

## Licencia y cita

MIT (ver [`LICENSE`](LICENSE)). Si usas este trabajo, usa [`CITATION.cff`](CITATION.cff).
