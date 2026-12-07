# Decisiones de diseno

**Idiomas / Languages:** Español (este archivo) · [English (UK)](DESIGN.en.md)

Este documento explica **por que** el pipeline es como es. Cada punto responde a un
error concreto que se detecto (a veces en ejecucion real en Colab) o a un riesgo que se
quiso evitar de antemano.

## 1. El veredicto sale de un cabezal, nunca de texto generado
`TextileDefectClassifier` toma el hidden state de la ultima capa en la ultima posicion de la
secuencia y le aplica una capa `nn.Linear(hidden_size, 2)`. No se usan los logits de
vocabulario (una proyeccion de ~150k tokens pensada para predecir palabras) ni se parsea
texto generado: la salida es determinista, tiene probabilidades y se puede calibrar.

## 2. `padding_side="left"`
Con padding a la derecha, `[:, -1, :]` seria un token de relleno en las muestras cortas del
lote. Con padding a la izquierda, la ultima posicion es siempre el ultimo token real. Se
comprueba en `tests/test_model_and_training.py` (misma secuencia sola y con relleno => mismos logits).

## 3. Particiones sin fuga de datos
- La auditoria calcula un hash perceptual (phash) por imagen y agrupa casi-duplicados.
- `StratifiedGroupKFold` reparte **grupos**, no imagenes, entre test, train y los folds.
- Ese agrupamiento es voraz (desde un ancla) y **no transitivo**; por eso `verify_splits.py`
  recalcula todas las distancias por parejas y falla (exit 1) si algun par cercano cae en
  particiones distintas. Se prueba con un caso A~B, B~C, A≁C que el agrupamiento voraz deja pasar.
- Las columnas `image_id`/`phash` se leen siempre como texto: pandas convierte en numero un
  `0001` o un hash `0000000000000000`, lo que rompia los mapeos (hay un test de regresion).

## 4. El test se toca una vez, y sobre el mejor modelo
- `final_evaluation` se niega a sobrescribir `reports/final_test_evaluation.json` salvo `--force`,
  y lo comprueba **antes** de gastar GPU entrenando.
- Tras entrenar, descarta el modelo en memoria (que refleja el **ultimo** epoch, peor que el
  mejor por el propio early stopping) y **recarga el mejor checkpoint desde disco**. Hay un test
  con un checkpoint trucado a proposito que lo demuestra.

## 5. Metrica: F1 de la clase defecto
No dejar pasar un defecto es el error caro, asi que la clase "positiva" es NO_OK (id 0) en todo el
proyecto (`prompts.POSITIVE_CLASS`). Ademas, `CrossEntropyLoss` usa pesos de clase calculados por
fold (sin division por cero si un fold no tiene alguna clase). No se descarta ningun dato para
"equilibrar": los pesos ya lo compensan.
Nota: `scoring="f1"` de scikit-learn puntua la clase **1** (OK); `prompt_validation` usa un scorer
explicito con `pos_label=0` para ser coherente con el resto.

## 6. LoRA / DoRA y la busqueda con Optuna
- Se adapta solo el decoder de texto (`q,k,v,o,gate,up,down_proj`); `check_target_module_scope`
  comprueba contra el modelo real que ningun `target_module` coincide por sufijo en la torre visual.
- Rango (8-64), DoRA si/no y las dos learning rates se dejan a Optuna: no se asume que la mejora
  publicada de DoRA se traslade a este dataset.
- `HyperbandPruner` con `max_resource = n_folds`: `trial.report` se llama **una vez por fold**
  (`step=fold_idx`), asi que el recurso es el numero de folds, no de epochs. Un pruner configurado
  con otro `max_resource` podaria con una granularidad que no existe.
- El estudio vive en SQLite: si Colab desconecta, volver a lanzar continua donde se quedo.
- Se libera la VRAM en un `finally`, tambien si el entrenamiento lanza una excepcion.

## 7. `float16`, no `bfloat16`, en una T4 gratuita
`model.dtype` es `float16` por defecto. La T4 (arquitectura Turing) no tiene aceleracion por Tensor
Core para bfloat16 (solo Ampere+; ficha tecnica oficial de NVIDIA). No es teorico: un trial en
bfloat16 parecia colgado tras 1.5 h y el mismo en float16 termino en ~40 min, sin NaN en la perdida.
La precision se resuelve en **un solo sitio** (`classifier.MODEL_DTYPE`), de modo que entrenar,
evaluar, analizar errores e inferir usan siempre la misma y un adaptador entrenado en float16 nunca
se carga sobre un backbone en otra precision. Contrapartida: float16 tiene menos rango que bfloat16;
vigila que `train_loss` no sea NaN. En una GPU Ampere+ basta `model.dtype: bfloat16`.

## 8. Memoria
Qwen3-VL usa resolucion dinamica: cada imagen genera un numero distinto de tokens visuales, lo que
fragmenta el asignador de PyTorch. Mitigaciones: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
`batch_size=2` (4 provoco un `OutOfMemoryError` real en una T4 de 16 GB), gradient checkpointing y
acumulacion de gradiente opcional (`training.grad_accum_steps`) para simular un batch mayor.

## 9. La explicacion es una capa de interfaz, no una fuente de verdad
`predict.classify_image()` decide. `generate_explanation()` recibe el veredicto **ya decidido** como
parametro, usa `disable_adapter()` (el adaptador LoRA solo se entreno para clasificar) y su prompt
esta anclado al veredicto. Un test comprueba que el veredicto se calcula antes y que `classify_image`
nunca llama a `generate`.

## 10. Un solo sitio para prompts y configuracion
`prompts.py` y `config.py` eliminan las copias casi identicas de cada prompt/constante que antes
vivian en cada fase. Un test fija el texto exacto de los prompts (cambiarlo invalida los checkpoints)
y otro comprueba que `configs/default.yaml` coincide con los defaults del codigo.

## No verificado (requiere GPU y el modelo real)
- La carga real de `Qwen3-VL-2B-Instruct` y el forward multimodal con imagenes reales de
  resolucion dinamica (revisa el primer batch con `build_collate_fn(processor, debug=True)`).
- El tiempo real por fold/trial: `optuna.n_trials` y `max_epochs` son un punto de partida
  conservador, no una cifra medida.
- La calidad del texto de la explicacion.
- Ningun resultado de rendimiento: el pipeline esta probado, el modelo aun no se ha evaluado en test.
