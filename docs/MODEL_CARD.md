# Ficha del modelo

**Idiomas / Languages:** Español (este archivo) · [English (UK)](MODEL_CARD.en.md)

## Descripcion
Clasificador binario OK / NO_OK de fotografias de tejidos industriales. Backbone
`Qwen/Qwen3-VL-2B-Instruct` adaptado con LoRA/DoRA sobre el decoder de texto, mas un cabezal
lineal sobre el hidden state del ultimo token. Desarrollado como Trabajo de Fin de Grado.

## Uso previsto
Apoyo a la inspeccion visual de calidad en tejidos del mismo tipo, iluminacion y camara que el
dataset de entrenamiento. **No** esta pensado como unica barrera de calidad ni para tejidos o
condiciones de captura distintos de los del dataset.

## Datos
Fotografias organizadas en `OK` y `NO_OK`. Procedencia, tamano y licencia del dataset: ver
[`data/README.md`](../data/README.md) (a completar antes de la entrega final). Particiones
versionadas en `data/splits/`, sin fuga de grupos entre test, train y validacion.

## Entrenamiento
Hiperparametros (rango LoRA, DoRA, learning rates) elegidos con Optuna + validacion cruzada
estratificada y consciente de grupos; reentrenamiento final con early stopping; evaluacion en
test **una sola vez**. Detalles en [`DESIGN.md`](DESIGN.md).

## Metricas
**Pendientes**: aun no se ha ejecutado el pipeline sobre el dataset real. Cuando se ejecute,
`make report` genera `reports/RESULTS.md` (metricas, matriz de confusion, ROC/PR) y las inyecta
en el README. Metrica principal: F1 de la clase defecto; se reporta tambien el recall de defecto
(defectos no detectados), que es lo que mas importa en la practica.

## Limitaciones y riesgos
- El rendimiento fuera de la distribucion del dataset (otro tejido, otra luz, otra camara) no esta medido.
- Un falso negativo (defecto marcado como OK) deja pasar una pieza defectuosa; el umbral por
  defecto (argmax) no esta ajustado a un coste concreto de negocio.
- Un test de tamano limitado da intervalos de confianza amplios: no sobreinterpretar diferencias pequenas.
- La explicacion en lenguaje natural es opcional y no esta validada; nunca decide el veredicto.
- Modelo base bajo su propia licencia (Qwen3-VL): revisa sus terminos antes de un uso comercial.

## Como se usa
`python -m textile_defect.inference.predict ruta/a/imagen [--explain]`
