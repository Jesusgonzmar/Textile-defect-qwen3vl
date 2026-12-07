# Changelog

**Idiomas / Languages:** Español (este archivo) · [English (UK)](CHANGELOG.en.md)

Todos los cambios relevantes se documentan aqui. Formato basado en
[Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/); versionado segun [SemVer](https://semver.org/lang/es/).

## [0.1.0] - 2026-12-06
Primera version publicada. Pipeline completo y probado en CPU; **aun sin resultados sobre el dataset real**.

### Anadido
- Paquete instalable `textile_defect` (layout `src/`), configuracion central en YAML y comandos de consola.
- `verify_splits`: auditoria independiente de fugas (distancias phash por parejas entre las particiones finales).
- Analisis de errores con probabilidad de defecto por imagen; generador de informe (`report`):
  matriz de confusion, ROC/PR, curvas de entrenamiento, comparativa de prompts y busqueda Optuna, con
  inyeccion del resumen en el README.
- Opciones (desactivadas por defecto) en el bucle de entrenamiento: acumulacion de gradiente, recorte de gradiente y semilla.
- Tabla completa de trials de Optuna en `reports/optuna_best_params.json`.
- Bateria de tests en CPU, ruff, CI en GitHub Actions, notebook de Colab, `DESIGN.md` y ficha del modelo.
- Documentacion bilingue: espanol e ingles britanico (README, docs, notebook, plantillas de GitHub). El informe (`report`) genera `RESULTS.md` y `RESULTS.en.md` con figuras en cada idioma y actualiza los dos README.
- `tests/test_docs.py`: vigila que las versiones en espanol e ingles tengan la misma estructura, que los enlaces relativos existan y que el notebook sea identico en ambos idiomas.

### Corregido
- La precision del modelo (`float16` por defecto, apta para T4) se resuelve en un unico sitio y la usan **todas**
  las fases (antes, el analisis de errores y la inferencia cargaban bfloat16 por omision).
- `prompt_validation` puntuaba el F1 de la clase OK (`scoring="f1"` usa la clase 1); ahora puntua la clase **defecto**.
  Conviene volver a ejecutarla para confirmar el prompt elegido.
- Los identificadores y hashes numericos (`0001`, `0000000000000000`) se leian como enteros con pandas y rompian los
  mapeos y `verify_splits`; ahora se leen siempre como texto.
- Aviso de transformers 5.x por `gradient_checkpointing_enable` (se usa `activation_checkpointing_enable` si existe).
- Las colisiones de `image_id` entre carpetas de clase se rechazan en la auditoria.

### Cambiado
- Prompts y etiquetas centralizados en `prompts.py` (textos sin cambios, fijados por un test).
- `prompt_validation` pasa de `data/` a `evaluation/` (es evaluacion, no preparacion de datos).
