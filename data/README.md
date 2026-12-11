# Datos

**Idiomas / Languages:** Español (este archivo) · [English (UK)](README.en.md)

Las imagenes **no** se versionan: viven en Google Drive. En git solo estan las particiones
(`data/splits/*.json`) para que la division train/val/test sea auditable y no cambie entre ejecuciones.

```
data/raw/ok/        imagenes OK        (Drive, no en git)
data/raw/no_ok/     imagenes NO_OK     (Drive, no en git)
data/processed/     manifest.csv, casi-duplicados, copias redimensionadas   (Drive)
data/splits/        test.json, trainval_folds.json                          (git)
data/final/         dataset.json (lo que consume el entrenamiento)          (Drive o git)
```

Requisito: el nombre de cada archivo (sin extension) debe ser **unico en todo el dataset**; la
auditoria falla con un mensaje claro si no lo es.

## Procedencia del dataset

- **Origen:** dataset privado de imagenes de tejido textil, no incluido en este repositorio y no redistribuido.
- **Etiquetado:** binario. `OK` (tejido sin defectos) y `NO_OK` (al menos un defecto visible).
- **Tipos de defecto:** carreras horizontales y verticales, agujeros y manchas de aceite (todos agrupados en `NO_OK`).
- **Tejido:** blanco, sin patron ornamental, con iluminacion y encuadre fijos.
- **Tamano:** aproximadamente 2.200 imagenes, repartidas a partes iguales entre `OK` y `NO_OK`. La cifra final es algo menor, porque la auditoria (`make audit`) excluye las imagenes corruptas o ilegibles; el recuento exacto de cada ejecucion queda en `data/processed/manifest.csv`.
- **Particion:** por grupos de casi-duplicados (pHash) con `StratifiedGroupKFold`, para que imagenes casi identicas nunca caigan a la vez en entrenamiento y test. El conjunto de test se reserva y se evalua una sola vez.
- **Licencia:** las imagenes no se publican. Para reproducir el proyecto hay que usar un dataset propio con la estructura descrita arriba.
