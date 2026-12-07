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

## Procedencia del dataset (completar antes de la entrega)

- Origen / como se capturo: _por documentar_
- Numero de imagenes (OK / NO_OK): _por documentar_ (lo calcula `make audit`)
- Tipo de tejido, camara e iluminacion: _por documentar_
- Licencia o permiso de uso y redistribucion: _por documentar_ (si las imagenes son de una
  empresa, confirma que no se pueden publicar: este repo no las incluye)
