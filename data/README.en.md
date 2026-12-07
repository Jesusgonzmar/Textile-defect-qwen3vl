# Data

**Idiomas / Languages:** [Español](README.md) · English (UK) (this file)

The images are **not** versioned: they live in Google Drive. Only the splits (`data/splits/*.json`)
are in git, so that the train/validation/test division is auditable and does not change between runs.

```
data/raw/ok/        OK images          (Drive, not in git)
data/raw/no_ok/     NO_OK images       (Drive, not in git)
data/processed/     manifest.csv, near-duplicates, resized copies           (Drive)
data/splits/        test.json, trainval_folds.json                          (git)
data/final/         dataset.json (what the training consumes)               (Drive or git)
```

Requirement: the name of every file (without its extension) must be **unique across the whole dataset**; the
audit fails with a clear message if it is not.

## Dataset provenance (to be completed before submission)

- Origin / how it was captured: _to be documented_
- Number of images (OK / NO_OK): _to be documented_ (computed by `make audit`)
- Fabric type, camera and lighting: _to be documented_
- Licence or permission for use and redistribution: _to be documented_ (if the images belong to a
  company, confirm that they cannot be published: this repository does not include them)
