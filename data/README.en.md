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

## Dataset provenance

- **Origin:** a private dataset of textile fabric images, not included in this repository and not redistributed.
- **Labelling:** binary. `OK` (no defects) and `NO_OK` (at least one visible defect).
- **Defect types:** horizontal and vertical runs, holes and oil stains (all grouped under `NO_OK`).
- **Fabric:** white, with no ornamental pattern, with fixed lighting and framing.
- **Size:** approximately 2,200 images, split evenly between `OK` and `NO_OK`. The final figure is slightly lower, because the audit (`make audit`) excludes corrupt or unreadable images; the exact count of each run is recorded in `data/processed/manifest.csv`.
- **Split:** by near-duplicate groups (pHash) with `StratifiedGroupKFold`, so that almost identical images never end up in training and test at the same time. The test set is held out and evaluated only once.
- **Licence:** the images are not published. To reproduce the project, use your own dataset with the structure described above.
