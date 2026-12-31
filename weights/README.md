# Trained models

`terrain/` has the single-link models with three seeds each. The whole-path models (125 MB) and the fiber models (265 MB) are not in the repository, `scripts/reproduce_training.sh` makes them. The U-Net for the fiber was not stored, its results are in `results/fiber/runs`.

`TrainedModel(run)` in `qno/models/catalog.py` loads a terrain model, `load(run)` in `qno/fiber/models.py` a fiber model.
