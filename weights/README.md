# Trained models

`terrain/` has the single-link models with three seeds each. The whole-path models and the fiber models are in `weights-terrain.zip` and `weights-fiber.zip` of the [release](https://github.com/AIMLAB-QuantumAI/QNO-Wave-Propagation/releases/tag/v1.0). Unpack both in the root of the repository. The U-Net for the fiber was not stored, its results are in `results/fiber/runs`.

`TrainedModel(run)` in `qno/models/catalog.py` loads a terrain model, `load(run)` in `qno/fiber/models.py` a fiber model.
