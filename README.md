# QNO wave propagation

Jioh Lee and Joongheon Kim, Korea University

Quantum neural operators (QNOs) for two wave-propagation problems in communications, together with the classical models and formulas they are compared with.

**Coverage over terrain.** Received power at 800 MHz along 15 km of real ground. The data come from a split-step solver of the parabolic equation. Whole-path models return the power at all 1024 receivers, single-link models the power at one receiver. The tests measure the error in dB, the decision whether a receiver is served, and the choice of a base-station site.

**Optical fiber.** A window of a QPSK signal after 80 km of fiber, with dispersion only or with dispersion, loss, and the Kerr effect.

One of the five-qubit circuits for the terrain also ran on `ibm_boston`. The measured counts are in `results/hardware`.

| Name in the code | Model | Paper |
|---|---|---|
| `qfn` | Quantum Fourier Networks | Jain et al., Quantum Sci. Technol. 9, 035026 (2024) |
| `ph16probn` | PH-QFNO | Marcandelli et al., IEEE QCE (2025) |
| `cvq` | CV-QFNO | Marcandelli et al., Entropy 28, 737 (2026) |
| `qdon24` | Quantum DeepONet | Xiao et al., Quantum 9, 1761 (2025) |
| `qon600` | QuanONet | Wang et al., ICML (2025) |
| `tfq600`, `tfq240`, `tfq120` | TF-QuanONet with 600, 240, or 120 CNOT gates | Wang et al., Nat. Mach. Intell. 8, 1371 (2026) |
| `fno32`, `fno16` | FNO | Li et al., ICLR (2021) |
| `don20` | DeepONet | Lu et al., Nat. Mach. Intell. 3, 218 (2021) |
| `unet34`, `unet17` | U-Net | Bonnafont et al., EuCAP (2024) |
| `mlp36`, `mlp22` | fully connected network | |

Apart from the run on `ibm_boston`, the circuits are simulated on a classical computer. `qno/models/catalog.py` has the settings and some more variants, `qno/fiber/models.py` those of the fiber.

## Installation

Python 3.10, tested on Linux.

```bash
git clone https://github.com/AIMLAB-QuantumAI/QNO-Wave-Propagation.git
cd QNO-Wave-Propagation
conda env create -f environment.yml
conda activate qno-wave-propagation
```

or `pip install -r requirements.txt`. Both install PyTorch for the CPU. To use a GPU, replace it:

```bash
pip uninstall -y torch
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
```

## Usage

From the root of the repository:

```bash
python -m qno.example --hill 45 --distance 12    # received power 12 km away, behind a hill of 45 m
python -m pytest
python -m qno.report.main_table                  # all models
python -m qno.report.numbers                     # other results
```

These commands use the stored models and results. To make the terrain data and train a circuit:

```bash
python -m qno.terrain.tiles                      # 204 MB
python -m qno.terrain.make_paths --workers 12
python -m qno.terrain.make_links
python -m qno.training.train_circuit tfq240
python -m qno.evaluation.link_models tfq240
```

## Reproducing the results

- `scripts/reproduce_data.sh`: elevation tiles and all data sets, 20 min, 1 GB
- `scripts/reproduce_training.sh`: all models, 9 h
- `scripts/reproduce_evaluation.sh`: all tests, 15 min
- `scripts/reproduce_report.sh`: table, figures, and numbers

The times are for 12 CPU cores (Ryzen 9 9900X) and an RTX 5070 Ti. `results/` already has all results as JSON files. The scripts overwrite them and the files in `weights/`. Set `QNO_RESULTS`, `QNO_WEIGHTS`, or `QNO_DATA` to use other folders. `QNO_GPU_FRACTION=0.2` limits the GPU memory.

Only the single-link models are in `weights/`. The whole-path and fiber models are attached to the [release](https://github.com/AIMLAB-QuantumAI/QNO-Wave-Propagation/releases/tag/v1.0). To add them, in the root of the repository:

```bash
curl -LO https://github.com/AIMLAB-QuantumAI/QNO-Wave-Propagation/releases/download/v1.0/weights-terrain.zip    # 102 MB
curl -LO https://github.com/AIMLAB-QuantumAI/QNO-Wave-Propagation/releases/download/v1.0/weights-fiber.zip      # 245 MB
unzip weights-terrain.zip
unzip weights-fiber.zip
```

With them and the data, `scripts/reproduce_evaluation.sh` runs without training.

Data and most trainings come out the same on the same machine. The U-Net changes by a few hundredths of a dB from run to run. Results with a finite number of runs are random, two tests of one circuit differ by up to 0.05 dB with 1000 runs per link and 0.15 dB with 100 runs.

### Learning rates

`python -m qno.training.scan NAME` trains seed 0 with 1e-3, 3e-3, and 1e-2 and goes on until both neighbors of the best rate are worse on the validation data. Exceptions:

- TF-QuanONet: rate and encoding scale from five shorter runs with 600 CNOT gates (`results/terrain/circuit_first_runs.json`), also used for 240 and 120
- QuanONet: 15 runs with `--scales` (`results/terrain/runs/qon600scale*.json`)
- `mlp22`: rate of `mlp36`. Its own scan ends at 1e-1 and changes the test error from 2.61 to 2.60 dB.
- `cvq0`, `qfnpw`, `qfnorth`, `qfngain`, `qfnpad`, `qfnbias`, `cvqhalf200`, `cvqquarter400`: rate of the model that they change
- fiber: 3e-4, 1e-3, 3e-3, and 1e-2 for every model, and 1e-4 or 3e-2 if the best rate was at the edge (`results/fiber/runs`)

## Quantum processor

```bash
python -m qno.hardware.placement       # five qubits and the shortest circuits, from the stored calibration
python -m qno.hardware.jobs check 1    # circuits of a job (0 to 4) against the trained model
python -m qno.hardware.evaluate        # results from the stored counts
```

`check` needs `links.npz`, `evaluate` also `paths.npz`. To send the jobs again, save an [IBM Quantum account](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/save-credentials), point `QNO_RESULTS` to a new folder with a new `hardware/calibration.json`, and run `placement` for it. Then `python -m qno.hardware.jobs send JOB --limit SECONDS` sends one job, which uses processor time, and `python -m qno.hardware.jobs fetch` stores the counts.

The measurements were made with IBM Quantum services. The views expressed are those of the authors and do not reflect the official policy or position of IBM or the IBM Quantum team.

## Data and license

The ground heights are from [Terrain Tiles](https://registry.opendata.aws/terrain-tiles), see [data/README.md](data/README.md) for the attributions. The code has an MIT license. The Fourier layer of the FNO follows [neuraloperator](https://github.com/neuraloperator/neuraloperator) (MIT license).
