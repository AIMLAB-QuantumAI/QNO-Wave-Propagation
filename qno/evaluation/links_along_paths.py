"""Single-link models at every receiver of the test paths, sites, and map.

usage: python -m qno.evaluation.links_along_paths exact      all models, the circuits also with 1000 runs
       python -m qno.evaluation.links_along_paths errors     small TF-QuanONet, 1000 runs, p = 1e-3 per CNOT gate
"""
import sys
from multiprocessing import Pool

import numpy as np
import torch

from qno.evaluation.gate_errors import calibration_links
from qno.evaluation.measures import WholePathTest
from qno.folders import choose_device
from qno.models.catalog import TrainedModel, run_names
from qno.models.gate_errors import CircuitWithGateErrors
from qno.terrain.data import load_links
from qno.terrain.inputs import LINK_INPUTS, SECTIONS, link_inputs
from qno.terrain.setting import FIRST_RECEIVER, POWER_FLOOR, RECEIVERS

RUNS = 1000
S240, S600, QON = run_names("tfq240"), run_names("tfq600"), run_names("qon600")
# same random numbers within a group
GROUPS = [(S240[0], S600[0]), (S240[1], S240[2]), (S600[1], S600[2]), QON,
          run_names("qdon24") + run_names("don20") + run_names("mlp36") + run_names("mlp22")]


def links_of_path(job):
    height, antenna = job
    return link_inputs(height, antenna, np.arange(FIRST_RECEIVER, RECEIVERS))


def predict_everywhere(answer, test, workers=6, chunk=1200):  # answer: inputs of many links -> {name: power}
    predictions = {}
    with Pool(workers) as pool:
        for part in ("paths", "map", "sites"):
            paths = test.parts[part]
            for start in range(0, len(paths), chunk):
                rows = slice(start, start + chunk)
                inputs = np.array(pool.map(links_of_path, zip(paths.height[rows], paths.antenna[rows]), chunksize=25))
                for name, power in answer(inputs.reshape(-1, LINK_INPUTS)).items():
                    arrays = predictions.setdefault(name, {})
                    if part not in arrays:
                        arrays[part] = np.zeros(paths.height.shape, np.float32)
                    arrays[part][rows, FIRST_RECEIVER:] = power.reshape(inputs.shape[:2])
    for name, power in predictions.items():
        test.save(name, test.measure(power))


def exact(groups=GROUPS):
    test, device = WholePathTest(), choose_device()
    for group in groups:
        models = [TrainedModel(run, device) for run in group]
        rng = np.random.default_rng(11)

        @torch.no_grad()
        def answer(inputs):
            powers = {}
            for model in models:
                if "branch_layers" not in model.settings:
                    powers[model.run] = model.power(inputs, batch=100000)
                    continue
                parts = [model.net.mean_and_variance(x[None, :, :SECTIONS], x[None, :, SECTIONS:])
                         for x in torch.as_tensor(inputs, device=device).split(20000)]
                mean, variance = (torch.cat(values, 1)[0].cpu().numpy() for values in zip(*parts))
                noisy = mean + rng.standard_normal(len(mean)) * np.sqrt(variance / RUNS)
                bias = model.net.bias[0].item()
                powers[model.run] = model.to_power(mean + bias)
                powers[f"{model.run}_{RUNS}runs"] = model.to_power(noisy + bias)
            return powers

        predict_everywhere(answer, test)


def errors(p=1e-3):
    rng, device = np.random.default_rng(12), choose_device()
    circuits = {run: CircuitWithGateErrors(TrainedModel(run).net.circuit(0), p, device) for run in S240}

    def measured(circuit, inputs):
        mean, variance = circuit.mean_and_variance(inputs)
        return mean + rng.standard_normal(len(mean)) * np.sqrt(variance / RUNS)

    x, y = load_links("val")[:2]
    chosen = calibration_links(len(y))
    lines = {run: np.polyfit(measured(circuit, x[chosen]), y[chosen], 1) for run, circuit in circuits.items()}
    predict_everywhere(lambda inputs: {f"{run}_{RUNS}runs_p{p:g}": np.maximum(np.polyval(
        lines[run], measured(circuit, inputs)), POWER_FLOOR) for run, circuit in circuits.items()}, WholePathTest())


if __name__ == "__main__":
    if sys.argv[1:] not in (["exact"], ["errors"]):
        sys.exit(__doc__)
    exact() if sys.argv[1] == "exact" else errors()
