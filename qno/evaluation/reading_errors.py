"""QFN, CV-QFNO, PH-QFNO, and quantum DeepONet with a finite number of runs per layer.

Reading D entries to a relative error eps takes about D / eps^2 runs.  QFN and CV-QFNO get a normal error of eps times
the RMS value of the layer output, PH-QFNO the counting error of its probabilities.  Quantum DeepONet is read by
tomography.

usage: python -m qno.evaluation.reading_errors [spectral | links | paths]
"""
import sys

import numpy as np
import torch

from qno.evaluation.links_along_paths import links_of_path
from qno.evaluation.measures import link_measures, path_measures
from qno.folders import RESULTS, add_to_json, choose_device
from qno.models.catalog import TrainedModel, run_names
from qno.models.deeponet import tomography
from qno.terrain.data import load_links, load_paths
from qno.terrain.inputs import SECTIONS, path_inputs
from qno.terrain.setting import DISTANCE, FIRST_RECEIVER, POWER_FLOOR

FILE = RESULTS / "terrain" / "reading_errors.json"
WIDTH = 24  # quantum DeepONet


def mean_over_seeds(results):
    return {key: float(np.mean([result[key] for result in results])) for key in results[0]}


def spectral():
    paths, device = load_paths("test"), choose_device()
    inputs = path_inputs(paths.height, paths.antenna)
    for name in ("qfn", "cvq", "ph16probn"):
        results = {}
        for seed, run in enumerate(run_names(name)):
            model, generator = TrainedModel(run, device), torch.Generator(device).manual_seed(seed)
            for eps in (0, 0.01, 0.03, 0.1, 0.3):
                def read(layer, before, matrices, exact):
                    noise = torch.randn(exact.shape, device=device, generator=generator)
                    if name.startswith("ph"):
                        return (exact + eps * exact.clamp_min(0).sqrt() * noise).clamp_min(0)
                    return exact + eps * exact.pow(2).mean((1, 2), keepdim=True).sqrt() * noise

                results.setdefault(f"{eps:g}", []).append(path_measures(model.power(inputs, read=read), paths.power))
        results = {eps: mean_over_seeds(values) for eps, values in results.items()}
        add_to_json(FILE, {name: results})
        print(name, {eps: round(value["rmse"], 2) for eps, value in results.items()}, "dB", flush=True)


def tomography_runs(eps):
    return round(WIDTH / eps ** 2)


def deeponet_power(model, inputs, runs, rng):
    read = (lambda g: tomography(g, runs, rng)) if runs else None
    with torch.no_grad():
        output = [model.net(x[:, :SECTIONS], x[:, SECTIONS:], read) for x in torch.as_tensor(inputs).split(100000)]
    return model.to_power(torch.cat(output).numpy())


def deeponet_links():
    inputs, power, _, receiver = load_links("test")
    results = {}
    for seed, run in enumerate(run_names("qdon24")):
        model, rng = TrainedModel(run), np.random.default_rng(seed)
        for eps in (0, 0.03, 0.1, 0.3):
            prediction = deeponet_power(model, inputs, eps and tomography_runs(eps), rng)
            results.setdefault(f"{eps:g}", []).append(link_measures(prediction, power, DISTANCE[receiver]))
    results = {eps: mean_over_seeds(values) for eps, values in results.items()}
    add_to_json(FILE, {"qdon24, links": results})
    print("qdon24, links", {eps: round(value["rmse"], 2) for eps, value in results.items()}, "dB", flush=True)


def deeponet_paths():
    paths = load_paths("test")
    inputs = np.concatenate([links_of_path(job) for job in zip(paths.height, paths.antenna)])
    results = {}
    for seed, run in enumerate(run_names("qdon24")):
        model, rng = TrainedModel(run), np.random.default_rng(seed)
        for eps in (0, 0.03, 0.1):
            prediction = np.full(paths.power.shape, POWER_FLOOR, np.float32)
            values = deeponet_power(model, inputs, eps and tomography_runs(eps), rng)
            prediction[:, FIRST_RECEIVER:] = values.reshape(len(paths), -1)
            results.setdefault(f"{eps:g}", []).append(path_measures(prediction, paths.power))
    results = {eps: mean_over_seeds(values) for eps, values in results.items()}
    add_to_json(FILE, {"qdon24, paths": results})
    print("qdon24, paths", {eps: round(value["rmse"], 2) for eps, value in results.items()}, "dB", flush=True)


if __name__ == "__main__":
    tasks = dict(spectral=spectral, links=deeponet_links, paths=deeponet_paths)
    if set(sys.argv[1:]) - set(tasks):
        sys.exit(__doc__)
    for task in sys.argv[1:] or tasks:
        tasks[task]()
