"""QuanONet circuits on the test links with finite runs and gate errors.

Gate errors shrink the measured sum.  A scale and an offset, fitted on 1000 validation links, correct for it.

usage: python -m qno.evaluation.gate_errors test | validation | processor
"""
import sys

import numpy as np

from qno.evaluation.measures import link_measures
from qno.folders import RESULTS, choose_device, write_json
from qno.models.catalog import TrainedModel, run_names
from qno.models.gate_errors import CircuitWithGateErrors, z_sum_of_outcomes
from qno.terrain.data import load_links
from qno.terrain.setting import DISTANCE

ERRORS = (0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
RUNS = (0, 100, 300, 1000, 3000, 10000)  # 0: exact expectation value
CALIBRATION_LINKS = 1000

S240, S600, S120 = run_names("tfq240"), run_names("tfq600"), run_names("tfq120")
GROUPS = [(S240[0], S600[0]), (S240[1], S600[1]), (S240[2], S600[2]), S120]  # same random numbers within a group


def calibration_links(count):
    return np.random.default_rng(1).choice(count, CALIBRATION_LINKS, replace=False)


def outcome_probabilities(run, p, *inputs):
    circuit = CircuitWithGateErrors(TrainedModel(run).net.circuit(0), p, choose_device())
    return [circuit.probabilities(x, batch=4096) for x in inputs]


def measure(probabilities, runs, rng):
    z = z_sum_of_outcomes(5)
    return rng.multinomial(runs, probabilities) @ z / runs if runs else probabilities @ z


def test():
    (x, y, _, receiver), (x_val, y_val, _, _) = load_links("test"), load_links("val")
    chosen = calibration_links(len(y_val))
    for group in GROUPS:
        rng = np.random.default_rng(3)
        for run in group:
            model, results = TrainedModel(run), {}
            for p in ERRORS:
                q_val, q = outcome_probabilities(run, p, x_val[chosen], x)
                for runs in RUNS:
                    z_val, z = measure(q_val, runs, rng), measure(q, runs, rng)
                    entry = results.setdefault(f"{p:g}", {})
                    if p:
                        line = np.polyfit(z_val, y_val[chosen], 1)
                        power = np.polyval(line, z)
                        if not runs:
                            entry["signal_kept"] = float(model.std / line[0])
                    else:
                        power = model.to_power(z + model.net.bias[0].item())
                    entry[str(runs or "exact")] = link_measures(power, y, DISTANCE[receiver])
            write_json(RESULTS / "terrain" / "gate_errors" / f"{run}.json", results)
            print(run, {p: round(entry["1000"]["rmse"], 2) for p, entry in results.items()}, "dB at 1000 runs",
                  flush=True)


def validation():
    x, y = load_links("val")[:2]
    chosen = calibration_links(len(y))
    others = np.random.default_rng(2).choice(np.setdiff1d(np.arange(len(y)), chosen), 5000, replace=False)
    results = {}
    for name in ("tfq600", "tfq240", "tfq120"):
        errors = {}
        for run in run_names(name):
            rng, model = np.random.default_rng(3), TrainedModel(run)
            for p in (0, 3e-4, 1e-3, 3e-3):
                z_fit, z = (measure(q, 1000, rng) for q in outcome_probabilities(run, p, x[chosen], x[others]))
                line = np.polyfit(z_fit, y[chosen], 1)
                if not p:
                    line = model.std, model.net.bias[0].item() * model.std + model.mean
                error = np.maximum(np.polyval(line, z), -50) - y[others]
                errors.setdefault(f"{p:g}", []).append(float(np.sqrt(np.mean(error ** 2))))
        results[name] = {p: float(np.mean(values)) for p, values in errors.items()}
        print(name, {p: round(value, 2) for p, value in results[name].items()}, flush=True)
    write_json(RESULTS / "terrain" / "size_choice.json", results)


def processor():
    (x, y, _, receiver), (x_val, y_val, _, _) = load_links("test"), load_links("val")
    chosen, results = calibration_links(len(y_val)), {}
    for run in S240 + S120:
        rng = np.random.default_rng(3)
        q, q_val = outcome_probabilities(run, 3e-3, x, x_val[chosen])  # closest to ibm_boston
        for runs in (1000, 4000):
            z, z_val = measure(q, runs, rng), measure(q_val, runs, rng)
            power = np.polyval(np.polyfit(z_val, y_val[chosen].astype(float), 1), z)
            results.setdefault(run, {})[str(runs)] = link_measures(power, y, DISTANCE[receiver])
        print(run, {runs: round(entry["rmse"], 2) for runs, entry in results[run].items()}, flush=True)
    write_json(RESULTS / "terrain" / "gate_errors_processor.json", results)


if __name__ == "__main__":
    tasks = dict(test=test, validation=validation, processor=processor)
    if len(sys.argv) != 2 or sys.argv[1] not in tasks:
        sys.exit(__doc__)
    tasks[sys.argv[1]]()
