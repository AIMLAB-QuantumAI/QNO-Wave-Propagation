"""usage: python -m qno.fiber.evaluate models | solver

models   field error of the trained models and their power in the neighboring slots
solver   error and run time of the solver with a few long steps (idle GPU)
"""
import sys
import time

import numpy as np
import torch

from qno.fiber.data import error_per_power, load_windows, to_field
from qno.fiber.link import error_db, few_steps, neighbor_share, share_below
from qno.fiber.make_windows import FILE, TEST_POWERS
from qno.fiber.models import MODELS, build, load, run_names
from qno.folders import RESULTS, WEIGHTS, choose_device, write_json

HIGHEST = TEST_POWERS.max()


def models():
    torch.backends.cudnn.allow_tf32 = False  # too coarse at -50 dB
    device, results = choose_device(), {}
    for fiber in ("dispersion", "kerr"):
        inputs, target, power = load_windows("test", fiber)
        truth = to_field(target)
        high = power == HIGHEST
        true_share = neighbor_share(truth[high]).mean()
        if fiber == "kerr":
            results["true_neighbor_share"] = {f"{p:+.0f}": 100 * float(neighbor_share(truth[power == p]).mean())
                                              for p in np.unique(power)}
            below = {f"{p:+.0f}": 100 * share_below(truth[power == p], 32.0) for p in (8, 10, 12, 14)}
            results["share_of_the_slots_below_32_GHz"] = below
            print(f"power in the neighboring slots at {HIGHEST} dBm: {100 * true_share:.2f} %, below 32 GHz: {below}")
        for name, model in MODELS.items():
            runs = [run for run in run_names(name, fiber) if (WEIGHTS / "fiber" / f"{run}.pt").exists()] \
                if fiber in model["rates"] else []
            tests = []
            for run in runs:
                net = load(run, device)
                with torch.no_grad():
                    output = torch.cat([net(x.to(device)) for x in torch.as_tensor(inputs).split(200)])
                prediction = to_field(output.cpu().numpy())
                tests.append(dict(error=error_db(prediction, truth),
                                  per_power=error_per_power(prediction, truth, power),
                                  slots=100 * float(neighbor_share(prediction[high]).mean() / true_share)))
            if not tests:
                continue
            entry = dict(label=model["label"], error=float(np.mean([t["error"] for t in tests])),
                         error_of_seeds=[t["error"] for t in tests],
                         error_per_power={p: float(np.mean([t["per_power"][p] for t in tests]))
                                          for p in tests[0]["per_power"]})
            if fiber == "kerr":
                entry["predicted_neighbor_power"] = float(np.mean([t["slots"] for t in tests]))
            results.setdefault(fiber, {})[name] = entry
            slots = f", {entry['predicted_neighbor_power']:.0f} % of the power in the slots" if fiber == "kerr" else ""
            print(f"{fiber}, {model['label']}: {entry['error']:.1f} dB{slots}", flush=True)
    write_json(RESULTS / "fiber" / "evaluation.json", results)


def solver(steps=8):
    arrays = np.load(FILE)
    launched, power = torch.as_tensor(arrays["test_launched"]), arrays["test_power_dbm"].astype(float)
    watts = torch.as_tensor(10 ** (power / 10) * 1e-3)
    truth = arrays["test_received"].astype(np.complex128)
    prediction = few_steps(launched.to(torch.complex128), watts, steps).numpy()
    results = dict(steps=steps, error=error_db(prediction, truth),
                   error_per_power=error_per_power(prediction, truth, power))

    fields, watts = launched[-1000:].cuda(), watts[-1000:].float().cuda()
    net, inputs = build("fno").cuda().eval(), torch.randn(1000, launched.shape[1], 3, device="cuda")

    def median_time(function, repetitions=5):
        function()
        values = []
        for _ in range(repetitions):
            torch.cuda.synchronize()
            start = time.perf_counter()
            function()
            torch.cuda.synchronize()
            values.append(time.perf_counter() - start)
        return 1e6 * float(np.median(values)) / 1000

    with torch.no_grad():
        results["microseconds_per_window"] = dict(solver=median_time(lambda: few_steps(fields, watts, steps)),
                                                  fno=median_time(lambda: net(inputs)))
    write_json(RESULTS / "fiber" / "solver.json", results)
    print(f"{steps} steps: {results['error']:.1f} dB, times per window (us): {results['microseconds_per_window']}")


if __name__ == "__main__":
    tasks = dict(models=models, solver=solver)
    if len(sys.argv) != 2 or sys.argv[1] not in tasks:
        sys.exit(__doc__)
    tasks[sys.argv[1]]()
