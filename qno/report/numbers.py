"""All results that are not in the main table.

usage: python -m qno.report.numbers [TOPIC ...]
topics: links (needs links.npz) cost variants circuits sites grids reading processor fiber
"""
import sys

import numpy as np

from qno.folders import RESULTS, read_json
from qno.models.catalog import LINK_MODELS, PATH_MODELS, run_names
from qno.terrain.setting import SERVICE_LIMIT, free_space_loss, served

TERRAIN, FIBER = RESULTS / "terrain", RESULTS / "fiber"
DATA_PATHS, PATHS_PER_SITE = 8360, 360  # training + validation, survey of one site


def label(name):
    return dict(itu="ITU-R", deygout_corrected="Deygout, corrected").get(name) \
        or (PATH_MODELS.get(name) or LINK_MODELS[name])["label"]


def seeds(name, key):
    return [read_json(TERRAIN / "runs" / f"{run}.json")[key] for run in run_names(name)]


def spread(values):
    if np.mean(values) > 100:
        return f"{np.mean(values):.0e} dB (diverges)"
    return f"{np.mean(values):.2f} +- {np.std(values):.2f} dB"


def links():
    from qno.terrain.data import load_links
    from qno.terrain.setting import DISTANCE

    training = load_links("train")[1]
    _, power, _, receiver = load_links("test")
    loss = free_space_loss(DISTANCE[receiver]) - power
    print(f"  {len(training):,} training links and {len(power):,} test links")
    print(f"  {100 * np.mean(served(power, DISTANCE[receiver])):.0f} % of the test links are served, "
          f"{100 * np.mean(np.abs(loss - SERVICE_LIMIT) <= 10):.0f} % lie within 10 dB of the limit")
    print(f"  standard deviation of the received power over the test links {power.std():.1f} dB")


def cost():
    times, steps = read_json(TERRAIN / "times.json"), read_json(TERRAIN / "coarse_steps.json")
    reference, coarse = times["solver, steps of 15 m"], times["solver, steps of 120 m"]
    print(f"  solver: {reference:.2f} ms per path with steps of 15 m, {coarse:.3f} ms with steps of 120 m, FNO: "
          f"{1e3 * times['fno32']:.0f} us")
    print("  error of longer steps:", ", ".join(f"{step}: {error:.2f} dB" for step, error in steps.items()))
    data = DATA_PATHS * reference / 1e3
    training = 60 * read_json(TERRAIN / "runs" / f"{run_names('fno32')[0]}.json")["minutes"]
    for name, solver in (("steps of 15 m", reference), ("steps of 120 m", coarse)):
        paths = 1e3 * (data + training) / (solver - times["fno32"])
        print(f"  {data:.0f} s of data and {training / 60:.1f} min of training pay back after {paths:.2g} paths, or "
              f"{paths / PATHS_PER_SITE:.0f} sites, against {name}")
    above = read_json(TERRAIN / "modes.json")["periodic"]
    print("  variance of the received power above some modes:",
          ", ".join(f"{k}: {v:.1f} %" for k, v in above.items()))


def variants():
    groups = {"what the pointwise path adds":
              ("qfn", "qfnpw", "qfnorth", "qfngain", "qfnpad", "qfnbias", "cvq0", "cvq"),
              "what the circuits add": ("ph16probn", "ph16none", "ph32probn", "cvq", "cvqnone"),
              "readings of the PH-QFNO": ("ph16probn", "ph16amp", "ph16prob"),
              "fewer training paths, the same number of steps": ("cvq", "cvqhalf200", "cvqquarter400"),
              "all ground heights as input": ("pqdon96",)}
    for title, names in groups.items():
        print(f"  {title}")
        for name in names:
            validation, test = seeds(name, "validation_rmse"), seeds(name, "test_rmse")
            print(f"    {label(name)}: {spread(test)}, validation {spread(validation)}, "
                  f"{seeds(name, 'parameters')[0]:,} parameters")
    print("  shapes of the small FNO, validation error of one seed")
    for name in ("fno16", "fno22k68", "fno32k32"):
        record = read_json(TERRAIN / "runs" / f"{run_names(name)[0]}.json")
        print(f"    {label(name)}: {record['validation_rmse']:.2f} dB")


def circuits():
    sizes = read_json(TERRAIN / "size_choice.json")
    for name in ("tfq600", "tfq240", "tfq120"):
        tests = [read_json(TERRAIN / "gate_errors" / f"{run}.json") for run in run_names(name)]
        print(f"  {label(name)}, {seeds(name, 'parameters')[0]:,} parameters")
        for p in tests[0]:
            kept = f", signal kept {np.mean([t[p]['signal_kept'] for t in tests]):.2f}" if float(p) else ""
            cells = [f"{runs}: {np.mean([t[p][runs]['rmse'] for t in tests]):.2f}" for runs in tests[0][p]
                     if runs != "signal_kept"]
            correct = np.mean([t[p]["1000"]["correct"] for t in tests])
            print(f"    error {p:>6} per CNOT gate{kept}, RMSE for some runs (dB): {', '.join(cells)}, "
                  f"{correct:.1f} % correct with 1000 runs")
        print("    validation links, 1000 runs:", ", ".join(f"{p}: {v:.2f} dB" for p, v in sizes[name].items()))
    print("  choice of the learning rate and of the first encoding scale, validation error of one seed")
    for r in read_json(TERRAIN / "circuit_first_runs.json"):
        print(f"    TF-QuanONet, rate {r['learning_rate']:g}, scale {r['scale']:g}, {r['branch_layers']} branch and "
              f"{r['trunk_layers']} trunk layers: {r['validation_rmse']:.2f} dB")
    records = [read_json(file) for file in (TERRAIN / "runs").glob("qon600scale*.json")]
    for r in sorted(records, key=lambda r: (r["learning_rate"], r["settings"]["scale"])):
        rate, scale = r["learning_rate"], r["settings"]["scale"]
        print(f"    QuanONet, rate {rate:g}, scale {scale:g}: {r['validation_rmse']:.2f} dB")


def sites():
    area = read_json(TERRAIN / "served_area.json")
    print(f"  the best site serves {area['mean_of_best_site']:.0f} % of its area, a random one "
          f"{area['area_lost_by_a_random_site']:.0f} % less than the best one")
    for name, file in (("itu", "itu"), ("deygout_corrected", "deygout_corrected"), ("cvq", run_names("cvq")[0])):
        test = read_json(TERRAIN / "whole_paths" / f"{file}.json")
        print(f"  {label(name)}: {100 - test['map']['correct']:.1f} % wrong decisions on the map")
    print("  differences between two models with 95 % intervals over the regions, in points")
    for pair, d in read_json(TERRAIN / "site_intervals.json").items():
        digits = 2 if pair.endswith("area_lost") else 1
        print(f"    {pair}: {d['first']:.{digits}f} - {d['second']:.{digits}f} = {d['difference']:+.{digits}f} "
              f"[{d['low']:+.{digits}f}, {d['high']:+.{digits}f}]")


def grids():
    print("  RMSE (dB) at the spacing in meters, r = ground heights interpolated to the 15 m grid")
    for name, errors in read_json(TERRAIN / "grids.json").items():
        print(f"    {label(name)}: " + ", ".join(f"{grid}: {error:.2f}" for grid, error in errors.items()))


def reading():
    names = {"qdon24, links": "quantum DeepONet, one receiver", "qdon24, paths": "quantum DeepONet, whole paths"}
    for name, errors in read_json(TERRAIN / "reading_errors.json").items():
        cells = [f"{100 * float(eps):g} %: {test['rmse']:.2f} dB" for eps, test in errors.items()]
        print(f"  {names.get(name) or label(name)}, reading error of a layer " + ", ".join(cells))
    for name, test in read_json(TERRAIN / "homodyne.json").items():
        print(f"  CV-QFNO, homodyne samples per branch ({name}): {test['rmse']:.2f} dB, {test['samples_per_path']:.2g} "
              "samples per path")


def processor():
    folder = RESULTS / "hardware"
    r, placement = read_json(folder / "evaluation.json"), read_json(folder / "placement.json")
    print(f"  {placement['cz_gates']} two-qubit gates on qubits {placement['qubits']}, "
          f"signal kept {r['signal_kept']:.2f}, {r['seconds_per_link']:.1f} s per link")
    for name, test in r["models"].items():
        low, high = test["correct_interval"]
        print(f"  {name if name in ('processor', 'circuit without errors') else label(name)}: {test['rmse']:.2f} dB, "
              f"{test['correct']:.1f} % correct [{low:.0f}, {high:.0f}], {test['near_limit']:.1f} % near the limit")
    print("  fewer runs per link:", ", ".join(f"{runs}: {test['rmse']:.2f} dB and {test['correct']:.1f} %"
                                              for runs, test in r["fewer_runs"].items()))
    for name, test in r["other_models"].items():
        print(f"  {label(name)} on the same links: {test['rmse']:.2f} dB, {test['correct']:.1f} % correct")
    print("  simulation with an error of 3e-3 per CNOT gate")
    simulated = read_json(TERRAIN / "gate_errors_processor.json")
    for name in ("tfq240", "tfq120"):
        cells = [f"{runs} runs {np.mean([simulated[run][runs]['rmse'] for run in run_names(name)]):.2f} dB"
                 for runs in ("1000", "4000")]
        print(f"    {label(name)}: {', '.join(cells)}")


def fiber():
    r, solver = read_json(FIBER / "evaluation.json"), read_json(FIBER / "solver.json")
    for fiber_name in ("dispersion", "kerr"):
        print(f"  {fiber_name}")
        for model in r[fiber_name].values():
            errors = model["error_of_seeds"]
            slots = model.get("predicted_neighbor_power")
            print(f"    {model['label']}: {model['error']:.1f} dB, seeds {min(errors):.1f} to {max(errors):.1f} dB"
                  + (f", {slots:.0f} % of the power in the neighboring slots at 14 dBm" if slots else ""))
    unet = [read_json(FIBER / "runs" / f"unet_kerr_lr1e-3_s{seed}.json")["test_db"] for seed in range(3)]
    print(f"    U-Net: {np.mean(unet):.1f} dB (from its training record)")
    errors = {name: r["kerr"][name]["error_per_power"] for name in ("qfn", "fno128", "fno80")}
    for text, first in (("QFN", "qfn"), ("FNO with 80 modes", "fno80")):
        print(f"  Kerr, error of the {text} minus error of the FNO with 128 modes:",
              ", ".join(f"{p} dBm {errors[first][p] - errors['fno128'][p]:+.1f} dB" for p in errors[first]))
    print("  power in the neighboring slots:",
          ", ".join(f"{p} dBm {v:.2f} %" for p, v in r["true_neighbor_share"].items()))
    print("  part of it below 32 GHz:",
          ", ".join(f"{p} dBm {v:.1f} %" for p, v in r["share_of_the_slots_below_32_GHz"].items()))
    times = solver["microseconds_per_window"]
    print(f"  solver with {solver['steps']} steps: {solver['error']:.1f} dB, {times['solver']:.1f} us per window, FNO "
          f"{times['fno']:.0f} us")


if __name__ == "__main__":
    topics = dict(links=links, cost=cost, variants=variants, circuits=circuits, sites=sites, grids=grids,
                  reading=reading, processor=processor, fiber=fiber)
    chosen = sys.argv[1:] or list(topics)
    if any(name not in topics for name in chosen):
        sys.exit(__doc__)
    for name in chosen:
        print(name)
        topics[name]()
