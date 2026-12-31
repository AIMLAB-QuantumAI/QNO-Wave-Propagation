"""Results of the processor run from the stored counts.

The Z values are averaged over all runs of a link.  A scale and an offset, fitted on the 200 validation links, undo the
loss of signal.
"""
import numpy as np
from scipy.stats import beta

from qno.evaluation.formulas import link_formulas
from qno.evaluation.measures import NEAR_LIMIT, link_measures
from qno.folders import RESULTS, WEIGHTS, choose_device, read_json, write_json
from qno.hardware.circuit import z_sum
from qno.hardware.jobs import RUN, TEST_LINKS, VALIDATION_LINKS, chosen_links, saved_jobs
from qno.models.catalog import LINK_MODELS, PATH_MODELS, TrainedModel, run_names
from qno.terrain.data import load_links, load_paths
from qno.terrain.inputs import path_inputs
from qno.terrain.setting import DISTANCE, POWER_FLOOR, SERVICE_LIMIT, free_space_loss, served

FOLDER = RESULTS / "hardware"
LINKS = TEST_LINKS + VALIDATION_LINKS
BLOCK = 200  # runs
OTHER_MODELS = ("mlp22", "mlp36", "tfq240", "unet17", "fno16", "cvq")


def read_counts(name):
    stored = np.load(FOLDER / "counts" / f"{name}.npz")
    counts = stored["counts"].astype(float)
    measured = np.stack([z_sum(c / c.sum(1, keepdims=True), f) for c, f in zip(counts, stored["flips"])])
    return stored["links"], stored["exact"], measured


def binomial_interval(successes, number):
    """Clopper-Pearson, 95 %, in percent."""
    low = beta.ppf(0.025, successes, number + 1 - successes)
    high = beta.ppf(0.975, successes + 1, number - successes)
    return [100 * float(low), 100 * float(high)]


def main():
    test, validation = chosen_links()
    inputs, test_power, path, receiver = load_links("test")
    power = np.concatenate([test_power[test], load_links("val")[1][validation]]).astype(float)
    truth, distance = power[:TEST_LINKS], DISTANCE[receiver[test]]
    decided = served(truth, distance)
    near = np.abs(free_space_loss(distance) - truth - SERVICE_LIMIT) <= NEAR_LIMIT
    results = {}

    # signal of every job
    measured, exact, blocks, seconds = np.empty(LINKS), np.empty(LINKS), {}, 0.0
    results["signal_of_jobs"] = {}
    for job in saved_jobs():
        links, ideal, z = read_counts(job["name"])
        slope, offset = np.polyfit(ideal, z.mean(0), 1)
        results["signal_of_jobs"][job["name"]] = dict(kept=slope, offset=offset)
        if not job["pulse_pairs"]:
            continue  # pilot without pulse pairs
        seconds += job["charged_seconds"]
        measured[links], exact[links] = z.mean(0), ideal
        for k, link in enumerate(links):
            blocks[link] = z[:, k].reshape(-1, BLOCK // job["runs_per_twirl"]).mean(1)
    results["signal_kept"] = float(np.polyfit(exact, measured, 1)[0])
    results["correlation"] = float(np.corrcoef(exact, measured)[0, 1])
    results["seconds_per_link"] = seconds / LINKS
    print(f"signal kept {results['signal_kept']:.3f}, correlation {results['correlation']:.4f}, "
          f"{results['seconds_per_link']:.2f} s of processor time per link")

    def refitted(z):
        return np.polyval(np.polyfit(z[TEST_LINKS:], power[TEST_LINKS:], 1), z[:TEST_LINKS])

    # accuracy
    formulas = link_formulas("test", test)
    predictions = {"processor": refitted(measured), "circuit without errors": TrainedModel(RUN).power(inputs[test]),
                   "itu": formulas["itu"], "deygout_corrected": formulas["deygout_corrected"]}
    results["models"], errors, correct = {}, {}, {}
    for name, prediction in predictions.items():
        prediction = np.maximum(np.asarray(prediction, float), POWER_FLOOR)
        errors[name], correct[name] = prediction - truth, served(prediction, distance) == decided
        total, at_limit = int(correct[name].sum()), int(correct[name][near].sum())
        results["models"][name] = {**link_measures(prediction, truth, distance),
                                   "correct_interval": binomial_interval(total, TEST_LINKS),
                                   "near_limit_interval": binomial_interval(at_limit, int(near.sum()))}
        r = results["models"][name]
        print(f"{name}: {r['rmse']:.2f} dB, {r['correct']:.1f} % correct "
              f"[{r['correct_interval'][0]:.1f}, {r['correct_interval'][1]:.1f}], {r['near_limit']:.1f} % of the "
              f"{near.sum()} links near the limit "
              f"[{r['near_limit_interval'][0]:.1f}, {r['near_limit_interval'][1]:.1f}]")

    # leads over the formulas, bootstrap over the links
    resampled = np.random.default_rng(0).integers(0, TEST_LINKS, (10000, TEST_LINKS))
    results["leads"] = {}
    for name in ("itu", "deygout_corrected"):
        points = 100 * (correct["processor"][resampled].mean(1) - correct[name][resampled].mean(1))
        decibels = np.sqrt((errors[name][resampled] ** 2).mean(1))
        decibels = decibels - np.sqrt((errors["processor"][resampled] ** 2).mean(1))
        results["leads"][name] = dict(correct=np.percentile(points, [2.5, 97.5]).tolist(),
                                      rmse=np.percentile(decibels, [2.5, 97.5]).tolist())
        print(f"lead over {name}, 95 % intervals: {results['leads'][name]}")

    # fewer runs per link, random blocks
    block = np.stack([blocks[link] for link in range(LINKS)], 1)
    results["fewer_runs"] = {}
    for number in (1, 2, 5, 10, 20):
        rng, values = np.random.default_rng(1), []
        for _ in range(1000 if number < len(block) else 1):
            drawn = np.argsort(rng.random(block.shape), 0)[:number]
            prediction = refitted(np.take_along_axis(block, drawn, 0).mean(0))
            values.append(link_measures(prediction, truth, distance))
        mean = {key: float(np.mean([v[key] for v in values])) for key in values[0]}
        results["fewer_runs"][str(BLOCK * number)] = mean
        print(f"{BLOCK * number} runs: {mean['rmse']:.2f} dB, {mean['correct']:.1f} % correct")

    # other models on the same links
    earlier = read_json(FOLDER / "evaluation.json")["other_models"] if (FOLDER / "evaluation.json").exists() else {}
    results["other_models"], paths, device = {}, load_paths("test"), choose_device()
    for name in OTHER_MODELS:
        values = []
        if not all((WEIGHTS / "terrain" / f"{run}.pt").exists() for run in run_names(name)):
            print(f"{name}: no stored weights")
            results["other_models"].update({name: earlier[name]} if name in earlier else {})
            continue
        for run in run_names(name):
            model = TrainedModel(run, device)
            if name in PATH_MODELS:
                prediction = model.power(path_inputs(paths.height, paths.antenna))[path[test], receiver[test]]
            else:
                prediction = model.power(inputs[test])
            values.append(link_measures(prediction, truth, distance))
        mean = {key: float(np.mean([v[key] for v in values])) for key in values[0]}
        results["other_models"][name] = mean
        label = (PATH_MODELS.get(name) or LINK_MODELS[name])["label"]
        print(f"{label}: {mean['rmse']:.2f} dB, {mean['correct']:.1f} % correct, {mean['near_limit']:.1f} % near the "
              "limit")
    write_json(FOLDER / "evaluation.json", results)


if __name__ == "__main__":
    main()
