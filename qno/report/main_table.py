"""Main table, means over three seeds.  "finite runs" uses the runs per path given in the table."""
import csv

import numpy as np

from qno.folders import RESULTS, read_json
from qno.models.catalog import LINK_MODELS, PATH_MODELS, run_names
from qno.report.resources import terrain

FOLDER = RESULTS / "terrain"
COLUMNS = ("model", "parameters", "qubits", "two-qubit gates", "runs per path", "RMSE (dB)", "finite runs (dB)",
           "correct (%)", "best site (%)", "RMSE (dB)", "correct (%)", "near limit (%)")
QUANTUM = ("qfn", "ph16probn", "cvq", "qdon24", "qon600", "tfq600", "tfq240")
CLASSICAL = ("fno32", "fno16", "unet34", "unet17", "don20", "mlp36", "mlp22")
ERRORS = "_1000runs_p0.001"


def mean(files, *keys):
    values = []
    for file in files:
        value = read_json(FOLDER / file)
        for key in keys:
            value = value[key]
        values.append(value)
    return float(np.mean(values))


def finite_runs(name):
    if name == "cvq":
        return mean(["homodyne.json"], "filter, 10 dB, 25000 samples", "rmse")
    if name in ("qfn", "ph16probn"):
        return mean(["reading_errors.json"], name, "0.1", "rmse")
    if name == "qdon24":
        return mean(["reading_errors.json"], "qdon24, paths", "0.1", "rmse")
    return mean([f"whole_paths/{run}_1000runs.json" for run in run_names(name)], "paths", "rmse")


def accuracy(whole_paths, links, *link_keys):
    paths = [f"whole_paths/{name}.json" for name in whole_paths]
    links = [f"{name}.json" for name in links]
    return [mean(paths, "paths", "rmse"), None, mean(paths, "paths", "correct"), mean(paths, "sites", "best"),
            *(mean(links, *link_keys, key) for key in ("rmse", "correct", "near_limit"))]


def rows():  # None = empty cell
    for name, label in (("itu", "ITU-R P.526"), ("deygout_corrected", "Deygout, corrected")):
        yield [label, None, None, None, None] + accuracy([name], [f"links/{name}"])
    resources = terrain()
    for name in QUANTUM + CLASSICAL:
        runs = run_names(name)
        label = (PATH_MODELS.get(name) or LINK_MODELS[name])["label"]
        parameters = read_json(FOLDER / "runs" / f"{runs[0]}.json")["parameters"]
        used = resources.get(name, {})
        row = [label, parameters, used.get("qubits"), used.get("gates"), used.get("runs")]
        errors = accuracy(runs, [f"links/{run}" for run in runs])
        if name in QUANTUM:
            errors[1] = finite_runs(name)
        yield row + errors
        if name == "tfq240":
            errors = accuracy([run + ERRORS for run in runs], [f"gate_errors/{run}" for run in runs], "0.001", "1000")
            errors[1] = errors[0]
            yield ["same with gate errors", *row[1:]] + errors


def as_text(row):
    digits = (2, 2, 1, 0, 2, 1, 1)
    cells = [row[0]] + ["--" if value is None else f"{value:,}" for value in row[1:5]]
    return cells + ["--" if value is None else f"{value:.{n}f}" for value, n in zip(row[5:], digits)]


if __name__ == "__main__":
    table = list(rows())
    with open(FOLDER / "main_table.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["", "", "", "", "", *["whole path"] * 4, *["one receiver"] * 3])
        writer.writerow(COLUMNS)
        writer.writerows(as_text(row) for row in table)
    lines = [list(COLUMNS)] + [as_text(row) for row in table]
    widths = [max(len(line[i]) for line in lines) for i in range(len(COLUMNS))]
    for line in lines:
        print("  ".join(cell.ljust(w) if i == 0 else cell.rjust(w) for i, (cell, w) in enumerate(zip(line, widths))))
