"""Single links: (a) one test link, (b) predicted against true power, (c) runs per link, (d) gate errors."""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from qno.evaluation.gate_errors import calibration_links, measure, outcome_probabilities
from qno.folders import RESULTS, ROOT, read_json
from qno.models.catalog import run_names
from qno.report.style import (BLUE, ERROR_BARS, GRAY, GROUND, GROUND_LINE, LIGHT_GRAY, NAVY, ORANGE, SKY, Page)
from qno.terrain.data import load_links, load_paths
from qno.terrain.inputs import CLEARANCE_SCALE, SECTIONS
from qno.terrain.setting import DISTANCE, EARTH_RADIUS, POWER_FLOOR, RECEIVER_HEIGHT

LINK = 14323  # panel (a)
CIRCUITS = [("tfq600", "600 CNOT gates", NAVY, "o"), ("tfq240", "240 CNOT gates", BLUE, "s"),
            ("tfq120", "120 CNOT gates", SKY, "D")]
RUNS, ERRORS = (100, 300, 1000, 3000, 10000), (1e-4, 3e-4, 1e-3, 3e-3)
OTHERS = [("ITU-R", ["itu"], LIGHT_GRAY, (0, (1, 1))), ("Deygout", ["deygout_corrected"], GRAY, (0, (4, 1, 1, 1))),
          ("Fully connected network", run_names("mlp36"), ORANGE, (0, (4, 2)))]
LINE_OF_SIGHT = dict(color="black", lw=0.8, ls=(0, (4, 2)))


def draw_link(page):
    inputs, power, path, receiver = (values[LINK] for values in load_links("test"))
    paths = load_paths("test")
    x = DISTANCE[:receiver + 1]
    bulge = x * (x[-1] - x) / (2 * EARTH_RADIUS)  # earth curvature
    ground, antenna = paths.height[path][:receiver + 1].astype(float) + bulge, float(paths.antenna[path])
    x = x / 1e3
    profile, values = page.panel(0.58, 1.16, 1.80, 0.74, "a"), page.panel(0.58, 0.42, 1.80, 0.62)
    bottom = ground.min() - 5
    profile.fill_between(x, ground, bottom, color=GROUND, lw=0)
    profile.plot(x, ground, color=GROUND_LINE, lw=0.7)
    ends = ground[0] + antenna, ground[-1] + RECEIVER_HEIGHT
    profile.plot([0, 0], [ground[0], ends[0]], color="black", lw=1.4)
    profile.plot([x[-1], x[-1]], [ground[-1], ends[1]], color="black", lw=1.4)
    profile.plot([0, x[-1]], ends, **LINE_OF_SIGHT)
    profile.set_ylabel("Height (m)", labelpad=2)
    profile.set_xticklabels([])
    profile.set_ylim(bottom, None)

    edges = np.linspace(0, x[-1], SECTIONS + 1)
    values.bar((edges[1:] + edges[:-1]) / 2, CLEARANCE_SCALE * inputs[:SECTIONS], width=0.82 * edges[1], color=GRAY)
    values.axhline(0, color="black", lw=0.6)
    values.set_ylabel("Diffraction\nparameter", labelpad=2)
    values.set_xlabel("Distance (km)", labelpad=1.5)
    values.set(ylim=(-3.3, 3.3), yticks=[-3, 0, 3])
    for axes in (profile, values):
        axes.set_xticks(range(0, int(x[-1]) + 1, 2))
        axes.yaxis.set_label_coords(-0.17, 0.5)
        axes.set_xlim(-0.02 * x[-1], 1.02 * x[-1])
    print(f"link in (a): test path {path}, receiver {receiver}, {power:.1f} dB")


def draw_scatter(page):
    (x, y, _, _), (x_val, y_val, _, _) = load_links("test"), load_links("val")
    chosen, rng = calibration_links(len(y_val)), np.random.default_rng(4)
    q_val, q = outcome_probabilities(run_names("tfq240")[0], 1e-3, x_val[chosen], x)
    line = np.polyfit(measure(q_val, 1000, rng), y_val[chosen], 1)
    predicted = np.maximum(np.polyval(line, measure(q, 1000, rng)), POWER_FLOOR)
    axes = page.panel(2.88, 0.42, 1.12, 1.48, "b")
    count, columns, rows = np.histogram2d(y, predicted, bins=60, range=[[-50, 10], [-50, 10]])
    colors = LinearSegmentedColormap.from_list("count", ["#DCE7F5", "#3F6FB5", "#14284D"])
    axes.pcolormesh(columns, rows, np.log10(np.where(count > 0, count, np.nan)).T, cmap=colors, vmin=0, vmax=2.4,
                    rasterized=True, linewidth=0)
    axes.plot([-50, 10], [-50, 10], color="black", lw=0.6)
    axes.set(xlim=(-50, 10), ylim=(-50, 10), xticks=[-50, -30, -10, 10], yticks=[-50, -30, -10, 10])
    axes.set_xlabel("True power (dB)", labelpad=1.5)
    axes.set_ylabel("Predicted power (dB)", labelpad=1)
    print(f"panel (b): RMSE {np.sqrt(np.mean((predicted - y) ** 2)):.2f} dB")


def draw_errors(page):
    folder = RESULTS / "terrain"
    panels = page.panel(4.44, 0.42, 1.08, 1.48, "c"), page.panel(5.94, 0.42, 1.08, 1.48, "d")
    for name, _, color, marker in CIRCUITS:
        tests = [read_json(folder / "gate_errors" / f"{run}.json") for run in run_names(name)]
        for axes, x, keys in ((panels[0], RUNS, [("0", str(runs)) for runs in RUNS]),
                              (panels[1], ERRORS, [(f"{p:g}", "1000") for p in ERRORS])):
            rmse = np.array([[test[p][runs]["rmse"] for p, runs in keys] for test in tests])
            axes.errorbar(x, rmse.mean(0), yerr=rmse.std(0), color=color, marker=marker, ms=3, lw=1.1, capsize=2,
                          **ERROR_BARS)
    for axes, limits, label in zip(panels, ((2, 7), (2, 10)), ("Runs per link", "CNOT error probability")):
        axes.set(xscale="log", ylim=limits)
        axes.set_xlabel(label, labelpad=1.5)
        axes.set_ylabel("RMSE (dB)", labelpad=2)
        axes.minorticks_off()
        for _, files, color, style in OTHERS:
            value = np.mean([read_json(folder / "links" / f"{file}.json")["rmse"] for file in files])
            axes.axhline(value, color=color, lw=1.0, ls=style)
    panels[0].set_xticks([100, 1000, 10000])
    handles = [Line2D([], [], **LINE_OF_SIGHT)]
    handles += [Line2D([], [], color=color, marker=marker, ms=3, lw=1.1) for _, _, color, marker in CIRCUITS]
    handles += [Line2D([], [], color=color, lw=1.0, ls=style) for _, _, color, style in OTHERS]
    labels = ["Line of sight"] + [circuit[1] for circuit in CIRCUITS] + [other[0] for other in OTHERS]
    page.figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=7, frameon=False,
                       handlelength=1.6, handletextpad=0.4, columnspacing=0.8)


if __name__ == "__main__":
    sheet = Page(7.16, 2.32)
    draw_link(sheet)
    draw_scatter(sheet)
    draw_errors(sheet)
    sheet.save(ROOT / "figures" / "single_links")
