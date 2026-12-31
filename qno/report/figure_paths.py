"""Whole paths: (a) ground around a site, (b) served area, (c) and (d) wrong decisions of ITU-R and CV-QFNO, (e) one
path, (f) RMSE, (g) choice of the best site.
"""
import numpy as np
from matplotlib.colors import LightSource, LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from qno.evaluation.formulas import power_from
from qno.folders import RESULTS, ROOT, read_json
from qno.models.catalog import TrainedModel, run_names
from qno.report.style import (BLUE, BROWN, DARK, ERROR_BARS, GRAY, GROUND, GROUND_LINE, LIGHT_GRAY, ORANGE, PURPLE,
                              ROSE, TEAL, Page)
from qno.terrain.data import FOLDER, load_map
from qno.terrain.inputs import path_inputs
from qno.terrain.setting import DISTANCE, FIRST_RECEIVER, SPACING, served

EAST = 90  # panel (e), degrees from north
SERVED, NOT_SERVED, MISSED, FALSE_ALARM = "#C9DBEE", "#EFEFEF", "#B3261E", "#262626"
ERRORS = "_1000runs_p0.001"
BARS = [("ITU-R", ["itu"], LIGHT_GRAY, 1), ("Deygout", ["deygout_corrected"], GRAY, 1),
        ("QFN", run_names("qfn"), PURPLE, 1), ("PH-QFNO", run_names("ph16probn"), ROSE, 1),
        ("CV-QFNO", run_names("cvq"), TEAL, 1), ("TF-QuanONet", [r + ERRORS for r in run_names("tfq240")], BLUE, 1),
        ("Small FNO", run_names("fno16"), ORANGE, 0.55), ("FNO", run_names("fno32"), ORANGE, 1),
        ("Small U-Net", run_names("unet17"), BROWN, 0.55), ("U-Net", run_names("unet34"), BROWN, 1)]


def draw_maps(page, paths, predictions):
    arrays = np.load(FOLDER / "map.npz")
    offset, side, bottom = arrays["offset"] / 1e3, 1.46, 2.21
    panels = [page.panel(left, bottom, side, side, name) for left, name in zip((0.46, 2.56, 4.11, 5.66), "abcd")]

    extent = [offset[0], offset[-1], offset[0], offset[-1]]
    heights = LinearSegmentedColormap.from_list("heights", ["#F6F1E7", "#D9C7A3", "#A98C5B", "#6B5330"])
    image = panels[0].imshow(arrays["ground"], origin="lower", extent=extent, cmap=heights)
    shade = LightSource(315, 40).hillshade(arrays["ground"], vert_exag=6, dx=60, dy=60)
    panels[0].imshow(shade, origin="lower", extent=extent, cmap="gray", alpha=0.22)
    bar = page.figure.colorbar(image, cax=page.panel(0.46 + side + 0.05, bottom, 0.07, side))
    bar.set_label("Ground height (m)", labelpad=1)
    bar.outline.set_linewidth(0.5)
    bar.ax.tick_params(length=2, pad=1.5)

    radius = np.append(DISTANCE, DISTANCE[-1] + SPACING) / 1e3
    angle = np.radians(np.arange(361) - 0.5)
    east, north = np.outer(np.sin(angle), radius), np.outer(np.cos(angle), radius)
    panels[0].plot([0, radius[-1]], [0, 0], color="black", lw=0.9, ls=(0, (4, 2)))
    truth = served(paths.power)
    for axes, name in zip(panels[1:], (None, "itu", "cvq")):
        guess = truth if name is None else served(predictions[name])
        kind = np.where(truth, np.where(guess, 0, 2), np.where(guess, 3, 1))
        kind[:, :FIRST_RECEIVER] = 0
        axes.pcolormesh(east, north, kind, cmap=ListedColormap([SERVED, NOT_SERVED, MISSED, FALSE_ALARM]), vmin=-0.5,
                        vmax=3.5, rasterized=True, shading="flat", linewidth=0)
        if name:
            print(f"{name}: {100 * np.mean(kind[:, FIRST_RECEIVER:] >= 2):.1f} % wrong decisions on the map")
    for axes in panels:
        axes.plot(0, 0, marker="^", color="black", ms=4.5, mec="white", mew=0.5)
        axes.set(aspect="equal", xlim=(-15.8, 15.8), ylim=(-15.8, 15.8), xticks=[-10, 0, 10], yticks=[-10, 0, 10])
        axes.set_xlabel("East (km)", labelpad=1.5)
        axes.spines[:].set_visible(True)
        if axes is not panels[0]:
            axes.set_yticklabels([])
    panels[0].set_ylabel("North (km)", labelpad=0)
    handles = [Line2D([], [], marker="^", color="black", ls="", ms=4.5),
               Line2D([], [], color="black", lw=0.9, ls=(0, (4, 2)))]
    handles += [Patch(color=color) for color in (SERVED, NOT_SERVED, MISSED, FALSE_ALARM)]
    page.figure.legend(handles, ["Base station", "Path of (e)", "Served", "Not served", "Served, predicted not served",
                                 "Not served, predicted served"],
                       loc="upper center", bbox_to_anchor=(0.5, 1.012), ncol=6, frameon=False, handlelength=1.5,
                       handletextpad=0.4, columnspacing=1.0)


def draw_path(page, paths, predictions):
    power, ground = page.panel(0.46, 0.80, 2.62, 0.78, "e"), page.panel(0.46, 0.33, 2.62, 0.40)
    x, far = DISTANCE / 1e3, slice(FIRST_RECEIVER, None)
    lines = [("PE solver", paths.power, DARK, 1.3), ("ITU-R formula", predictions["itu"], LIGHT_GRAY, 1.1),
             ("CV-QFNO", predictions["cvq"], TEAL, 1.1)]
    for _, values, color, width in lines:
        power.plot(x[far], values[EAST][far], color=color, lw=width)
    power.set_ylabel("Power (dB)", labelpad=2)
    power.set_xticklabels([])
    height = paths.height[EAST]
    ground.fill_between(x, height, height.min() - 6, color=GROUND, lw=0)
    ground.plot(x, height, color=GROUND_LINE, lw=0.7)
    ground.plot([0, 0], [height[0], height[0] + 30], color="black", lw=1.4)
    ground.set_ylim(height.min() - 6, None)
    ground.set_ylabel("Height (m)", labelpad=2)
    ground.set_xlabel("Distance (km)", labelpad=1.5)
    for axes in (power, ground):
        axes.yaxis.set_label_coords(-0.099, 0.5)
        axes.set(xlim=(-0.2, 15.4), xticks=range(0, 16, 3))
    page.figure.legend([Line2D([], [], color=color, lw=width) for _, _, color, width in lines],
                       [name for name, *_ in lines], loc="upper right",
                       bbox_to_anchor=(3.14 / page.width, 1.79 / page.height), ncol=3, frameon=False, handlelength=1.1,
                       handletextpad=0.35, columnspacing=0.7)


def draw_bars(page):
    results = {file: read_json(RESULTS / "terrain" / "whole_paths" / f"{file}.json") for _, files, *_ in BARS
               for file in files}
    for left, name, keys, label in ((3.56, "f", ("paths", "rmse"), "RMSE (dB)"),
                                    (5.60, "g", ("sites", "best"), "Best site found (%)")):
        axes = page.panel(left, 0.68, 1.52, 0.90, name)
        for i, (_, files, color, alpha) in enumerate(BARS):
            values = [results[file][keys[0]][keys[1]] for file in files]
            axes.bar(i, np.mean(values), width=0.7, color=color, alpha=alpha, capsize=2, error_kw=ERROR_BARS,
                     yerr=np.std(values) if len(values) > 1 else None)
        axes.set_xticks(np.arange(len(BARS)))
        axes.set_xticklabels([bar[0] for bar in BARS], rotation=48, ha="right", rotation_mode="anchor")
        axes.set_ylabel(label, labelpad=2)
    axes.set_ylim(0, 100)


if __name__ == "__main__":
    around = load_map()
    model = TrainedModel(run_names("cvq")[0])
    predicted = {"itu": power_from(around.itu), "cvq": model.power(path_inputs(around.height, around.antenna))}
    sheet = Page(7.16, 3.98)
    draw_maps(sheet, around, predicted)
    draw_path(sheet, around, predicted)
    draw_bars(sheet)
    sheet.save(ROOT / "figures" / "whole_paths")
