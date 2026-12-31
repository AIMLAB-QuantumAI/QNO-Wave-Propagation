"""Whole-path models and formulas on the test paths, sites, and map, and at the test links."""
import sys

from qno.evaluation.formulas import link_formulas, path_formulas
from qno.evaluation.measures import WholePathTest, link_measures
from qno.folders import RESULTS, choose_device, write_json
from qno.models.catalog import TrainedModel, run_names
from qno.terrain.data import load_links
from qno.terrain.inputs import path_inputs
from qno.terrain.setting import DISTANCE

TABLE = ["qfn", "ph16probn", "cvq", "fno32", "fno16", "unet34", "unet17"]


def main(names):
    test, device = WholePathTest(), choose_device()
    _, power, path, receiver = load_links("test")
    distance = DISTANCE[receiver]

    def save_links(name, prediction):
        write_json(RESULTS / "terrain" / "links" / f"{name}.json", link_measures(prediction, power, distance))

    if not names:
        test.save_truth()
        for name, formula in path_formulas().items():
            test.save(name, test.measure({part: formula(paths) for part, paths in test.parts.items()}))
        for name, prediction in link_formulas().items():
            save_links(name, prediction)
    for run in (run for name in names or TABLE for run in run_names(name)):
        model = TrainedModel(run, device)
        prediction = {part: model.power(path_inputs(paths.height, paths.antenna)) for part, paths in test.parts.items()}
        test.save(run, test.measure(prediction))
        save_links(run, prediction["paths"][path, receiver])


if __name__ == "__main__":
    main(sys.argv[1:])
