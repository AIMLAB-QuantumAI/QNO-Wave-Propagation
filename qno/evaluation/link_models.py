"""Single-link models on the test links, all of them or the ones named as arguments."""
import sys

from qno.evaluation.measures import link_measures
from qno.folders import RESULTS, choose_device, write_json
from qno.models.catalog import LINK_MODELS, TrainedModel, run_names
from qno.terrain.data import load_links
from qno.terrain.setting import DISTANCE


def main(names):
    inputs, power, _, receiver = load_links("test")
    device = choose_device()
    for run in (run for name in names or LINK_MODELS for run in run_names(name)):
        result = link_measures(TrainedModel(run, device).power(inputs), power, DISTANCE[receiver])
        write_json(RESULTS / "terrain" / "links" / f"{run}.json", result)
        print(f"{run}: {result['rmse']:.2f} dB, {result['correct']:.1f} % correct, "
              f"{result['near_limit']:.1f} % near the limit", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
