#!/usr/bin/env bash
# needs the data and the weights of all models
set -e
cd "$(dirname "$0")/.."

python -m qno.evaluation.path_models
python -m qno.evaluation.link_models
python -m qno.evaluation.links_along_paths exact
python -m qno.evaluation.links_along_paths errors
python -m qno.evaluation.gate_errors test
python -m qno.evaluation.gate_errors validation
python -m qno.evaluation.gate_errors processor
python -m qno.evaluation.reading_errors
python -m qno.evaluation.homodyne filter 10 2.5e4 2.6e5
python -m qno.evaluation.site_intervals
python -m qno.evaluation.grids
python -m qno.evaluation.solver_cost steps
python -m qno.evaluation.solver_cost modes
python -m qno.fiber.evaluate models

# run times, only on an idle GPU
python -m qno.evaluation.solver_cost times
python -m qno.fiber.evaluate solver
