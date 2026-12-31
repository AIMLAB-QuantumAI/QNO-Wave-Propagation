#!/usr/bin/env bash
# the figures need data/terrain and the weights of cvq
set -e
cd "$(dirname "$0")/.."

python -m qno.report.main_table
python -m qno.report.resources
python -m qno.report.numbers
python -m qno.report.figure_paths
python -m qno.report.figure_links
