#!/usr/bin/env bash
# usage: scripts/reproduce_data.sh [WORKERS]
set -e
cd "$(dirname "$0")/.."
workers=${1:-8}

python -m qno.terrain.tiles
python -m qno.terrain.make_paths --workers "$workers"
python -m qno.terrain.make_links
python -m qno.terrain.make_sites map --workers "$workers"
python -m qno.terrain.make_sites sites --workers "$workers"
python -m qno.fiber.make_windows
