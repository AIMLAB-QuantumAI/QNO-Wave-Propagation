import csv
import json

import pytest

from qno.folders import RESULTS
from qno.report import main_table, numbers
from qno.report.resources import pyramid, quanonet, terrain, unary_fourier


def test_main_table():
    with open(RESULTS / "terrain" / "main_table.csv", newline="") as file:
        stored = list(csv.reader(file))[2:]
    assert [main_table.as_text(row) for row in main_table.rows()] == stored


def test_json_files():
    files = list(RESULTS.rglob("*.json"))
    assert len(files) > 400
    for file in files:
        json.loads(file.read_text())


@pytest.mark.parametrize("topic", ["cost", "variants", "circuits", "sites", "grids", "reading", "processor", "fiber"])
def test_numbers(topic, capsys):
    getattr(numbers, topic)()
    assert "nan" not in capsys.readouterr().out


def test_gate_counts():
    assert (pyramid(4, 4), pyramid(4, 2), pyramid(2, 4)) == (6, 5, 5)
    # 7 gates load 8 numbers, 4 per Fourier transform, 1 per mode
    assert unary_fourier(2, 4, 2, layers=1)["gates"] == 7 + 2 * 4 + 2 * 1
    assert quanonet(60, 1, 1000)["gates"] == 600


def test_runs():
    runs = {name: value["runs"] for name, value in terrain().items()}
    assert runs["tfq240"] == 1024 * 1000
    assert runs["cvq"] == 12_800_000
