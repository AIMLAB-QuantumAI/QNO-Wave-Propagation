import numpy as np
import pytest

from qno.folders import RESULTS, read_json
from qno.hardware.circuit import DeviceCircuit, z_sum
from qno.hardware.evaluate import read_counts
from qno.hardware.jobs import RUN, saved_jobs
from qno.hardware.placement import RINGS, SX_TIME, CZ_TIME, time_line
from qno.hardware.rings import QUBITS, add_cnot, as_number, ring_matrix
from qno.models.catalog import TrainedModel, link_output

PLACEMENT = read_json(RESULTS / "hardware" / "placement.json")
INPUTS = np.random.default_rng(0).normal(size=(4, 20)).astype(np.float32)


def test_rings():
    start = as_number(np.eye(QUBITS, dtype=int))
    assert len(PLACEMENT["rings"]) == RINGS
    for ring, before, after in zip(PLACEMENT["rings"], PLACEMENT["places"], PLACEMENT["places"][1:]):
        matrix = start
        for control, target in ring:
            matrix = add_cnot(matrix, control, target)
        assert matrix == ring_matrix(before, after)
    assert sum(len(ring) for ring in PLACEMENT["rings"]) == PLACEMENT["cz_gates"] == 431


def test_connected_qubits():
    calibration, qubits = read_json(RESULTS / "hardware" / "calibration.json"), PLACEMENT["qubits"]
    for ring in PLACEMENT["rings"]:
        for a, b in ring:
            assert f"{qubits[a]}-{qubits[b]}" in calibration["cz"]


def test_time_line():
    length, edges, _, sx = time_line([[(0, 1)]])
    assert length == pytest.approx(2 * SX_TIME + CZ_TIME)
    assert edges == {(0, 1): 1} and sx.tolist() == [2] * QUBITS


def test_device_circuit():
    circuit, model = DeviceCircuit(RUN, PLACEMENT), TrainedModel(RUN)
    expected = link_output(model.net, model.net.bias.new_tensor(INPUTS)).detach().numpy()
    assert np.allclose(circuit.exact_z_sum(INPUTS) + circuit.bias, expected, atol=1e-5)


def test_twirl():
    circuit = DeviceCircuit(RUN, PLACEMENT)
    angles, flips = circuit.angles(INPUTS, twirls=2, rng=np.random.default_rng(0))
    for a, f in zip(angles, flips):
        assert np.allclose(z_sum(circuit.probabilities(a), f), circuit.exact_z_sum(INPUTS))


def test_measured_counts():
    exact, measured = [], []
    for job in saved_jobs():
        if job["pulse_pairs"]:
            _, ideal, z = read_counts(job["name"])
            exact.append(ideal)
            measured.append(z.mean(0))
    exact, measured = np.concatenate(exact), np.concatenate(measured)
    stored = read_json(RESULTS / "hardware" / "evaluation.json")
    assert len(exact) == 700
    assert np.polyfit(exact, measured, 1)[0] == pytest.approx(stored["signal_kept"])
    assert np.corrcoef(exact, measured)[0, 1] == pytest.approx(stored["correlation"])
