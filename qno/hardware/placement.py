"""Choose the circuit and the five qubits from calibration.json, writes placement.json.

Combines every place on the processor with several random circuits of the smallest gate count (rings.py) and ranks them
by a rough estimate of the signal loss from CZ gates, SX gates, waiting times, and readout.
"""
import argparse
import itertools

import numpy as np

from qno.folders import RESULTS, read_json, write_json
from qno.hardware.rings import QUBITS, SHAPES, shortest_circuits

FOLDER = RESULTS / "hardware"
RINGS = 48                       # 24 layers, two rings each
CZ_TIME, SX_TIME = 68e-9, 32e-9  # seconds


def time_line(rings):
    """Length of the circuit, uses of every edge, busy time and SX gates of every position.

    Neighboring single-qubit gates merge, so a qubit has two SX gates at the start of a ring and one more whenever its
    basis changes between two CZ gates.
    """
    clock, busy, sx, edges = np.zeros(QUBITS), np.zeros(QUBITS), np.zeros(QUBITS), {}
    for ring in rings:
        clock += 2 * SX_TIME
        busy += 2 * SX_TIME
        sx += 2
        was_target, unused = np.zeros(QUBITS, bool), np.ones(QUBITS, bool)
        for control, target in ring:
            for q, changes in ((target, not unused[target]), (control, was_target[control])):
                if changes:
                    clock[q] += SX_TIME
                    busy[q] += SX_TIME
                    sx[q] += 1
            both = [control, target]
            clock[both] = clock[both].max() + CZ_TIME
            busy[both] += CZ_TIME
            edge = min(both), max(both)
            edges[edge] = edges.get(edge, 0) + 1
            unused[both], was_target[control], was_target[target] = False, False, True
    return clock.max(), edges, busy, sx


def places(neighbors, shape):
    """All lines or all Ts on the processor."""
    found = []
    if shape == "line":
        def extend(chain):
            if len(chain) == QUBITS:
                found.append(tuple(chain))
                return
            for q in neighbors[chain[-1]]:
                if q not in chain:
                    extend(chain + [q])
        for q in neighbors:
            extend([q])
    else:
        for center in neighbors:
            for a, b, d in itertools.permutations(neighbors[center], 3):
                found += [(a, center, b, end, d) for end in neighbors[b] if end != center]
    return found


def choose(calibration, circuits, seed=0):
    cz, neighbors = {}, {}
    for key, (error, _) in calibration["cz"].items():
        a, b = map(int, key.split("-"))
        cz[min(a, b), max(a, b)] = min(1 if error is None else error, cz.get((min(a, b), max(a, b)), 1))
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    qubits = range(calibration["qubits"])
    t1 = np.array([value or 5e-5 for value in calibration["t1"]])
    t2 = np.minimum([value or 5e-5 for value in calibration["t2"]], 2 * t1)
    sx, readout = (np.array([(calibration[name].get(str(q)) or [1])[0] or 1 for q in qubits])
                   for name in ("sx", "readout"))

    rng, best = np.random.default_rng(seed), None
    for shape, edges in SHAPES.items():
        drawn = shortest_circuits(shape, circuits, RINGS, rng)
        layouts = np.array(places(neighbors, shape))
        lines = [time_line(gates) for _, gates in drawn]
        uses = np.array([[line[1].get((min(edge), max(edge)), 0) for edge in edges] for line in lines])
        length = np.array([line[0] for line in lines])
        waiting = np.array([line[0] - line[2] for line in lines])
        pulses = np.array([line[3] for line in lines])
        errors = np.array([[cz.get((min(p[i], p[j]), max(p[i], p[j])), 1.0) for i, j in edges] for p in layouts])
        decay = (1 / t1 + 1 / t2)[layouts] / 3
        # expected loss of a Pauli coefficient, (circuits, places)
        loss = uses @ (1.25 * errors).T + pulses @ (1.5 * sx[layouts]).T + waiting @ decay.T
        loss = loss + (2 * readout[layouts]).mean(1)[None]
        c, p = np.unravel_index(np.argsort(loss, axis=None)[0], loss.shape)
        print(f"{shape}: {len(layouts)} places, {uses.sum(1).min()} CZ gates, lowest expected loss {loss[c, p]:.3f}")
        if best is None or loss[c, p] < best["expected_loss"]:
            best = dict(shape=shape, qubits=[int(q) for q in layouts[p]], cz_gates=int(uses[c].sum()),
                        length_us=1e6 * float(length[c]), expected_loss=float(loss[c, p]),
                        cz_errors=errors[p].tolist(), readout_errors=readout[layouts[p]].tolist(),
                        places=[list(place) for place in drawn[c][0]],
                        rings=[[list(map(int, gate)) for gate in ring] for ring in drawn[c][1]])
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--circuits", type=int, default=300, help="random circuits per shape")
    result = choose(read_json(FOLDER / "calibration.json"), parser.parse_args().circuits)
    write_json(FOLDER / "placement.json", result)
    print(f"qubits {result['qubits']}, {result['cz_gates']} CZ gates, {result['length_us']:.0f} us")
