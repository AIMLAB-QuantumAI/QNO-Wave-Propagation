"""Shortest circuits for the rings CNOT(0 -> 1), (1 -> 2), (2 -> 3), (3 -> 4), (4 -> 0) on five connected qubits.

Five neighbors on a heavy-hexagonal processor form a line or a T but no ring, so the logical qubits change places from
ring to ring.  A circuit of CNOT gates is an invertible 5 x 5 matrix over {0, 1}.  A breadth-first search finds the
smallest number of gates for all 9,999,360 matrices, and a shortest path over the rings finds the places.
"""
import itertools

import numpy as np

QUBITS = 5
SHAPES = {"line": [(0, 1), (1, 2), (2, 3), (3, 4)],
          "tee": [(0, 1), (1, 2), (2, 3), (1, 4)]}
ARRANGEMENTS = list(itertools.permutations(range(QUBITS)))  # arrangement[logical qubit] = position


def as_number(matrix):
    """5 x 5 matrix as an integer with 25 bits."""
    return int(sum(int(matrix[i, j]) << (QUBITS * i + j) for i in range(QUBITS) for j in range(QUBITS)))


def add_cnot(number, control, target):
    """Row `target` becomes the sum of both rows."""
    return number ^ (((number >> (QUBITS * control)) & 31) << (QUBITS * target))


def gate_counts(edges):
    """Smallest number of CNOT gates for every matrix, and the possible gates."""
    count = np.full(1 << QUBITS ** 2, 255, np.uint8)
    front = np.array([as_number(np.eye(QUBITS, dtype=int))], np.int64)
    count[front] = steps = 0
    gates = [gate for a, b in edges for gate in ((a, b), (b, a))]
    while len(front):
        steps += 1
        reached = np.concatenate([add_cnot(front, *gate) for gate in gates])
        front = np.unique(reached[count[reached] == 255])
        count[front] = steps
    return count, gates


def ring_matrix(before, after):
    """The ring as a matrix on positions, for the places of the logical qubits before and after it."""
    ring = np.eye(QUBITS, dtype=int)
    for q in range(QUBITS):
        ring[(q + 1) % QUBITS] ^= ring[q]
    matrix = np.zeros((QUBITS, QUBITS), int)
    for i, j in itertools.product(range(QUBITS), repeat=2):
        matrix[after[i], before[j]] = ring[i, j]
    return as_number(matrix)


def shortest_circuits(shape, number, rings, rng):
    """Random draws among the shortest circuits, each one as (places before every ring, gates of every ring)."""
    count, moves = gate_counts(SHAPES[shape])
    matrices = np.array([[ring_matrix(a, b) for b in ARRANGEMENTS] for a in ARRANGEMENTS])
    cost = count[matrices].astype(int)
    best = [np.zeros(len(ARRANGEMENTS), int)]  # best[r][a]: fewest gates for r rings ending in a
    for _ in range(rings):
        best.append((best[-1][:, None] + cost).min(0))
    circuits = []
    for _ in range(number):
        path = [int(rng.choice(np.flatnonzero(best[rings] == best[rings].min())))]
        for r in range(rings, 0, -1):
            total = best[r - 1] + cost[:, path[-1]]
            path.append(int(rng.choice(np.flatnonzero(total == total.min()))))
        path.reverse()
        gates = []
        for a, b in zip(path[:-1], path[1:]):
            matrix, ring = int(matrices[a, b]), []
            while count[matrix]:
                closer = [(gate, add_cnot(matrix, *gate)) for gate in moves]
                closer = [(gate, m) for gate, m in closer if count[m] == count[matrix] - 1]
                gate, matrix = closer[rng.integers(len(closer))]
                ring.append(gate)
            gates.append(ring[::-1])
        circuits.append(([ARRANGEMENTS[a] for a in path], gates))
    return circuits


if __name__ == "__main__":
    for name in SHAPES:
        (_, sequence), = shortest_circuits(name, 1, 48, np.random.default_rng(0))
        total = sum(len(ring) for ring in sequence)
        print(f"{name}: {total} CNOT gates for 48 rings, {total / 48:.2f} per ring")
