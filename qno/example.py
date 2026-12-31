"""Received power behind one hill: solver, ITU-R formula, small network, and five-qubit circuit."""
import argparse

import numpy as np

from qno.evaluation.formulas import power_from
from qno.evaluation.gate_errors import measure
from qno.models.catalog import TrainedModel
from qno.terrain.inputs import SECTIONS, link_inputs, local_mean
from qno.terrain.itu_p526 import loss_along_path
from qno.terrain.setting import DISTANCE, SERVICE_LIMIT, SITE_ANTENNA, SPACING, free_space_loss
from qno.terrain.solver import solve

RUNS = 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hill", type=float, default=30, help="height of the hill (m)")
    parser.add_argument("--distance", type=float, default=10, help="distance of the receiver (km), 0.5 to 15")
    args = parser.parse_args()
    receiver = int(np.clip(round(1000 * args.distance / SPACING), 33, 1000))
    distance = DISTANCE[receiver]
    height = args.hill * np.exp(-((DISTANCE - distance / 2) / 1200) ** 2)  # halfway to the receiver

    inputs = link_inputs(height, SITE_ANTENNA, [receiver])
    circuit, network = TrainedModel("tfq240_lr1e-2_s0"), TrainedModel("mlp22_lr3e-2_s0")
    x, y = (circuit.net.bias.new_tensor(part)[None] for part in (inputs[:, :SECTIONS], inputs[:, SECTIONS:]))
    outcomes = circuit.net.probabilities(x, y)[0].detach().double().numpy()
    counted = measure(outcomes / outcomes.sum(), RUNS, np.random.default_rng(0)) + circuit.net.bias[0].item()

    answers = {"solver (reference)": local_mean(solve(height, SITE_ANTENNA)[None])[0, receiver],
               "ITU-R P.526 formula": power_from(loss_along_path(height, SITE_ANTENNA))[receiver],
               "classical network, 991 parameters": network.power(inputs)[0],
               "five-qubit circuit, exact": circuit.power(inputs)[0],
               f"five-qubit circuit, {RUNS} runs": circuit.to_power(counted)[0]}
    print(f"receiver at {distance / 1e3:.1f} km behind a hill of {args.hill:.0f} m, "
          f"served up to {SERVICE_LIMIT:.0f} dB of path loss")
    for name, power in answers.items():
        loss = free_space_loss(distance) - power
        print(f"  {name:34s} {power:6.1f} dB relative to free space, path loss {loss:5.1f} dB, "
              f"{'served' if loss <= SERVICE_LIMIT else 'not served'}")


if __name__ == "__main__":
    main()
