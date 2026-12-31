"""Run the small TF-QuanONet on an IBM processor for 500 test and 200 validation links, 4000 runs per link.

check JOB                  compare the circuits with the trained model and print the expected time (no login)
send JOB --limit SECONDS   send one job, uses processor time
fetch                      store the counts of finished jobs

Job 0 is a pilot with 20 links, jobs 1 to 4 share the other links.  send and fetch need a saved IBM Quantum account.
counts/NAME.npz has links (0 to 499 test, 500 to 699 validation), flips, counts, and exact (sum of Z without errors).
"""
import argparse
import time

import numpy as np

from qno.folders import RESULTS, read_json, write_json
from qno.hardware.circuit import QUBITS, DeviceCircuit, z_sum
from qno.models.catalog import TrainedModel
from qno.terrain.data import load_links

FOLDER = RESULTS / "hardware"
RUN = "tfq240_lr1e-2_s0"
TEST_LINKS, VALIDATION_LINKS = 500, 200
TWIRLS = {0: (40, 100), 1: (20, 200), 2: (20, 200), 3: (20, 200), 4: (20, 200)}  # twirls and runs per twirl


def chosen_links():
    rng = np.random.default_rng(0)
    return tuple(np.sort(rng.choice(len(load_links(split)[1]), number, replace=False))
                 for split, number in (("test", TEST_LINKS), ("val", VALIDATION_LINKS)))


def chosen_inputs():
    test, validation = chosen_links()
    return np.concatenate([load_links("test")[0][test], load_links("val")[0][validation]])


def links_of(job):
    rng = np.random.default_rng(7)
    test, validation = rng.permutation(TEST_LINKS), TEST_LINKS + rng.permutation(VALIDATION_LINKS)
    parts = [np.concatenate([test[:14], validation[:6]])]
    parts += [np.concatenate(p) for p in zip(np.array_split(test[14:], 4), np.array_split(validation[6:], 4))]
    return [rng.permutation(part) for part in parts][job]


def prepare(job, pulse_pairs, seed=(2026, 12, 27)):
    circuit = DeviceCircuit(RUN, read_json(FOLDER / "placement.json"))
    links, inputs = links_of(job), chosen_inputs()
    angles, flips = circuit.angles(inputs[links], TWIRLS[job][0], np.random.default_rng([*seed, job, int(pulse_pairs)]))
    angles = np.round(angles * 2 ** 26) / 2 ** 26  # shorter numbers, smaller job
    exact = circuit.exact_z_sum(inputs[links])

    model = TrainedModel(RUN).power(inputs[links])
    difference = np.abs(np.maximum(circuit.power(exact), -50) - model).max()
    twirled = max(np.abs(z_sum(circuit.probabilities(a), f) - exact).max() for a, f in zip(angles, flips))
    print(f"job {job}: {len(links)} links, {angles.shape[0] * angles.shape[1]} rows, {circuit.cz_gates} CZ gates. "
          f"Without errors the circuit differs from the model by at most {difference:.1e} dB, "
          f"the twirled rows by {twirled * circuit.std:.1e} dB")
    if max(difference, twirled * circuit.std) > 1e-2:
        raise SystemExit("the circuit does not reproduce the model")
    return circuit, links, angles, flips, exact


def expected_seconds(job, placement, calibration):
    rows = TWIRLS[job][0] * len(links_of(job))
    per_run = calibration["reset_delay"] + placement["length_us"] * 1e-6 + 3e-6
    return 3.5 + 2.5e-3 * rows + rows * TWIRLS[job][1] * per_run  # overhead from the pilot


def saved_jobs():
    file = FOLDER / "jobs.json"
    return read_json(file) if file.exists() else []


def name_of(job, pulse_pairs):
    return ("pilot" if job == 0 else f"main_{job}") + ("" if pulse_pairs else "_no_pulse_pairs")


def service(account):
    from qiskit_ibm_runtime import QiskitRuntimeService

    return QiskitRuntimeService(name=account) if account else QiskitRuntimeService()


def send(job, pulse_pairs, account, limit):
    from qiskit_ibm_runtime import SamplerV2

    placement, calibration = read_json(FOLDER / "placement.json"), read_json(FOLDER / "calibration.json")
    jobs, name, needed = saved_jobs(), name_of(job, pulse_pairs), expected_seconds(job, placement, calibration)
    used = sum(j.get("charged_seconds") or j["expected_seconds"] for j in jobs)
    if any(j["name"] == name for j in jobs):
        raise SystemExit(f"{name} was already sent")
    if used + needed > limit:
        raise SystemExit(f"{used:.0f} s used and {needed:.0f} s for this job exceed the limit of {limit:.0f} s")
    circuit, links, angles, flips, exact = prepare(job, pulse_pairs)
    edges = {tuple(map(int, key.split("-"))) for key in calibration["cz"]}
    written = circuit.qiskit_circuit(calibration["qubits"], edges)
    parameters = tuple(sorted(written.parameters, key=lambda p: p.index))

    sampler = SamplerV2(mode=service(account).backend(calibration["processor"]))
    sampler.options.twirling.enable_gates = sampler.options.twirling.enable_measure = False  # done in prepare
    sampler.options.dynamical_decoupling.enable = pulse_pairs
    if pulse_pairs:
        sampler.options.dynamical_decoupling.sequence_type = "XpXm"
    sampler.options.max_execution_time = int(max(300, 1.6 * needed))
    sent = sampler.run([(written, {parameters: angles}, TWIRLS[job][1])])

    (FOLDER / "counts").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FOLDER / "counts" / f"{name}.npz", links=links, flips=flips.astype(np.uint8), exact=exact)
    jobs.append(dict(name=name, processor=calibration["processor"], date=time.strftime("%Y-%m-%d"), run=RUN,
                     pulse_pairs=pulse_pairs, links=len(links), twirls=TWIRLS[job][0], runs_per_twirl=TWIRLS[job][1],
                     expected_seconds=needed, id=sent.job_id()))
    write_json(FOLDER / "jobs.json", jobs)
    print(f"sent {name}, expected processor time {needed:.0f} s")


def fetch(account):
    jobs, connection = saved_jobs(), None
    for record in jobs:
        file = FOLDER / "counts" / f"{record['name']}.npz"
        if "charged_seconds" in record:
            continue
        connection = connection or service(account)
        job = connection.job(record["id"])
        print(record["name"], job.status())
        if str(job.status()) != "DONE":
            continue
        outcomes = np.asarray(job.result()[0].data.c.array)[..., 0]
        counts = np.stack([(outcomes == k).sum(-1) for k in range(2 ** QUBITS)], -1).astype(np.uint16)
        np.savez_compressed(file, **np.load(file), counts=counts)
        usage = job.metrics().get("usage", {})
        record["charged_seconds"] = usage.get("qpu_charge_time_seconds") or usage.get("quantum_seconds")
        write_json(FOLDER / "jobs.json", jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "send", "fetch"))
    parser.add_argument("job", type=int, nargs="?", choices=sorted(TWIRLS))
    parser.add_argument("--no-pulse-pairs", action="store_true", help="without dynamical decoupling")
    parser.add_argument("--account", help="name of the saved IBM Quantum account")
    parser.add_argument("--limit", type=float, help="largest processor time of all jobs together, in seconds")
    options = parser.parse_args()
    if options.command != "fetch" and options.job is None:
        parser.error("name a job from 0 to 4")
    if options.command == "check":
        prepare(options.job, not options.no_pulse_pairs)
        seconds = expected_seconds(options.job, read_json(FOLDER / "placement.json"),
                                   read_json(FOLDER / "calibration.json"))
        print(f"expected processor time {seconds:.0f} s")
    elif options.command == "send":
        if options.limit is None:
            parser.error("send needs --limit")
        send(options.job, not options.no_pulse_pairs, options.account, options.limit)
    else:
        fetch(options.account)
