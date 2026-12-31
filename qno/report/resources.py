"""Qubits, two-qubit gates, and runs of the QNOs.

S runs give each entry of a normalized vector with an error of about 1/sqrt(S).  With D entries, each one is about
1/sqrt(D), so a relative error of 10% takes 100 D runs.  An RBS gate counts as one two-qubit gate.  The gates of the
tomography are not included.
"""
import math

RUNS_PER_ENTRY = 100      # reading error of 10%
SQUEEZED_SAMPLES = 25000  # per branch, see evaluation/homodyne.py
RUNS_PER_RECEIVER = 1000  # five-qubit circuits
RECEIVERS = 1024
RUN_TIME = 100e-6  # seconds with measurement and reset


def pyramid(n, m):
    """RBS gates of an orthogonal n x m matrix."""
    n, m = max(n, m), min(n, m)
    return m * (2 * n - m - 1) // 2


def unary_fourier(channels, samples, modes, layers, circuits_per_layer=1):
    """QFN, or one group of channels of PH-QFNO."""
    entries = channels * samples
    fourier = samples // 2 * int(math.log2(samples))
    return dict(qubits=channels + samples, loading=entries - 1,
                gates=entries - 1 + 2 * fourier + modes * pyramid(channels, channels),
                values_read=layers * circuits_per_layer * entries,
                runs=RUNS_PER_ENTRY * layers * circuits_per_layer * entries)


def gaussian(channels, samples, modes, layers):
    """CV-QFNO, one optical branch per mode."""
    return dict(qubits=channels + samples, runs=SQUEEZED_SAMPLES * modes * layers)


def quantum_deeponet(inputs, width, layers, queries=1):
    """Largest circuit of the hidden layers, with one extra qubit for the signs of the tomography."""
    circuits = []
    for n, m in ((inputs + 1, width), (width, width)):
        circuits.append(dict(qubits=max(n, m) + 1, loading=n - 1, gates=n - 1 + pyramid(n, m)))
    return dict(max(circuits, key=lambda c: c["gates"]), values_read=layers * width * queries,
                runs=RUNS_PER_ENTRY * layers * width * queries)


def quanonet(layers, outputs, runs_per_output, qubits=5):
    # two rings of CNOT gates per layer
    return dict(qubits=qubits, gates=2 * qubits * layers, values_read=outputs, runs=runs_per_output * outputs)


def terrain():
    one_receiver = dict(outputs=RECEIVERS, runs_per_output=RUNS_PER_RECEIVER)
    return {"qfn": unary_fourier(32, 1024, 128, 4),
            "ph16probn": unary_fourier(4, 1024, 128, 4, circuits_per_layer=4),
            "cvq": gaussian(32, 1024, 128, 4),
            "qdon24": quantum_deeponet(16, 24, 4, queries=RECEIVERS),
            "qon600": quanonet(60, **one_receiver), "tfq600": quanonet(60, **one_receiver),
            "tfq240": quanonet(24, **one_receiver)}


def fiber():
    inputs = 2 * 1024 + 1
    layers = math.ceil(inputs / 5)  # QuanONet, every input value loaded once
    return {"QFN": unary_fourier(32, 1024, 256, 4),
            "quantum DeepONet": quantum_deeponet(inputs, 512, 2),
            "quantum DeepONet, trunk (once)": dict(runs=RUNS_PER_ENTRY * 2 * 512 * 1024),
            "QuanONet": dict(quanonet(layers, 2 * 1024, RUNS_PER_ENTRY), loading=inputs)}


if __name__ == "__main__":
    for title, models in (("terrain, one path", terrain()), ("fiber, one window", fiber())):
        print(title)
        for name, r in models.items():
            line = [f"{key} {r[key]:,}" for key in ("qubits", "loading", "gates", "values_read", "runs") if key in r]
            if "gates" in r:
                line.append(f"no error in a run at 1e-3 per gate: 10^{-1e-3 * r['gates'] / math.log(10):.1f}")
            print(f"  {name}: " + ", ".join(line) + f", {r['runs'] * RUN_TIME:.3g} s of runs")
