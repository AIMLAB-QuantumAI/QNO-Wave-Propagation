"""CV-QFNO with a finite number of homodyne samples and lossless optics.

Each layer runs one optical branch per Fourier mode.  A branch holds the features h (32 channels x 1024 samples) in the
covariance between two registers of a Gaussian state: squeezers r_m with sinh(2 r_m) proportional to the singular values
of h, the largest one at the given squeezing.  Branch k keeps the cosine and the sine of wavenumber k, all other modes
of the sample register are vacuum, and the channel register passes the trained matrix R_k.

filter   sample register projected on the cosine and the sine of the branch, 2 numbers per channel
entry    all 32 x 1024 covariances of a branch used as measured

usage: python -m qno.evaluation.homodyne filter 10 2.5e4 2.6e5     (reading, squeezing in dB, samples per branch ...)
"""
import math
import sys

import numpy as np
import torch

from qno.evaluation.measures import path_measures
from qno.folders import RESULTS, add_to_json, choose_device
from qno.models.catalog import TrainedModel, run_names
from qno.terrain.data import load_paths
from qno.terrain.inputs import path_inputs

VACUUM = 0.5  # variance of a vacuum quadrature


def squeezed_pairs(h, squeezing):
    """SVD of h, sinh and cosh of 2 r for every pair, and the factor covariance / output."""
    u, s, vt = torch.linalg.svd(h.double(), full_matrices=False)
    largest = math.sinh(2 * (squeezing / 20 * math.log(10)))
    sinh = largest * s / s[:, :1]
    return u, vt, sinh, torch.sqrt(1 + sinh ** 2), VACUUM * largest / s[:, 0]


def error_with_filter(h, matrices, squeezing, samples, generator):
    (batch, width, n), modes, device = h.shape, len(matrices), h.device
    double = dict(device=device, dtype=torch.float64)
    u, vt, sinh, cosh, factor = squeezed_pairs(h, squeezing)

    phase = 2 * math.pi * torch.arange(modes, **double)[:, None] * torch.arange(n, **double) / n
    cosine, sine = math.sqrt(2 / n) * torch.cos(phase), math.sqrt(2 / n) * torch.sin(phase)
    cosine[0], sine[0] = 1 / math.sqrt(n), 0.0  # wavenumber 0 has no sine
    patterns = torch.stack([cosine, sine], 1)   # (modes, 2, samples)

    p = torch.einsum("kqn,bmn->bkqm", patterns, vt)
    r = torch.einsum("kcd,bdm->bkcm", matrices.double(), u)
    channels = VACUUM * torch.einsum("bkcm,bm,bkdm->bkcd", r, cosh, r)
    cross = VACUUM * torch.einsum("bkcm,bm,bkqm->bkcq", r, sinh, p)
    filtered = VACUUM * (torch.eye(2, **double) + torch.einsum("bkqm,bm,bkpm->bkqp", p, cosh - 1, p))
    covariance = torch.cat([torch.cat([channels, cross], 3), torch.cat([cross.transpose(2, 3), filtered], 3)], 2)

    size = width + 2  # Bartlett decomposition of the Wishart matrix
    root = torch.linalg.cholesky(covariance + 1e-12 * torch.eye(size, **double))
    lower = torch.tril(torch.randn(batch, modes, size, size, generator=generator, **double), -1)
    freedom = samples - torch.arange(size, **double)
    normal = torch.randn(batch, modes, size, generator=generator, **double)  # chi^2 after Wilson and Hilferty
    chi_square = freedom * (1 - 2 / (9 * freedom) + normal * torch.sqrt(2 / (9 * freedom))) ** 3
    drawn = root @ (lower + torch.diag_embed(torch.sqrt(chi_square.clamp_min(1e-9))))
    estimate = (drawn[:, :, :width] @ drawn[:, :, width:].transpose(2, 3)) / samples
    error = (estimate - cross) / factor[:, None, None, None]
    error[:, 0, :, 1] = 0
    return torch.einsum("bkcq,kqn->bcn", error, patterns).float()


def error_per_entry(h, matrices, squeezing, samples, generator):
    """Every entry has variance V_c V_j / samples, correlated over the channels."""
    batch, width, n = h.shape
    u, _, _, cosh, factor = squeezed_pairs(h, squeezing)
    r = torch.einsum("kcd,bdm->bkcm", matrices.double(), u)
    covariance = VACUUM ** 2 * torch.einsum("bkcm,bm,bkdm->bcd", r, cosh, r) / samples
    noise = torch.randn(batch, width, n, device=h.device, dtype=torch.float64, generator=generator)
    return (torch.linalg.cholesky(covariance) @ noise / factor[:, None, None]).float()


def test(reading, squeezing, samples):
    error_of = dict(filter=error_with_filter, entry=error_per_entry)[reading]
    paths, device = load_paths("test"), choose_device()
    inputs = path_inputs(paths.height, paths.antenna)
    results, shares = [], [[] for _ in range(4)]
    for seed, run in enumerate(run_names("cvq")):
        model, generator = TrainedModel(run, device), torch.Generator(device).manual_seed(seed)

        def read(layer, before, matrices, exact):
            error = error_of(before, matrices, squeezing, samples, generator)
            shares[layer].append((error.pow(2).mean((1, 2)) / exact.pow(2).mean((1, 2))).cpu())
            return exact + error

        results.append(path_measures(model.power(inputs, batch=40, read=read), paths.power))
    result = {key: float(np.mean([r[key] for r in results])) for key in results[0]}
    result["samples_per_path"] = 4 * 128 * samples
    result["reading_error_of_layers"] = [math.sqrt(float(torch.cat(share).mean())) for share in shares]
    add_to_json(RESULTS / "terrain" / "homodyne.json", {f"{reading}, {squeezing:g} dB, {samples:g} samples": result})
    print(f"{reading}, {squeezing:g} dB, {samples:g} samples per branch: {result['rmse']:.2f} dB, "
          f"{result['correct']:.1f} % correct, reading errors of the layers "
          + ", ".join(f"{100 * share:.1f} %" for share in result["reading_error_of_layers"]), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    for count in sys.argv[3:]:
        test(sys.argv[1], float(sys.argv[2]), float(count))
