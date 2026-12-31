"""Train a fully connected network, a DeepONet, or a quantum DeepONet for single links on the CPU."""
import argparse
import math
import time

import numpy as np
import torch

from qno.folders import RESULTS, write_json
from qno.models.catalog import LINK_MODELS, build_link_model, link_output, save_run, settings_of
from qno.terrain.data import load_links
from qno.terrain.setting import POWER_FLOOR


def train(name, learning_rate, seed, threads=2):
    run, settings = f"{name}_lr{learning_rate}_s{seed}", settings_of(name)
    steps, batch = settings["steps"], settings["batch"]
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    data = {split: load_links(split)[:2] for split in ("train", "val", "test")}
    x, y = (torch.as_tensor(values) for values in data["train"])
    mean, std = float(y.mean()), float(y.std())
    y = (y - mean) / std

    net = build_link_model(settings)
    optimizer = torch.optim.Adam(net.parameters(), lr=float(learning_rate))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    @torch.no_grad()
    def errors(split):
        inputs, power = data[split]
        output = torch.cat([link_output(net, u) for u in torch.as_tensor(inputs).split(8000)]).numpy()
        return np.maximum(output * std + mean, POWER_FLOOR) - power

    best, state, start = math.inf, None, time.time()
    for step in range(1, steps + 1):
        i = torch.randint(0, len(x), (batch,))
        loss = ((link_output(net, x[i]) - y[i]) ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % (steps // 10) == 0:
            validation = float(np.sqrt(np.mean(errors("val") ** 2)))
            if validation < best:
                best, state = validation, {key: v.detach().clone() for key, v in net.state_dict().items()}

    net.load_state_dict(state)
    error = errors("test")
    minutes, rmse = (time.time() - start) / 60, float(np.sqrt(np.mean(error ** 2)))
    save_run(run, settings, state, mean, std)
    write_json(RESULTS / "terrain" / "runs" / f"{run}.json",
               dict(run=run, learning_rate=float(learning_rate), seed=seed, settings=settings, parameters=net.count(),
                    minutes=round(minutes, 2), validation_rmse=best, test_rmse=rmse,
                    test_median_error=float(np.median(np.abs(error)))))
    print(f"{run}: {net.count()} parameters, validation {best:.3f} dB, test {rmse:.3f} dB, {minutes:.1f} min",
          flush=True)
    return best


if __name__ == "__main__":
    names = [name for name, model in LINK_MODELS.items() if model["kind"] in ("mlp", "don", "qdon")]
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=names)
    parser.add_argument("--learning-rate", default=None, help="for example 3e-2, default: the chosen one")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(args.name, args.learning_rate or LINK_MODELS[args.name]["rate"], args.seed)
