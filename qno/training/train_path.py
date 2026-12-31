"""Train a whole-path model.  The loss is the squared error in dB from 300 m on.

python -m qno.training.train_path cvq --learning-rate 3e-3 --seed 0
"""
import argparse
import functools
import math
import time

import numpy as np
import torch

from qno.folders import RESULTS, choose_device, write_json
from qno.models.catalog import PATH_MODELS, build_path_model, save_run, settings_of
from qno.terrain.data import load_paths
from qno.terrain.inputs import path_inputs
from qno.terrain.setting import FIRST_RECEIVER, POWER_FLOOR


@functools.lru_cache(maxsize=1)
def load_data():
    data = {}
    for split in ("train", "val", "test"):
        paths = load_paths(split)
        data[split] = path_inputs(paths.height, paths.antenna), paths.power
    return data


def train(name, learning_rate, seed):
    run, settings = f"{name}_lr{learning_rate}_s{seed}", settings_of(name)
    epochs, batch = settings["epochs"], settings["batch"]
    device = choose_device()
    torch.manual_seed(seed)
    data = load_data()
    mean, std = float(data["train"][1].mean()), float(data["train"][1].std())
    x, y = (torch.as_tensor(values[:settings["training_paths"]], device=device) for values in data["train"])
    y = (y - mean) / std

    net = build_path_model(settings).to(device)
    # no weight decay for the matrices behind the orthogonal layers
    free = [p for key, p in net.named_parameters() if key.endswith(".free")]
    rest = [p for key, p in net.named_parameters() if not key.endswith(".free")]
    groups = [dict(params=rest, weight_decay=1e-4)] + ([dict(params=free, weight_decay=0.0)] if free else [])
    optimizer = torch.optim.Adam(groups, lr=float(learning_rate))
    steps = len(x) // batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=float(learning_rate), total_steps=epochs * steps,
                                                   pct_start=0.05)

    @torch.no_grad()
    def errors(split):
        net.eval()
        inputs, power = data[split]
        output = torch.cat([net(u)[..., 0] for u in torch.as_tensor(inputs, device=device).split(100)])
        prediction = np.maximum(output.cpu().numpy() * std + mean, POWER_FLOOR)
        return (prediction - power)[:, FIRST_RECEIVER:]

    best, state, curve, start = math.inf, None, [], time.time()
    for epoch in range(1, epochs + 1):
        net.train()
        order = torch.randperm(len(x), device=device)
        total = torch.zeros((), device=device)
        for i in range(steps):
            j = order[i * batch:(i + 1) * batch]
            loss = ((net(x[j])[..., 0] - y[j])[:, FIRST_RECEIVER:] ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.detach()
        if epoch % (epochs // 25) == 0:
            validation = float(np.sqrt(np.mean(errors("val") ** 2)))
            curve.append([epoch, round(math.sqrt(float(total) / steps) * std, 6), round(validation, 6)])
            print(f"{run}, epoch {epoch}: training {curve[-1][1]:.2f}, validation {validation:.2f} dB", flush=True)
            if validation < best:
                best, state = validation, {key: v.detach().clone() for key, v in net.state_dict().items()}
            if validation > 100 and epoch >= 20:
                print(f"{run}: diverged, stopped", flush=True)
                break

    net.load_state_dict(state)
    error = errors("test")
    minutes = (time.time() - start) / 60
    save_run(run, settings, state, mean, std)
    write_json(RESULTS / "terrain" / "runs" / f"{run}.json",
               dict(run=run, learning_rate=float(learning_rate), seed=seed, settings=settings, parameters=net.count(),
                    epochs_done=epoch, minutes=round(minutes, 2), validation_rmse=best,
                    test_rmse=float(np.sqrt(np.mean(error ** 2))), test_median_error=float(np.median(np.abs(error))),
                    curve=curve))
    print(f"{run}: {net.count()} parameters, validation {best:.3f} dB, test {np.sqrt(np.mean(error ** 2)):.3f} dB, "
          f"{minutes:.1f} min", flush=True)
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=PATH_MODELS)
    parser.add_argument("--learning-rate", default=None, help="for example 3e-3, default: the chosen one")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(args.name, args.learning_rate or PATH_MODELS[args.name]["rate"], args.seed)
