"""Five independent replay buffers, masked Double Q backups and paired selection."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from . import OUT, SCENARIOS, SEEDS, TASKS, SRC
from .policy import Network, N_FEATURES

CELLS = list(product(TASKS, range(2), SCENARIOS))
VAL = [(t, v, s, 8800000 + 4*i + j) for i, (t, v, s) in enumerate(CELLS) for j in range(4)]
PRIORS = ("conservative", "nominal")


def training_cases(fit):
    return [(t, v, s, fit * 1000 + i) for i, (t, v, s) in enumerate(CELLS * 8)]


def training_hash():
    paths = [OUT / "PROTOCOL.md", *(SRC / name for name in
             ("__init__.py", "policy.py", "episodes.py", "train.py"))]
    return {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}


def optimize(net, data, rng):
    frozen = Network(0)
    m, v = [[np.zeros_like(p) for p in net.params] for _ in range(2)]
    x, rewards, discounts, following = zip(*data)
    x = np.stack(x)
    y = np.array(rewards, np.float32)
    discount = np.array(discounts, np.float32)
    next_x = np.zeros((len(data), 27, N_FEATURES), np.float32)
    legal = np.zeros(next_x.shape[:2], bool)
    for i, rows in enumerate(following):
        if rows is not None:
            next_x[i, :len(rows)] = rows
            legal[i, :len(rows)] = True
    losses = []
    for u in range(1, 1201):
        if u % 100 == 1:
            frozen.params = [p.copy() for p in net.params]
        idx = rng.integers(len(data), size=64)
        states = next_x[idx]
        a = np.where(legal[idx], net(states), -np.inf).argmax(1)
        target = y[idx] + discount[idx] * frozen(states[np.arange(len(idx)), a])
        h, k, q = net.forward(x[idx])
        error = q - target
        losses.append(float((error**2).mean()))
        g = np.clip(error[:, None], -1, 1) / len(idx)
        g2 = (g @ net.params[4].T) * (k > 0)
        g1 = (g2 @ net.params[2].T) * (h > 0)
        grads = (x[idx].T @ g1, g1.sum(0), h.T @ g2, g2.sum(0), k.T @ g, g.sum(0))
        for p, grad, first, second in zip(net.params, grads, m, v):
            first *= .9
            first += .1 * grad
            second *= .999
            second += .001 * grad**2
            p -= .001 * (first / (1 - .9**u)) / (np.sqrt(second / (1 - .999**u)) + 1e-8)
        if u % 600 == 0:
            yield u, float(np.mean(losses))
            losses.clear()


def validate(fit, updates, prior, model=None):
    from .episodes import episode
    method = "phys_rl" if model else "ctmc_planner"
    rows = []
    for task, variant, scenario, seed in VAL:
        metrics = episode(task, variant, scenario, seed, method, split="validation", model=model, prior=prior)
        rows.append((method, fit, updates, prior, task, variant, scenario, seed, *metrics))
    return rows, float(np.mean([r[8] for r in rows]))


def fit_one(fit):
    from .episodes import episode
    replay, train, validation = [], [], []
    for task, variant, scenario, seed in training_cases(fit):
        metrics = episode(task, variant, scenario, seed, "collect", split="train", replay=replay)
        train.append((fit, task, variant, scenario, seed, *metrics))
    print("Collected", fit, len(replay), flush=True)
    net = Network(fit)
    stats, best = [], -np.inf
    for updates, mse in optimize(net, replay, np.random.default_rng(fit + 1)):
        rows, score = validate(fit, updates, PRIORS[0], net)
        validation.extend(rows)
        stats.append(dict(updates=updates, mse=mse, validation_reward=score))
        if score > best:
            best, chosen = score, updates
            net.save(OUT / f"checkpoints/{fit}.npz")
        print(fit, updates, score, flush=True)
    return train, validation, dict(selected=chosen, history=stats)


def save_csv(name, fields, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as file:
        csv.writer(file, lineterminator="\n").writerows([fields.split(), *rows])


def train(workers):
    if any((OUT / f).exists() for f in ("freeze.json", "holdout.json")):
        raise FileExistsError("Refusing to modify a frozen experiment")
    hashes = training_hash()
    (OUT / "checkpoints").mkdir(exist_ok=True)
    training, validation, models, priors = [], [], {}, {}
    with ProcessPoolExecutor(max_workers=min(7, workers)) as pool:
        jobs = {fit: pool.submit(fit_one, fit) for fit in SEEDS}
        checks = {p: pool.submit(validate, 0, 0, p) for p in PRIORS}
        for fit, future in jobs.items():
            tr, val, models[fit] = future.result()
            training.extend(tr)
            validation.extend(val)
        for p, future in checks.items():
            val, priors[p] = future.result()
            validation.extend(val)
    if hashes != training_hash():
        raise ValueError("Training inputs changed")
    fields = "fit task variant scenario seed reward steps complete damage dwell_s"
    save_csv("training.csv", fields, training)
    save_csv("validation.csv", "method fit updates prior " + fields[4:], validation)
    result = dict(inputs=hashes, models=models, prior=max(priors, key=priors.get), validation=priors)
    (OUT / "selection.json").write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    train(parser.parse_args().workers)
