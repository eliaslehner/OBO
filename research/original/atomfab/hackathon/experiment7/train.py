"""GPU batched masked Double DQN. Variants share data but never parameters."""
import os
import json
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import numpy as np
from .design import OUT, WORK, SEEDS, VARIANTS, write, now, sha
from .collect import KEYS
from .policy import WIDTH, HIDDEN, GOAL, features

MILESTONES = (0, 128, 512, 1024, 1536, 2048)
BATCH = 256
COPY = 64
GAMMA = .97


def prepare(seed):
    path = OUT / "buffers" / f"{seed}.npz"
    assert sha(path) == json.loads(path.with_suffix(".json").read_text())["sha256"]
    with np.load(path, allow_pickle=False) as data:
        b = dict(data)
    common = {k:b[k] for k in ("protected","neighbors","site_rates")}
    n = len(b["action"])
    X = np.empty((n, 36, WIDTH), np.float32)
    for i in range(n):
        X[i] = features(common | {k:b[k][i] for k in KEYS})[0]
    # Only nonterminal transitions bootstrap. Use the actual post-action
    # state for the last sample, including when the buffer cuts an episode.
    nxt = np.roll(X, -1, axis=0)
    if not b["done"][-1]:
        nxt[-1] = features(common | {k:b["next_"+k][-1] for k in KEYS})[0]
    for k in KEYS:
        np.testing.assert_array_equal(b[k][1:][~b["done"][:-1]], b["next_"+k][:-1][~b["done"][:-1]])
    nxt[b["done"]] = 0
    success, delta, damage, dose = (b[k] for k in ("success","delta","damage","dose"))
    # Gym's distance_delta is AFTER minus BEFORE. Reward progress positively.
    delta = -delta
    combined = success + .2*delta - damage - .015*dose
    rewards = np.stack((success, success + .2*delta, success - damage, success - .015*dose,
                        combined, combined)).astype(np.float32)
    np.savez(WORK / f"features-{seed}.npz", x=X[np.arange(n), b["action"]], nxt=nxt,
             mask=b["next_action_mask"][:, :36].astype(bool), done=b["done"], r=rewards)
    return seed


def fit(seed):
    import cupy as cp
    rng = np.random.default_rng(seed)
    count = len(VARIANTS)
    with np.load(WORK / f"features-{seed}.npz") as data:
        x, nxt, mask, done, r = (cp.asarray(data[k]) for k in ("x","nxt","mask","done","r"))
    keep = cp.ones((count, 1, WIDTH), cp.float32)
    keep[-1, 0, GOAL] = 0
    def weight(a,b,scale):
        w = rng.normal(0, scale, size=(a,b)).astype(np.float32)
        return cp.asarray(np.repeat(w[None], count, axis=0))
    params = [weight(WIDTH, HIDDEN, .14), weight(HIDDEN, HIDDEN, .18), weight(HIDDEN,1,.05)]
    target = [w.copy() for w in params]
    m, v = [[cp.zeros_like(w) for w in params] for _ in range(2)]
    def forward(data, network):
        a,b,c = network
        h = cp.maximum(data @ a, 0)
        z = cp.maximum(h @ b, 0)
        return h,z,z @ c
    def T(a):
        return a.swapaxes(-1,-2)
    losses = []
    elapsed = 0.
    records = []
    samples = cp.asarray(rng.integers(len(x), size=(MILESTONES[-1], BATCH), dtype=np.int32))
    cp.cuda.Stream.null.synchronize()
    start = perf_counter()
    for step in range(MILESTONES[-1]+1):
        if step:
            i = samples[step-1]
            current = x[i][None] * keep
            # Select with the live net over legal actions only, then evaluate
            # just those actions with the delayed net. No target gradient.
            future = nxt[i][None] * keep[:, :, None, :]
            scores = forward(future.reshape(count,-1,WIDTH), params)[2].reshape(count,BATCH,36)
            best = cp.where(mask[i][None], scores, -cp.inf).argmax(2)
            chosen = future[cp.arange(count)[:,None], cp.arange(BATCH), best]
            continuation = forward(chosen,target)[2][:,:,0]
            y = r[:,i] + GAMMA * cp.where(done[i], 0, cp.clip(continuation,-1.5,2.0))
            h,z,q = forward(current,params)
            error = q - y[:,:,None]
            losses.append((error**2).mean((1,2)))
            dq = error / BATCH
            dz = (dq @ T(params[2])) * (z>0)
            dh = (dz @ T(params[1])) * (h>0)
            grads = [T(current) @ dh, T(h) @ dz, T(z) @ dq]
            lr = .002 if step <= 1536 else .0007
            for j,(w,g) in enumerate(zip(params,grads)):
                m[j] = .9*m[j] + .1*g
                v[j] = .999*v[j] + .001*g*g
                w -= lr * (m[j] / (1-.9**step)) / (cp.sqrt(v[j] / (1-.999**step)) + 1e-8)
            if step % COPY == 0:
                target = [w.copy() for w in params]
        if step in MILESTONES:
            cp.cuda.Stream.null.synchronize()
            elapsed += perf_counter() - start
            loss = cp.stack(losses).mean(0).get() if losses else [None]*count
            weights = [w.get() for w in params]
            for j,name in enumerate(VARIANTS):
                path = OUT / "checkpoints" / f"{name}-{seed}-{step}.npz"
                w,b,c = (a[j] for a in weights)
                assert all(np.isfinite(a).all() for a in (w,b,c))
                np.savez_compressed(path, w=w, v=b, out=c, blind=name=="blind")
                records.append(dict(method=name,fit=seed,updates=step,seconds=elapsed,
                                    loss=float(loss[j]) if step else None, sha256=sha(path)))
            losses.clear()
            print(now(), seed, step, round(elapsed,2), flush=True)
            start = perf_counter()
    write(OUT / "checkpoints" / f"{seed}.json", records)


if __name__ == "__main__":
    os.environ.setdefault("CUPY_CACHE_DIR", str(WORK / "cupy"))
    import cupy
    path = OUT / "checkpoints"
    path.mkdir(parents=True, exist_ok=True)
    if (OUT/"freeze.json").exists() or list(path.glob("*.npz")):
        raise FileExistsError("Use a fresh output directory for another training run")
    write(path/"config.json", dict(device=cupy.cuda.runtime.getDeviceProperties(0)["name"].decode(),
          cupy=cupy.__version__, started=now(), seeds=SEEDS, milestones=MILESTONES,
          batch=BATCH, target_period=COPY, gamma=GAMMA, variants=VARIANTS))
    with ProcessPoolExecutor(5) as pool:
        for seed in pool.map(prepare, SEEDS):
            fit(seed)
