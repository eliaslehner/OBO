"""Separate changes to the state representation from post-decision intervention."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from y_lab.contract import assert_legal_action, write_json_atomic
from y_lab.route_q import RouteQAgent, SENSITIVE_DAMAGE_THRESHOLD, extract_route_state

ARMS = ("router", "features", "filter", "both")
FORMAT = "atomfab-origin-q-v1"


def departure_flags(obs, state):
    """A proposal can vacate its origin even when the beam focus is ordinary."""
    def sensitive_target(site):
        return bool(obs["target_si"][0, site] and
                    obs["site_rates"][site, 0, 2] > SENSITIVE_DAMAGE_THRESHOLD)

    return tuple(sensitive_target(state[name]["origin_site"]) for name in ("greedy", "planner"))


def augmented_state(obs):
    state = extract_route_state(obs)
    flags = departure_flags(obs, state)
    key = state["state_key"] + f"|leave={int(flags[0])}{int(flags[1])}"
    return key, state, flags


def intervene(choice, flags):
    other = 1 - choice
    return other if flags[choice] and not flags[other] else choice


class Policy:
    def __init__(self, arm, table):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.table = table
        self.stats = Counter()

    def __call__(self, obs):
        if self.arm in ("features", "both"):
            key, state, flags = augmented_state(obs)
            values = self.table.q.get(key)
            choice = int(np.argmax(values)) if values is not None else 0
            unseen = values is None
        else:
            # Use the actual frozen policy, including its fallback and tie break.
            decision = self.table._decide(obs)
            state = decision["extracted"]
            flags = departure_flags(obs, state)
            choice = decision["chosen_index"]
            unseen = decision["used_fallback"]
        final = intervene(choice, flags) if self.arm in ("filter", "both") else choice
        self.stats.update(calls=1, unseen=int(unseen), proposed=int(flags[choice]),
                          overrides=int(final != choice), sent=int(flags[final]))
        return assert_legal_action(obs, state["candidates"][final])


def load_policies(folder):
    folder = Path(folder)
    base = RouteQAgent.load(folder / "router.json")
    data = json.loads((folder / "features.json").read_text())
    if data["format"] != FORMAT or not data["q"] or any("|leave=" not in k for k in data["q"]):
        raise ValueError("Invalid origin-aware checkpoint")
    extra = RouteQAgent(q=data["q"])
    return {name: Policy(name, extra if name in ("features", "both") else base)
            for name in ARMS}


def train(env, seed, steps, path):
    """Match route_q.train_agent's update, RNG consumption and terminal handling."""
    rng = np.random.default_rng(seed)
    agent = RouteQAgent()
    obs, _ = env.reset(seed=seed)
    key, state, _ = augmented_state(obs)
    swaps = episodes = 0
    for step in range(steps):
        actions = state["candidates"]
        values = agent.q.setdefault(key, np.zeros(len(actions)))
        if len(actions) > 1 and rng.random() < agent.epsilon:
            choice = int(rng.integers(len(actions)))
        else:
            choice = int(np.argmax(values))
        obs, reward, terminated, truncated, info = env.step(assert_legal_action(obs, actions[choice]))
        if info["backend"] != "hybrid" or info["event"] in ("invalid", "unstable"):
            raise RuntimeError(f"Unexpected training step {step}")
        swaps += int(info["relaxation_fs"] > 0)
        done = terminated or truncated
        if done:
            future = 0.0
            episodes += 1
            obs, _ = env.reset()
        key, state, _ = augmented_state(obs)
        if not done:
            future = float(np.max(agent.q[key])) if key in agent.q else 0.0
        target = float(reward) + agent.gamma * future
        values[choice] += agent.alpha * (target - values[choice])
        if not np.isfinite(values[choice]):
            raise ValueError(f"Nonfinite Q value at step {step}")
    meta = dict(steps=steps, seed=seed, episodes=episodes, md_verified_swaps=swaps,
                states=len(agent.q), alpha=agent.alpha, gamma=agent.gamma, epsilon=agent.epsilon)
    write_json_atomic(path, dict(format=FORMAT, training=meta,
                                 q={k: agent.q[k].tolist() for k in sorted(agent.q)}))
    return meta
