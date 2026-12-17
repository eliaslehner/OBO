"""Y-risk stress test. Only the simulator samples the modified transition law."""
from dataclasses import replace

from atomfab_gym import FabricationEnv
from atomfab_gym.evaluation.policy import EvaluationPlan, _episode
from atomfab_gym.simulation.training_transitions import FABRICATION_RATES, SENSITIVE_RATES
from y_lab.contract import build_design, build_settings


def plan(episodes, backend="fast"):
    """The Gym declaration specifies geometry and budgets. Record laws separately."""
    return EvaluationPlan(build_design("y-risk"), build_settings(), episodes=episodes,
                          backend=backend)


def _rates(factor):
    if not 0 <= factor <= 1:
        raise ValueError("The unintended-motion factor must be in [0, 1]")
    # ExchangeRates.draw assigns all remaining probability to misses.
    return tuple(replace(law, unintended=tuple(float(factor) * p for p in law.unintended))
                 for law in (FABRICATION_RATES, SENSITIVE_RATES))


def laws(factor):
    """True event probabilities by requested focus class and dose, before masking."""
    result = {}
    for key, law in zip(("ordinary", "sensitive"), _rates(factor), strict=True):
        events = dict(exchange=list(law.exchange), unintended=list(law.unintended),
                      damage=list(law.damage))
        events["miss"] = [1 - sum(probs) for probs in zip(*events.values(), strict=True)]
        result[key] = events
    return result


class _HiddenRatesEnv(FabricationEnv):
    def __init__(self, declaration, factor):
        self._true_rates = _rates(factor)
        super().__init__(declaration.structure, declaration.settings, backend=declaration.backend)

    def reset(self, *, seed=None, options=None):
        # Gym builds the public site_rates once per reset and copies it on every
        # observation. Restore BOTH nominal laws first, since the simulator
        # retains the sensitive one across episodes. Change only the two local
        # sampling tables after Gym has built the nominal observation.
        self.sim.rates, self.sim.sensitive_rates = FABRICATION_RATES, SENSITIVE_RATES
        obs, info = super().reset(seed=seed, options=options)
        self.sim.rates, self.sim.sensitive_rates = self._true_rates
        return obs, info


def make_env(factor, backend="fast"):
    return _HiddenRatesEnv(plan(1, backend), factor)


def episode(env, declaration, controller, seed):
    """Run the Gym evaluator on a supplied environment and check the replay record."""
    if (env.design != declaration.structure or env.settings != declaration.settings
            or env.sim.mode != declaration.backend or env.manual != declaration.manual
            or env.si_slots != declaration.si_slots):
        raise ValueError("Environment and evaluation declaration differ")
    row = _episode(env, declaration, controller, int(seed))
    metrics, frames = row["metrics"], row["frames"]
    for field in ("inference_s", "simulator_s", "episode_s"):
        del metrics[field]
    if not metrics["valid"] or metrics["invalid_actions"] or metrics["protected_violations"]:
        raise ValueError(f"Invalid trial at seed {seed}: {metrics['invalid_reason']}")

    steps, units = declaration.settings.actions, declaration.settings.exposure
    spent = 0
    for i, frame in enumerate(frames[1:], 1):
        dose = frame["step_exposure"]
        spent += dose
        if (dose not in (1, 2, 3) or dose != frame["requested_exposure"]
                or frame["exposure"] != spent or frame["remaining_exposure"] != units - spent
                or frame["remaining_actions"] != steps - i):
            raise ValueError(f"Inconsistent budget at seed {seed}, step {i}")
    if (not 0 < metrics["actions"] == len(frames) - 1 <= steps
            or not metrics["exposure"] == spent <= units
            or metrics["exact_completion"] != (tuple(frames[-1]["sites"]) == declaration.structure.target)):
        raise ValueError(f"Inconsistent terminal record at seed {seed}")
    return row
