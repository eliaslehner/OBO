"""Measure callbacks separately on identical recorded hybrid reset observations."""
import csv
from time import perf_counter
import numpy as np
from .design import OUT, SEEDS, plans
from .references import load_controllers, _static
from .evaluate import records, model


def observation(static, p, initial):
    # At reset persistent Si are sorted by site. Carbon IDs never enter any
    # of these controllers. Use the same assignment as the public interface.
    n = len(static["neighbors"])
    silicon = np.isin(np.arange(n),initial)
    order = np.r_[initial, np.flatnonzero(~silicon)]
    valid = np.zeros((p.si_slots,3),bool)
    valid[:len(initial)] = ~(silicon | static["protected"].astype(bool))[static["neighbors"][initial]]
    return dict(static, si_at_site=silicon.astype(np.int8),atom_at_site=np.argsort(order).astype(np.int32),
                action_mask=np.repeat(valid.ravel(),3).astype(np.int8),
                budget=np.array([p.settings.actions,p.settings.exposure],np.int32))


def measure():
    for case,p in plans().items():
        panel = {f"agent-{s}":model(s) for s in SEEDS} | load_controllers(p)
        static = _static(p)
        obs = []
        for groups in records(case):
            public = observation(static,p,groups[0]["row"]["initial"])
            for g in groups:
                for key in g["labels"]:
                    if key!="random" and panel[key](public)!=g["row"]["frames"][1]["action"]:
                        raise ValueError(f"{case} {key} reset mismatch")
            obs.append(public)
            if len(obs)==128:
                break
        for key,controller in panel.items():
            timings = []
            for _ in range(5):
                start = perf_counter()
                for state in obs:
                    controller(state)
                timings.append(perf_counter()-start)
            name,_,fit=key.partition("-")
            yield case,name,int(fit or 0),len(obs),float(np.median(timings))
        print(case,flush=True)


if __name__=="__main__":
    with (OUT/"benchmark.csv").open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow("case method fit decisions seconds".split())
        writer.writerows(measure())
