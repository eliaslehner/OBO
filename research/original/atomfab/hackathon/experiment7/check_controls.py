"""Audit commands of archived planning models on the recorded hybrid pre-action states.

This checks the use of historical tables and the persistent slot mapping.
It never calls a simulator or substitutes an event for an observed transition.
"""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .references import _static, load_controllers
from .design import plans, OUT
from .evaluate import records


def verify_case(case):
    p=plans()[case]
    controls=load_controllers(p)
    obs=_static(p)
    checks={k:0 for k in ("exp3","exp6","dp")}
    ids=np.arange(24)
    for groups in records(case):
        for g in groups:
            labels=set(g["labels"]).intersection(checks)
            if not labels:
                continue
            frames=g["row"]["frames"]
            for before,after in zip(frames,frames[1:]):
                sites=before["sites_by_slot"]
                si=np.zeros(24,np.int8)
                si[sites]=1
                atom=np.empty(24,np.int32)
                atom[sites]=np.arange(len(sites))
                atom[si==0]=ids[len(sites):]
                b=before["remaining_exposure"]
                legal=np.zeros((6,3),bool)
                legal[:len(sites)]=(si | obs["protected"])[obs["neighbors"][sites]]==0
                mask=legal[:,:,None] & (np.arange(1,4)<=b)
                obs.update(si_at_site=si,atom_at_site=atom,budget=np.array([before["remaining_actions"],b]),
                           action_mask=mask.ravel().astype(np.int8))
                for label in labels:
                    if controls[label](obs)!=after["action"]:
                        raise ValueError(f"{label} command mismatch in {case}")
                    checks[label]+=1
    print(case,checks,flush=True)
    return dict(case=case,episodes=p.episodes,**checks)


if __name__=="__main__":
    with ProcessPoolExecutor(3) as pool:
        rows=list(pool.map(verify_case,plans()))
    with (OUT/"references/decision_checks.csv").open("w",newline="") as file:
        w=csv.DictWriter(file,rows[0].keys())
        w.writeheader()
        w.writerows(rows)
