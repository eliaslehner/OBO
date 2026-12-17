"""Audit every recorded frame. Optionally re-run all learned hybrid paths as blocks arrive."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
import time
from atomfab_gym.environments.lattice import Lattice
from .design import OUT, WORK, now, plans, seeds, sha, write
from .evaluate import filename, LABELS
from .fabrication_policy import BLOCK, PREVIEW, integrity, panel_digest, rerun


def check(row,p,neighbors):
    m = row["metrics"]
    frames = row["frames"]
    sites = frames[0]["sites_by_slot"]
    if (sites != row["initial"] or m["actions"]!=len(frames)-1 or
            m["invalid_actions"] or m["protected_violations"] or
            m["termination"] in ("policy_error","invalid")):
        raise ValueError(f"Malformed row {row['episode_seed']}")
    spent = swaps = 0
    for i,f in enumerate(frames[1:],1):
        a = f["action"]
        slot,pair = divmod(a,9)
        direction,level = divmod(pair,3)
        origin = sites[slot]
        next_site = neighbors[origin][direction]
        spent += level+1
        event = f["event"]
        swapped = event in ("exchange","unintended")
        if (next_site in sites or next_site in p.structure.protected or
              (f["slot"],f["origin"],f["neighbor"],f["requested_site"],f["focus"]) !=
              (slot,origin,direction,next_site,next_site) or
              f["requested_exposure"] != level+1 or f["step_exposure"] != level+1 or
              spent != f["exposure"] or f["remaining_actions"] != p.settings.actions-i or
              f["remaining_exposure"] != p.settings.exposure-spent or
              f["relaxation_fs"] != float(swapped)):
            raise ValueError(f"Disagreement on command {i} at {row['episode_seed']}")
        if swapped:
            landing = f["landing"]
            assert (landing in neighbors[origin] and landing not in sites and
                    landing not in p.structure.protected and (landing==next_site)==(event=="exchange"))
            sites = sites.copy()
            sites[slot] = landing
            swaps += 1
        else:
            assert event in ("miss","damage","unstable") and f["landing"] is None
        assert sites == f["sites_by_slot"] and sorted(sites) == f["sites"]
    assert row["final"] == sorted(sites) and m["exposure"] == spent
    assert m["exact_completion"] == (m["valid"] and tuple(sorted(sites))==p.structure.target)
    return swaps


def audit(case,first,series,p,path,neighbors):
    full,preview = sha256(),sha256()
    counts = Counter()
    with gzip.open(path) as file:
        for i,(seed,line) in enumerate(zip(series,file,strict=True),first):
            rows = {}
            groups = json.loads(line)
            for g in groups:
                r = g["row"]
                assert r["episode_seed"]==seed and r["initial"]==groups[0]["row"]["initial"]
                swaps = check(r,p,neighbors)
                n = len(g["labels"])
                m = r["metrics"]
                counts.update(paths=1, trials=n, commands=m["actions"], decisions=n*m["actions"],
                              swaps=swaps, invalid=n*int(not m["valid"]), damage=n*m["damage_events"])
                for key in g["labels"]:
                    if key in rows:
                        raise ValueError("Duplicate label")
                    rows[key]=r
            assert set(rows)==set(LABELS)
            panel_digest(full,rows,False)
            if i<PREVIEW:
                panel_digest(preview,rows,True)
    result = dict(sha256=sha(path),digest=full.hexdigest(),counts=dict(counts))
    if first==0:
        result["preview"]=preview.hexdigest()
    return result


def job(args):
    case, first, series, hybrid = args
    receipt = WORK / "audit" / f"{case}-{first}.json"
    path = filename(case,first)
    if receipt.exists():
        r = json.loads(receipt.read_text())
        if sha(path)!=r["sha256"]:
            raise ValueError("Archived trajectory changed")
    else:
        r = audit(case,first,series,plans()[case],path,Lattice(3,2).neighbors.tolist())
    if hybrid and "replayed" not in r:
        _,r["replayed"] = rerun((case,first,series,False,r["digest"]))
        r["replayed_utc"] = now()
    write(receipt,r)
    return case,first,r


def process(workers=4, hybrid=False, follow=False):
    draw=integrity()
    pending=[]
    for case,p in plans().items():
        series=seeds(draw["roots"][case],p.episodes)
        pending.extend((case,i,series[i:i+BLOCK],hybrid) for i in range(0,len(series),BLOCK))
    (WORK/"audit").mkdir(exist_ok=True,parents=True)
    results = []
    with ProcessPoolExecutor(workers) as pool:
        while pending:
            available=[j for j in pending if filename(*j[:2]).exists()]
            if not available:
                if not follow:
                    raise FileNotFoundError(filename(*pending[0][:2]))
                time.sleep(10)
                continue
            for record in pool.map(job,available):
                results.append(record)
                if len(results)%10==0:
                    print(now(), len(results), "blocks verified",flush=True)
            pending=[j for j in pending if j not in available]
    digests, counts = {}, {}
    for case in plans():
        current = Counter()
        digests[case] = {}
        for name,first,r in results:
            if name==case:
                current.update(r["counts"])
                current.update(replayed=r.get("replayed",0))
                digests[case][str(first)] = r["digest"]
                if first==0:
                    digests[case]["preview"]=r["preview"]
        counts[case]=dict(current)
    write(OUT/"digests.json",digests)
    write(OUT/"audit.json",dict(cases=counts,trajectories={filename(k,i).name:r["sha256"] for k,i,r in results}))
    print(counts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--follow", action="store_true")
    options=parser.parse_args()
    process(options.workers,options.hybrid,options.follow)
