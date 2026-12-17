"""Audit training features, masks, split commitments and checkpoint compatibility."""
from unittest import TestCase
import numpy as np
from atomfab_gym.environments.lattice import Lattice
from .collect import KEYS
from .design import OUT, SEEDS, TARGETS, VALID, parity, plans, training, validation_plans
from .evaluate import model, draw, val_seeds
from .policy import features, GOAL, WIDTH
from .benchmark import observation
from .references import _static


class SharedNetworkTests(TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(OUT / f"buffers/{SEEDS[0]}.npz") as data:
            cls.data=dict(data)

    def state(self,i):
        return {k:self.data[k][i] for k in KEYS} | {
            k:self.data[k] for k in ("protected","site_rates","neighbors")}

    def test_training_splits(self):
        lat=Lattice(3,2)
        goals={t for t,d in training()}
        self.assertEqual(len(goals),50)
        self.assertEqual(goals & set(TARGETS.values()),{TARGETS["A1"],TARGETS["A2"]})
        for goal,d in training()+[(t,3) for t in VALID.values()]:
            degree=lat.adj[np.ix_(goal,goal)].sum(0)
            self.assertLess(max(degree),3)
            self.assertGreaterEqual(sum(degree),4)
            self.assertEqual((parity(lat,goal)+d)%2,0)
        for k in ("A1","A2"):
            self.assertEqual(parity(lat,TARGETS[k]),0)
        for k in ("C1","C2"):
            self.assertLess(lat.adj[np.ix_(TARGETS[k],TARGETS[k])].sum(),4)

    def test_integrity(self):
        self.assertEqual(set(draw()),set(plans()))

    def test_goal_removal(self):
        for i in range(0,8192,127):
            obs=self.state(i)
            x,mask=features(obs)
            blind,_=features(obs,True)
            x[:,GOAL]=0
            np.testing.assert_array_equal(x,blind)
            replacement=dict(obs,target_si=np.roll(obs["target_si"],1,axis=1))
            np.testing.assert_array_equal(features(replacement,True)[0],blind)

    def test_mask_and_progress(self):
        agent=model(SEEDS[0])
        for i in range(0,8192,47):
            obs=self.state(i)
            x,mask=features(obs)
            self.assertEqual(x.shape,(36,WIDTH))
            self.assertTrue(mask[agent(obs)])
            a=self.data["action"][i]
            if self.data["event"][i]=="exchange":
                # The simulator logs delta as after minus before.
                self.assertAlmostEqual(x[a,27],-.18*self.data["delta"][i],places=6)

    def test_no_absolute_site_semantics(self):
        rng=np.random.default_rng(7443)
        for i in range(0,1000,59):
            obs=self.state(i)
            perm=rng.permutation(24).astype(np.int32)
            ix=np.argsort(perm)
            renamed={k:obs[k][ix] for k in ("si_at_site","protected","atom_at_site","site_rates")}
            renamed.update(target_si=obs["target_si"][:,ix],neighbors=perm[obs["neighbors"][ix]])
            np.testing.assert_allclose(features(obs)[0],features(obs | renamed)[0],atol=2e-7)

    def test_silicon_slots(self):
        policy=model(SEEDS[0])
        for case in ("trimer","A1","ring"):
            p=plans()[case]
            start=list(range(len(p.structure.target)))
            obs=observation(_static(p),p,start)
            _,mask=features(obs)
            self.assertEqual(len(mask),9*len(start))
            self.assertTrue(mask[policy(obs)])
            obs["budget"][1]=1
            obs["action_mask"].reshape(-1,3)[:,1:]=0
            self.assertEqual(policy(obs)%3,0)

    def test_unchanged_targets_and_hybrid_traces(self):
        val=set(s for k in validation_plans() for s in val_seeds(k))
        for seed in SEEDS:
            with np.load(OUT / f"buffers/{seed}.npz") as b:
                np.testing.assert_array_equal(b["target_si"],b["next_target_si"])
                self.assertFalse(val.intersection(map(int,b["root"])))
                self.assertEqual(len(np.unique(b["index"])),50)
                self.assertTrue(b["action_mask"][np.arange(len(b["action"])),b["action"]].all())
                np.testing.assert_array_equal(b["relaxation_fs"],np.isin(b["event"],["exchange","unintended"]))
