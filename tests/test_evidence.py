"""Fast checks against archived transitions. No GPU or environment stepping."""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import unittest
from urllib.parse import unquote
from xml.etree import ElementTree

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "submission/source"
EXP = ROOT / "research/original/results/experiment7"
sys.path[:0] = [str(SRC), str(ROOT / "scripts")]
import c1
from policy import Policy


def read(path):
    return json.loads(path.read_bytes())


class PolicyTests(unittest.TestCase):
    def test_decisions_from_training_observations(self):
        plan = read(SRC / "training.json")
        checkpoint = SRC / plan["checkpoint"]
        self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).hexdigest(), plan["checkpoint_sha256"])
        model = Policy.load(checkpoint)
        self.assertEqual(sum(m.size for m in model.weights), 2592)
        with np.load(EXP / "buffers/7103.npz", allow_pickle=False) as data:
            states = dict(data)
        for i, action in zip([0,1,7,100,8191], [4,4,34,24,22]):
            obs = {k:v if k in ("protected","neighbors","site_rates") else v[i] for k,v in states.items()}
            self.assertTrue(obs["action_mask"][action])
            self.assertEqual(model(obs), action)

    def test_mask_and_ties(self):
        model = Policy.load(SRC / "combined-7103-2048.npz")
        features = np.zeros((36,48), dtype=np.float32)
        mask = np.zeros(36, dtype=bool)
        with self.assertRaises(ValueError):
            model.decide(features, mask)
        mask[[12,21]] = True
        self.assertEqual(model.decide(features, mask), 12)
        mask[12] = False
        self.assertEqual(model.decide(features, mask), 21)

    def test_reward(self):
        # Load the original pure function without importing the optional simulator.
        src = ast.parse((SRC / "fabrication_policy.py").read_text(encoding="utf-8"))
        reward, = [f for f in src.body if isinstance(f, ast.FunctionDef) and f.name == "reward"]
        env = {}
        exec(compile(ast.Module(body=[reward],type_ignores=[]),"reward","exec"),env)
        score = env["reward"]
        self.assertAlmostEqual(score(True, -1, False, 2), 1.17)
        self.assertAlmostEqual(score(False, 1, True, 3), -1.245)
        self.assertAlmostEqual(score(False, 0, False, 1), -.015)

    def test_split(self):
        split = read(EXP / "split.json")
        train = {tuple(r["sites"]) for r in split["train"]}
        valid = set(map(tuple, split["validation"].values()))
        self.assertEqual((len(train),len(valid)),(50,4))
        self.assertTrue(train.isdisjoint(valid))
        self.assertEqual({r["displacement"] for r in split["train"]}, {2,3,4})
        for case in ("C1","C2"):
            self.assertNotIn(tuple(split["test"][case]),train | valid)
        self.assertEqual(read(EXP / "holdout.json")["roots"]["C1"],7342332798894398940)

    def test_cuda_record(self):
        record = read(ROOT / "evaluation/gpu-prefix.json")
        log = read(EXP / "checkpoints/7103.json")
        self.assertEqual(record["checkpoints_sha256"],
                         {f"{r['method']}-7103-128.npz":r["sha256"] for r in log if r["updates"]==128})
        self.assertEqual(record["buffer_sha256"],read(EXP/"buffers/7103.json")["sha256"])
        self.assertEqual(record["trainer_sha256"],hashlib.sha256(
            (ROOT / "research/original/atomfab/hackathon/experiment7/train.py").read_bytes()).hexdigest())

    def test_recount_and_web_records(self):
        files = dict(c1.outputs())
        for path, value in files.items():
            self.assertEqual(value,path.read_text(encoding="utf-8"))
        results = files[ROOT / "evaluation/c1.csv"]
        self.assertIn("policy,4000,200,3541,88.525,95.0625,370,9.25,9.9445,6.0415",results)
        self.assertIn("dose_aware,4000,200,3531,88.275,95.9875,469,11.725,7.86875,3.87225",results)


class PublicationTests(unittest.TestCase):
    def test_readme(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotRegex(text,r"[#·]")
        for path in (ROOT / "assets").glob("*.svg"):
            ElementTree.parse(path)
        for row in read(ROOT / "web/c1.json")["results"]:
            self.assertTrue(all(v in text for v in row[2:]), row)

    def test_links(self):
        documents = [*ROOT.glob("*.md"), *ROOT.glob("*/*.md")]
        notebook = ROOT / "submission/OBO.ipynb"
        for path in [*documents,notebook]:
            if path == notebook:
                text = "\n".join("".join(c["source"]) for c in read(path)["cells"] if c["cell_type"]=="markdown")
            else:
                text = path.read_text(encoding="utf-8")
            links = re.findall(r"\]\(([^ )]+)",text)
            links.extend(re.findall(r'(?:srcset|src)="([^"]+)"', text))
            for link in links:
                if link.startswith(("https://","http://","#")):
                    continue
                target = (path.parent / unquote(link.split("#")[0])).resolve()
                self.assertTrue(target.is_relative_to(ROOT) and target.exists(), (path,link))

    def test_release_hashes(self):
        manifest = (ROOT / "evaluation/SHA256SUMS").read_text(encoding="utf-8")
        for line in manifest.splitlines():
            checksum, name = line.split("  ", 1)
            with self.subTest(asset=name):
                self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(),checksum)

    def test_media(self):
        srt = (ROOT / "submission/AtomFab-Overview.srt").read_text(encoding="utf-8")
        bundle = (ROOT / "web/site.js").read_text(encoding="utf-8")
        self.assertIn(srt.strip().replace("\n",r"\n"),bundle)
        self.assertNotIn("Reverb-TTS",bundle)
        self.assertTrue((ROOT/"submission/AtomFab-Overview.mp4").stat().st_size>100_000)
        self.assertTrue((ROOT/"submission/AtomFab-Hackathon-Summary.pdf").read_bytes().startswith(b"%PDF"))
