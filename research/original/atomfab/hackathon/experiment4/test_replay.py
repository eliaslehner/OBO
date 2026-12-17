"""Small checks for archived paths, shared decisions and the offline viewer."""
import unittest
from unittest.mock import patch

from y_lab.contract import planner_two
from .environment import episode, make_env, plan
from .report import compact
from .run import expand
from .verify import replay_path


class ReplayTests(unittest.TestCase):
    def test_require_exactly_one_path_per_policy(self):
        with patch("experiment4.run.LABELS", ["A", "B"]):
            first = dict(labels=["A"], row={})
            pair = dict(labels=["A", "B"], row={})
            for bad in ([first], [pair, first]):
                with self.assertRaises(ValueError):
                    expand(1., bad)
            runs = expand(1., [pair])["runs"]
            self.assertIs(runs["A"], runs["B"])

    def test_decisions_relaxation_and_viewer(self):
        with make_env(.75) as env:
            declaration = plan(1)
            row = episode(env, declaration, planner_two, 71)
            for step in row["frames"][1:]:
                step["relaxation_fs"] = float(step["landing"] is not None)
            policies = {"A": planner_two, "B": planner_two}
            self.assertEqual(len(compact(row)[1]), row["metrics"]["actions"])
            replay_path(env, declaration, policies, ["A", "B"], row)
            row["frames"][1]["action"] += 1
            with self.assertRaisesRegex(ValueError, "Invalid trial"):
                replay_path(env, declaration, policies, ["A", "B"], row)
            row["frames"][1]["action"] -= 1
            row["frames"][1]["relaxation_fs"] = 2.
            with self.assertRaisesRegex(ValueError, "Invalid relaxation"):
                replay_path(env, declaration, policies, ["A", "B"], row)
            row["frames"][1]["sites"] = []
            with self.assertRaisesRegex(ValueError, "lost a site"):
                compact(row)
