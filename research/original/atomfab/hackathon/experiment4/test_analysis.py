import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .analysis import FACTORS, LABELS, save, summarize


def _episode(seed, win, dose):
    initial = [3, 11, 12, 14] if seed == 7 else [3, 10, 12, 13]
    final = [3, 11, 12, 13] if win else initial
    frames = [dict(sites=initial, sites_by_slot=initial[::-1], exposure=0),
              dict(sites=final, exposure=dose, event="unintended" if win else "damage")]
    metrics = dict(valid=True, invalid_actions=0, protected_violations=0, exact_completion=win,
                   termination="complete" if win else "synthetic_damage", damage_events=int(not win),
                   accuracy_pct=100 if win else 75, exposure=dose, actions=1)
    return dict(episode_seed=seed, initial=initial, frames=frames, final=final, metrics=metrics)


def _records():
    for i, factor in enumerate(FACTORS):
        for seed in (7, 8):
            wins = i if seed == 7 else 4 - i
            runs = {name: _episode(seed, False, 2) for name in LABELS}
            for fit in range(1, 6):
                runs[f"learned-{fit}"] = _episode(seed, fit <= wins, 3 if fit <= wins else 1)
            yield dict(factor=factor, runs=runs)


def _find(rows, factor="all", **keys):
    return next(r for r in rows if r["factor"] == factor and r["method"] == "learned"
                and all(r[k] == v for k, v in keys.items()))


class AnalysisTests(unittest.TestCase):
    def test_paired_scenario_intervals_and_failed_costs(self):
        # Within each seed, 10 of 25 learned builds succeed across all rates.
        # Splitting either the fits or the rates would widen the pooled interval.
        tables = summarize(_records(), .1)
        row = _find(tables["summary"])
        self.assertEqual((row["scenarios"], row["trials"], row["complete"], row["damage"]),
                         (2, 50, 20, 30))
        for key in ("exposure", "low_exposure", "high_exposure"):
            self.assertAlmostEqual(row[key], 1.8)
        self.assertAlmostEqual(row["amortized_exposure"], 2.12)
        self.assertAlmostEqual(row["high_amortized_exposure"], 2.12)
        planner = next(r for r in tables["summary"] if r["method"] == "planner")
        self.assertEqual(planner["amortized_exposure"], planner["exposure"])
        self.assertAlmostEqual(row["utility"], .22)
        pair = _find(tables["contrasts"], reference="planner_two")
        for key in ("delta_pp", "low_pp", "high_pp"):
            self.assertAlmostEqual(pair[key], 40)
        self.assertAlmostEqual(pair["high_damage_pp"], -40)
        self.assertAlmostEqual(pair["low_utility"], .42)
        first = _find(tables["contrasts"], 0., reference="planner_two")
        self.assertEqual((first["low_pp"], first["high_pp"]), (0., 80.))
        empty = _find(tables["site11"], initial_11="empty")
        self.assertEqual((empty["trials"], empty["indirect_complete"]), (25, 10))
        self.assertEqual(_find(tables["per_fit"], agent="learned-5")["complete"], 0)

    def test_reject_incomplete_and_duplicate_panels(self):
        rows = list(_records())
        for invalid in ([], rows[:-1], rows[2:], [*rows, rows[0]]):
            with self.assertRaises(ValueError):
                summarize(invalid, .01)
        del rows[-1]["runs"]["learned-1"]
        with self.assertRaises(ValueError):
            summarize(rows, .01)

    def test_reject_slot_drift_and_inconsistent_terminals(self):
        for change in ("seed", "slots", "final", "valid", "complete"):
            rows = list(_records())
            trial = rows[-1]["runs"]["oracle"]
            if change == "seed":
                trial["episode_seed"] += 1
            elif change == "slots":
                trial["frames"][0]["sites_by_slot"].reverse()
            elif change == "final":
                trial["final"] = trial["frames"][-1]["sites"] = [3, 11, 12, 13]
            elif change == "valid":
                trial["metrics"]["valid"] = False
            else:
                trial["metrics"]["exact_completion"] = True
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize(rows, .01)

    def test_csv_and_order_invariance(self):
        with TemporaryDirectory() as out:
            tables = save(reversed(list(_records())), out, .01)
            self.assertEqual(tables, summarize(_records(), .01))
            for name, rows in tables.items():
                with (Path(out) / f"{name}.csv").open() as file:
                    self.assertEqual(len(list(csv.DictReader(file))), len(rows))
