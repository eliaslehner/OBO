"""Fast checks of the isolated-Si calculation without loading JAX MD."""
import unittest

import numpy as np
from scipy.linalg import expm

from .mechanism import START, TARGET, cross_sections, dwell, generator, spillover


class PhysicalMechanisms(unittest.TestCase):
    def test_voltage_and_selectivity(self):
        rows = cross_sections()
        self.assertAlmostEqual(rows[0]["selectivity"], 149.75, places=2)
        self.assertAlmostEqual(rows[-1]["selectivity"], 42.53, places=2)
        self.assertTrue(np.all(np.diff([r["selectivity"] for r in rows]) < 0))
        for r in spillover():
            if r["dx_A"] == 0:
                ratio = r["direct_selectivity"] + r["indirect_selectivity"]
                self.assertAlmostEqual(ratio, rows[r["keV"]-55]["selectivity"])
                self.assertGreater(r["direct_selectivity"], r["indirect_selectivity"])
                self.assertGreater(r["synth_both"], r["synth_sensitive"])

    def test_conservation_and_absorption(self):
        for kev in (55, 60):
            q = generator(kev)
            self.assertEqual(q.shape, (49, 49))
            np.testing.assert_allclose(q.sum(axis=1), 0., atol=1e-14)
            np.testing.assert_array_equal(q[-1], 0.)
            self.assertTrue(np.all((q - np.diag(q.diagonal())) >= 0))
            rows = [dwell(q, t) for t in (1, 5, 10)]
            for key in ("p_knock_on", "p_post_knock_on", "p_multiple", "p_back_jump"):
                self.assertTrue(np.all(np.diff([r[key] for r in rows]) > 0))
            for r in rows:
                self.assertAlmostEqual(r["p_no_event"] + r["p_first_aimed"]
                                       + r["p_first_other"] + r["p_first_ko"], 1.)
                self.assertAlmostEqual(r["p_first_aimed"]/r["p_first_ko"], q[START, TARGET]/q[START, -1])

    def test_two_event_paths(self):
        # Independent count-augmented chain. The first jump enters a branch,
        # the second is absorbed according to its mark.
        q = generator()
        dest = np.flatnonzero(q[START, :-1] > 0)
        marks = np.zeros((8, 8))
        marks[0, 1:4], marks[0, 4] = q[START, dest], q[START, -1]
        for i, site in enumerate(dest, 1):
            marks[i, 5] = q[site, -1]
            marks[i, 6] = q[site, START] if site == TARGET else 0
            marks[i, 7] = -q[site, site] - marks[i].sum()
        np.fill_diagonal(marks, -marks.sum(axis=1))
        for t in (0., .5, 1., 5., 10., 15.):
            predicted = dwell(q, t)
            p = expm(marks*t)[0]
            self.assertAlmostEqual(predicted["p_back_jump"], p[6])
            self.assertAlmostEqual(predicted["p_multiple"], p[5:].sum())
            self.assertAlmostEqual(predicted["p_multiple_exchanges"], p[6:].sum())


if __name__ == "__main__":
    unittest.main()
