import itertools
import unittest
import numpy as np
from experiment import ROOT, read_json
from instance import Instance, generate
from run import DATA, simulate


class KnapsackTests(unittest.TestCase):
    def test_generation_and_repair(self):
        self.assertEqual(generate(), read_json(ROOT/"items.json"))
        rng = np.random.default_rng(9)
        damaged = rng.random((300,36)) < .7
        fixed = DATA.repair(damaged)
        self.assertTrue(np.all(DATA.violations(fixed) == 0))
        np.testing.assert_array_equal(DATA.repair(fixed), fixed)
        self.assertTrue(np.all(DATA.violations(DATA.random_feasible(rng, 300)) == 0))

    def test_dp_by_enumeration(self):
        d = generate()
        d.update(items=d["items"][:9], capacity=18)
        inst = Instance(d)
        bits = np.array(list(itertools.product([False, True], repeat=9)))
        vals, bad = inst.assess(bits)
        self.assertEqual(inst.optimum(), max(vals[bad == 0]))

    def test_solution_and_budget(self):
        c = dict(read_json(ROOT/"config.json"), generations=2)
        for m in c["methods"]:
            r, _, sol = simulate(m, np.random.default_rng(9), c)
            x = np.zeros((1,36), dtype=bool)
            x[0, sol["items"]] = True
            score, bad = DATA.assess(x)
            self.assertEqual(bad[0], 0)
            self.assertEqual(score[0], r["score"])
            self.assertLessEqual(score[0], DATA.optimum())
            self.assertEqual(r["evaluations"], 3*c["population"])
