"""Check statistical units and accounting in the supplemental archived analysis."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("metric_supplement", ROOT / "scripts/tools/metric_supplement.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class MetricSupplement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arrays, cls.cases, cls.ids, params, _ = module.load()
        cls.report = module.analyze(cls.arrays, cls.cases, params)

    def test_subset_means_reconstruct_full_benchmark(self):
        self.assertEqual(len(set(self.ids)), 512)
        for model in module.MODELS:
            subsets = self.report["models"][model]["subsets"]
            self.assertEqual(subsets["empty"]["n_images"], 24)
            self.assertEqual(subsets["nonempty"]["n_images"], 488)
            weighted = sum(np.array(subsets[s]["mean"]) * subsets[s]["n_images"]
                           for s in ["empty", "nonempty"]) / 512
            np.testing.assert_allclose(weighted, subsets["all"]["mean"], atol=1e-12, rtol=0)

    def test_paired_units_and_gain_agree_with_overall_table(self):
        for row in self.report["paired"]:
            self.assertEqual(row["wins"] + row["ties"] + row["losses"], 512)
            j = module.KEYS.index(row["metric"])
            models = self.report["models"]
            difference = (models["bcfxnet"]["subsets"]["all"]["mean"][j]
                          - models[row["comparator"]]["subsets"]["all"]["mean"][j])
            self.assertAlmostEqual(row["mean_gain_pp"], difference * 100, places=10)

    def test_seed_sd_is_not_image_sd(self):
        # Images vary greatly, but two identical seed runs must have zero seed SD.
        values = np.array([[[0.], [1.]], [[0.], [1.]]])
        stats = module.summarize(values)
        self.assertEqual(stats["mean"], [.5])
        self.assertEqual(stats["sd"], [0.])
        self.assertIsNone(module.summarize(values[:1])["sd"])

    def test_distribution_quantiles_and_coverage(self):
        for model in module.MODELS:
            row = self.report["models"][model]
            quantiles = np.array([row["quantiles"][q] for q in ["p10", "q1", "median", "q3", "p90"]])
            self.assertTrue(np.all(np.diff(quantiles, axis=0) >= 0))
            self.assertEqual(sum(s["n_images"] for s in row["scenarios"].values()), 512)
            self.assertTrue(all(0 <= n <= 512 for n in row["below_080"]))


if __name__ == "__main__":
    unittest.main()
