"""The V1 results page data must reproduce the figures published at the V1 launch.

The launch page (datamermaid.org, "Understanding the model for image
classification") quotes these numbers, and pages/v1/ shows the same results in
more detail. A re-export that moves any of them publishes a different result.
"""

import csv
import unittest

from support.paths import REPO_ROOT

DATA = REPO_ROOT / "pages" / "v1" / "data"


def rows(name: str) -> list[dict[str, str]]:
    with open(DATA / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def pct(value: str) -> float:
    return round(100 * float(value), 1)


class LaunchFiguresTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = {(r["site"], r["space"]): r for r in rows("summary")}
        cls.training = {r["key"]: int(r["value"]) for r in rows("training_summary")}

    def test_coralnet_category_accuracy(self):
        top = self.summary[("coralnet", "top")]
        self.assertEqual((int(top["points"]), int(top["sources"])), (161927, 106))
        self.assertEqual((pct(top["v1_accuracy"]), pct(top["beta_accuracy"])), (68.3, 54.8))
        self.assertEqual((pct(top["diff_lo"]), pct(top["diff_hi"])), (9.0, 18.9))

    def test_coralnet_source_wins(self):
        top = self.summary[("coralnet", "top")]
        wins = (top["v1_better_sources"], top["beta_better_sources"], top["tied_sources"])
        self.assertEqual(tuple(map(int, wins)), (81, 20, 5))

    def test_coralnet_shared_label_accuracy(self):
        shared = self.summary[("coralnet", "model_shared")]
        self.assertEqual((pct(shared["v1_accuracy"]), pct(shared["beta_accuracy"])), (54.0, 41.8))

    def test_coralnet_cover_error(self):
        top = self.summary[("coralnet", "top")]
        self.assertEqual((pct(top["v1_cover_error"]), pct(top["beta_cover_error"])), (1.1, 3.8))

    def test_coralnet_category_f1(self):
        f1 = {r["category"]: r for r in rows("per_category") if r["site"] == "coralnet"}
        self.assertEqual(len(f1), 11)
        self.assertTrue(all(float(r["v1_f1"]) > float(r["beta_f1"]) for r in f1.values()))
        hard, soft = f1["Hard coral"], f1["Soft coral"]
        self.assertEqual((pct(hard["beta_f1"]), pct(hard["v1_f1"])), (81.9, 91.9))
        self.assertEqual((pct(soft["beta_f1"]), pct(soft["v1_f1"])), (47.6, 76.7))

    def test_calibration_gap(self):
        ece = {
            r["model"]: pct(r["ece"])
            for r in rows("calibration_summary")
            if r["site"] == "coralnet" and r["kind"] == "top"
        }
        self.assertEqual(ece, {"v1": 8.6, "beta": 21.6})

    def test_share_kept_at_90_percent_category_accuracy(self):
        kept = {
            r["model"]: round(100 * float(r["coverage"]))
            for r in rows("operating_points")
            if r["scenario"] == "Top-level selective accuracy ≥ 90% (category score)"
            and r["model"] in ("v1", "beta")
        }
        self.assertEqual(kept, {"v1": 53, "beta": 17})

    def test_mermaid_holdout(self):
        top = self.summary[("mermaid", "top")]
        self.assertEqual((int(top["points"]), int(top["sources"])), (4392, 5))
        self.assertEqual((pct(top["v1_accuracy"]), pct(top["beta_accuracy"])), (54.7, 65.2))
        self.assertLess(float(top["diff_lo"]), 0)
        self.assertGreater(float(top["diff_hi"]), 0)

    def test_training_data(self):
        self.assertEqual(self.training["mermaid_training_projects"], 47)
        self.assertEqual(self.training["mermaid_holdout_projects"], 5)
        self.assertEqual(self.training["mermaid_training_points"], 242793)
        self.assertEqual(self.training["labels"], 80)
        self.assertEqual(len(rows("training_labels")), 80)


if __name__ == "__main__":
    unittest.main()
