from __future__ import annotations

import unittest
from math import sqrt
from types import SimpleNamespace

from music_recommender.evaluation import evaluate_ranking


class FakeModel:
    def test(self, testset):
        values = [
            ("u1", "s1", 2.0, 2.0),
            ("u1", "s2", 2.0, 1.0),
            ("u2", "s1", 1.0, 2.0),
        ]
        return [
            SimpleNamespace(uid=uid, iid=iid, r_ui=actual, est=estimate)
            for uid, iid, actual, estimate in values
        ]


class EvaluationTests(unittest.TestCase):
    def test_macro_ranking_metrics_and_rmse(self) -> None:
        metrics = evaluate_ranking(FakeModel(), [("placeholder", "item", 1.0)], k=2)

        self.assertAlmostEqual(metrics["rmse"], sqrt(2 / 3))
        self.assertAlmostEqual(metrics["precision_at_k"], 0.5)
        self.assertAlmostEqual(metrics["recall_at_k"], 0.25)
        self.assertAlmostEqual(metrics["f1_at_k"], 1 / 3)

    def test_rejects_empty_predictions(self) -> None:
        model = SimpleNamespace(test=lambda _: [])
        with self.assertRaisesRegex(ValueError, "no predictions"):
            evaluate_ranking(model, [("u", "s", 1.0)])


if __name__ == "__main__":
    unittest.main()
