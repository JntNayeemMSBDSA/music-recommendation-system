from __future__ import annotations

import unittest
from types import SimpleNamespace

import pandas as pd

from music_recommender.recommend import hybrid_recommendations, popularity_ranking


class FakeModel:
    def __init__(self, scores):
        self.scores = scores

    def predict(self, user_id, song_id):
        return SimpleNamespace(est=self.scores[song_id])


class RecommendationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.interactions = pd.DataFrame(
            {
                "user_id": ["u1", "u2", "u2", "u3", "u3"],
                "song_id": ["s1", "s2", "s3", "s2", "s4"],
                "play_count": [2, 4, 3, 2, 5],
                "title": ["One", "Two", "Three", "Two", "Four"],
                "release": ["R1", "R2", "R3", "R2", "R4"],
                "artist_name": ["Artist X", "Artist A", "Artist A", "Artist A", "Artist B"],
                "year": [2001, 2002, 2003, 2002, 2004],
            }
        )

    def test_popularity_ranking_uses_mean_and_support(self) -> None:
        result = popularity_ranking(self.interactions, top_n=2, min_listeners=1)
        self.assertEqual(result.iloc[0]["song_id"], "s4")
        self.assertEqual(len(result), 2)

    def test_hybrid_excludes_seen_items_and_caps_artists(self) -> None:
        user_model = FakeModel({"s2": 5.0, "s3": 4.5, "s4": 4.0})
        svd_model = FakeModel({"s2": 4.0, "s3": 4.0, "s4": 4.0})

        result = hybrid_recommendations(
            self.interactions,
            "u1",
            user_model,
            svd_model,
            top_n=2,
            max_per_artist=1,
            support_penalty=0,
        )

        self.assertEqual(result["song_id"].tolist(), ["s2", "s4"])
        self.assertNotIn("s1", result["song_id"].tolist())
        self.assertEqual(set(result["strategy"]), {"hybrid"})

    def test_unknown_user_falls_back_to_popularity(self) -> None:
        result = hybrid_recommendations(
            self.interactions,
            "new-user",
            FakeModel({}),
            FakeModel({}),
            top_n=2,
        )
        self.assertEqual(set(result["strategy"]), {"popularity"})


if __name__ == "__main__":
    unittest.main()
