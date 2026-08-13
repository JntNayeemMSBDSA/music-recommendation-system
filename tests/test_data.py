from __future__ import annotations

import unittest

import pandas as pd

from music_recommender.data import FilterConfig, prepare_interactions, summarize_interactions


class PrepareInteractionsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.counts = pd.DataFrame(
            {
                "Unnamed: 0": range(6),
                "user_id": ["u1", "u1", "u2", "u2", "u3", "u4"],
                "song_id": ["s1", "s2", "s1", "s2", "s1", "s3"],
                "play_count": [1, 2, 3, 6, 1, 1],
            }
        )
        self.songs = pd.DataFrame(
            {
                "song_id": ["s1", "s2", "s3", "s1"],
                "title": ["One", "Two", "Three", "Duplicate"],
                "release": ["A", "B", "C", "D"],
                "artist_name": ["Artist 1", "Artist 2", "Artist 3", "Other"],
                "year": [2001, 0, 2003, 2004],
            }
        )

    def test_filters_in_recorded_order_and_deduplicates_catalog(self) -> None:
        result = prepare_interactions(
            self.counts,
            self.songs,
            FilterConfig(
                min_user_interactions=2,
                min_song_listeners=2,
                max_play_count=5,
            ),
        )

        self.assertEqual(len(result), 3)
        self.assertEqual(set(result["user_id"]), {"u1", "u2"})
        self.assertEqual(set(result["song_id"]), {"s1", "s2"})
        self.assertNotIn("Unnamed: 0", result.columns)
        self.assertEqual(result.loc[result["song_id"].eq("s1"), "title"].iloc[0], "One")
        self.assertTrue(result.loc[result["song_id"].eq("s2"), "year"].isna().all())

    def test_summary_counts_each_entity(self) -> None:
        result = prepare_interactions(
            self.counts,
            self.songs,
            FilterConfig(
                min_user_interactions=2,
                min_song_listeners=2,
                max_play_count=5,
            ),
        )

        self.assertEqual(
            summarize_interactions(result),
            {"interactions": 3, "users": 2, "songs": 2, "artists": 2},
        )

    def test_rejects_missing_columns(self) -> None:
        with self.assertRaisesRegex(ValueError, "play_count"):
            prepare_interactions(self.counts.drop(columns="play_count"), self.songs)


if __name__ == "__main__":
    unittest.main()
