"""Recommendation and ranking utilities."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any

import pandas as pd

CATALOG_COLUMNS = ["song_id", "title", "release", "artist_name", "year"]


def _require_columns(frame: pd.DataFrame, expected: set[str]) -> None:
    missing = expected.difference(frame.columns)
    if missing:
        raise ValueError(f"interactions is missing columns: {', '.join(sorted(missing))}")


def popularity_ranking(
    interactions: pd.DataFrame,
    *,
    top_n: int = 10,
    min_listeners: int = 100,
) -> pd.DataFrame:
    """Rank well-supported songs by mean play count."""

    if top_n < 1:
        raise ValueError("top_n must be at least 1")

    _require_columns(
        interactions,
        {"user_id", "song_id", "play_count", "title", "artist_name"},
    )
    summary = (
        interactions.groupby("song_id", as_index=False)
        .agg(
            title=("title", "first"),
            artist_name=("artist_name", "first"),
            mean_play_count=("play_count", "mean"),
            listeners=("user_id", "nunique"),
        )
        .loc[lambda frame: frame["listeners"].ge(min_listeners)]
        .sort_values(["mean_play_count", "listeners"], ascending=[False, False])
    )
    return summary.head(top_n).reset_index(drop=True)


def _apply_artist_cap(
    recommendations: pd.DataFrame,
    *,
    top_n: int,
    max_per_artist: int,
) -> pd.DataFrame:
    if max_per_artist < 1:
        raise ValueError("max_per_artist must be at least 1")

    selected: list[int] = []
    artist_counts: dict[str, int] = {}
    for index, row in recommendations.iterrows():
        artist = str(row.get("artist_name", "Unknown"))
        if artist_counts.get(artist, 0) >= max_per_artist:
            continue
        selected.append(index)
        artist_counts[artist] = artist_counts.get(artist, 0) + 1
        if len(selected) == top_n:
            break
    return recommendations.loc[selected].reset_index(drop=True)


def hybrid_recommendations(
    interactions: pd.DataFrame,
    user_id: Any,
    user_model: Any,
    svd_model: Any,
    *,
    top_n: int = 10,
    user_weight: float = 0.7,
    max_per_artist: int = 3,
    support_penalty: float = 1.0,
) -> pd.DataFrame:
    """Blend KNN and SVD scores for songs not previously seen by a user.

    Unknown users fall back to the popularity ranking. The score blend and
    re-ranking defaults are deployment hypotheses and should be tuned online.
    """

    if not 0 <= user_weight <= 1:
        raise ValueError("user_weight must be between 0 and 1")
    if top_n < 1:
        raise ValueError("top_n must be at least 1")

    _require_columns(
        interactions,
        {"user_id", "song_id", "play_count", "title", "artist_name"},
    )
    if user_id not in set(interactions["user_id"]):
        return popularity_ranking(
            interactions,
            top_n=top_n,
            min_listeners=1,
        ).assign(strategy="popularity")

    catalog_columns = [column for column in CATALOG_COLUMNS if column in interactions.columns]
    catalog = interactions.loc[:, catalog_columns].drop_duplicates("song_id", keep="first")
    seen = set(interactions.loc[interactions["user_id"].eq(user_id), "song_id"])
    candidates = catalog.loc[~catalog["song_id"].isin(seen)].copy()

    support = interactions.groupby("song_id")["user_id"].nunique()
    svd_weight = 1.0 - user_weight
    records: list[dict[str, Any]] = []
    for row in candidates.itertuples(index=False):
        song_id = row.song_id
        user_score = float(user_model.predict(user_id, song_id).est)
        svd_score = float(svd_model.predict(user_id, song_id).est)
        listeners = int(support.get(song_id, 1))
        blended = user_weight * user_score + svd_weight * svd_score
        corrected = blended - support_penalty / sqrt(max(listeners, 1))

        record = row._asdict()
        record.update(
            {
                "user_knn_score": user_score,
                "svd_score": svd_score,
                "blended_score": blended,
                "listeners": listeners,
                "score": corrected,
                "strategy": "hybrid",
            }
        )
        records.append(record)

    if not records:
        return pd.DataFrame(columns=[*catalog_columns, "score", "strategy"])

    ranked = pd.DataFrame.from_records(records).sort_values("score", ascending=False)
    return _apply_artist_cap(ranked, top_n=top_n, max_per_artist=max_per_artist)


@dataclass(slots=True)
class ContentRecommender:
    """TF-IDF song similarity index using catalog metadata."""

    catalog: pd.DataFrame
    matrix: Any
    vectorizer: Any

    @classmethod
    def fit(cls, interactions: pd.DataFrame) -> ContentRecommender:
        """Build a sparse content index from title, release, and artist fields."""

        from sklearn.feature_extraction.text import TfidfVectorizer

        _require_columns(
            interactions,
            {"song_id", "title", "release", "artist_name"},
        )
        catalog = (
            interactions.loc[:, ["song_id", "title", "release", "artist_name"]]
            .drop_duplicates("song_id", keep="first")
            .reset_index(drop=True)
        )
        text = (
            catalog[["title", "release", "artist_name"]]
            .fillna("")
            .astype(str)
            .agg(" ".join, axis=1)
        )
        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            strip_accents="unicode",
            ngram_range=(1, 2),
        )
        matrix = vectorizer.fit_transform(text)
        return cls(catalog=catalog, matrix=matrix, vectorizer=vectorizer)

    def recommend(self, song_id: Any, *, top_n: int = 10) -> pd.DataFrame:
        """Return the most similar catalog songs for a known song ID."""

        from sklearn.metrics.pairwise import cosine_similarity

        if top_n < 1:
            raise ValueError("top_n must be at least 1")

        matches = self.catalog.index[self.catalog["song_id"].eq(song_id)].tolist()
        if not matches:
            raise KeyError(f"Unknown song_id: {song_id}")

        index = matches[0]
        scores = cosine_similarity(self.matrix[index], self.matrix).ravel()
        scores[index] = -1.0
        top_indices = scores.argsort()[::-1][:top_n]

        result = self.catalog.iloc[top_indices].copy()
        result["similarity"] = scores[top_indices]
        return result.reset_index(drop=True)
