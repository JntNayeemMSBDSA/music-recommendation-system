"""Data loading, schema validation, and interaction filtering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

COUNT_COLUMNS = {"user_id", "song_id", "play_count"}
SONG_COLUMNS = {"song_id", "title", "release", "artist_name", "year"}


@dataclass(frozen=True, slots=True)
class FilterConfig:
    """Filtering thresholds used in the recorded experiment."""

    min_user_interactions: int = 90
    min_song_listeners: int = 120
    max_play_count: int = 5

    def __post_init__(self) -> None:
        if self.min_user_interactions < 1:
            raise ValueError("min_user_interactions must be at least 1")
        if self.min_song_listeners < 1:
            raise ValueError("min_song_listeners must be at least 1")
        if self.max_play_count < 1:
            raise ValueError("max_play_count must be at least 1")


def _require_columns(frame: pd.DataFrame, expected: set[str], name: str) -> None:
    missing = expected.difference(frame.columns)
    if missing:
        columns = ", ".join(sorted(missing))
        raise ValueError(f"{name} is missing required columns: {columns}")


def _drop_exported_index(frame: pd.DataFrame) -> pd.DataFrame:
    unnamed = [column for column in frame.columns if str(column).startswith("Unnamed:")]
    return frame.drop(columns=unnamed) if unnamed else frame


def load_and_prepare(
    data_dir: str | Path,
    config: FilterConfig | None = None,
) -> pd.DataFrame:
    """Load the two project CSV files and return filtered interactions."""

    directory = Path(data_dir)
    count_path = directory / "count_data.csv"
    song_path = directory / "song_data.csv"

    missing = [path.name for path in (count_path, song_path) if not path.is_file()]
    if missing:
        names = ", ".join(missing)
        raise FileNotFoundError(f"Missing data file(s) in {directory.resolve()}: {names}")

    counts = pd.read_csv(count_path)
    songs = pd.read_csv(song_path)
    return prepare_interactions(counts, songs, config=config)


def prepare_interactions(
    counts: pd.DataFrame,
    songs: pd.DataFrame,
    config: FilterConfig | None = None,
) -> pd.DataFrame:
    """Validate, join, and filter raw user-song interactions.

    Filtering order matches the recorded experiment: user activity first, song
    support second, and the play-count cap last.
    """

    settings = config or FilterConfig()
    counts = _drop_exported_index(counts.copy())
    songs = _drop_exported_index(songs.copy())

    _require_columns(counts, COUNT_COLUMNS, "count_data")
    _require_columns(songs, SONG_COLUMNS, "song_data")

    counts = counts.loc[:, sorted(COUNT_COLUMNS)]
    songs = songs.loc[:, sorted(SONG_COLUMNS)].drop_duplicates("song_id", keep="first")

    counts["play_count"] = pd.to_numeric(counts["play_count"], errors="raise")
    interactions = counts.merge(songs, on="song_id", how="left", validate="many_to_one")

    user_activity = interactions.groupby("user_id")["song_id"].transform("size")
    interactions = interactions.loc[user_activity.ge(settings.min_user_interactions)].copy()

    listener_counts = interactions.groupby("song_id")["user_id"].nunique()
    supported_songs = listener_counts[listener_counts.ge(settings.min_song_listeners)].index
    interactions = interactions.loc[interactions["song_id"].isin(supported_songs)].copy()

    interactions = interactions.loc[
        interactions["play_count"].between(0, settings.max_play_count, inclusive="both")
    ].copy()

    # Year zero denotes unknown in the source metadata; keep the song and mark the year missing.
    interactions.loc[interactions["year"].le(0), "year"] = pd.NA
    return interactions.reset_index(drop=True)


def summarize_interactions(interactions: pd.DataFrame) -> dict[str, int]:
    """Return the core data profile used in documentation and the CLI."""

    _require_columns(
        interactions,
        {"user_id", "song_id", "artist_name"},
        "interactions",
    )
    return {
        "interactions": int(len(interactions)),
        "users": int(interactions["user_id"].nunique()),
        "songs": int(interactions["song_id"].nunique()),
        "artists": int(interactions["artist_name"].nunique()),
    }
