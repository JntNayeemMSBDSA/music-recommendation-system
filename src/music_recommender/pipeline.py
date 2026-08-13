"""Command-line entry point for data inspection and recommendation generation."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import load_and_prepare, summarize_interactions
from .models import fit_svd, fit_user_knn, split_interactions
from .recommend import hybrid_recommendations, popularity_ranking


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing count_data.csv and song_data.csv.",
    )
    parser.add_argument(
        "--user-id",
        help="Known raw user ID. If omitted, only popularity results are shown.",
    )
    parser.add_argument("--top-n", type=int, default=10, help="Number of songs to return.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    interactions = load_and_prepare(args.data_dir)
    profile = summarize_interactions(interactions)

    print("Filtered data")
    for key, value in profile.items():
        print(f"  {key}: {value:,}")

    if args.user_id is None:
        print("\nPopularity ranking")
        print(popularity_ranking(interactions, top_n=args.top_n).to_string(index=False))
        return

    trainset, _ = split_interactions(interactions)
    user_model = fit_user_knn(trainset)
    svd_model = fit_svd(trainset)
    recommendations = hybrid_recommendations(
        interactions,
        args.user_id,
        user_model,
        svd_model,
        top_n=args.top_n,
    )
    print(f"\nRecommendations for {args.user_id}")
    print(recommendations.to_string(index=False))


if __name__ == "__main__":
    main()
