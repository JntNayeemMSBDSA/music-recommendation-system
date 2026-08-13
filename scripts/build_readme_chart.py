"""Build the SVG model comparison figure used in the repository README."""

from __future__ import annotations

import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "results" / "model_metrics.csv"
OUTPUT_PATH = ROOT / "assets" / "readme" / "model_comparison.svg"

INK = "#0f172a"
MUTED = "#64748b"
GRID = "#e2e8f0"
BLUE = "#2563eb"
GOLD = "#d4a72c"
CONTEXT = "#cbd5e1"

LABELS = {
    ("User-User KNN", "cosine baseline"): "User-User KNN · baseline",
    (
        "User-User KNN",
        "pearson_baseline; k=40; min_k=9; min_support=2",
    ): "User-User KNN · tuned",
    ("Item-Item KNN", "cosine baseline"): "Item-Item KNN · baseline",
    ("Item-Item KNN", "cosine; k=30; min_k=6"): "Item-Item KNN · tuned",
    ("SVD", "baseline"): "SVD · baseline",
    ("SVD", "n_epochs=30; lr_all=0.01; reg_all=0.2"): "SVD · tuned",
    ("Co-Clustering", "baseline"): "Co-Clustering · baseline",
    (
        "Co-Clustering",
        "n_cltr_u=5; n_cltr_i=5; n_epochs=10",
    ): "Co-Clustering · tuned",
}


def text(x: float, y: float, value: str, **attributes: str | int | float) -> str:
    props = {"x": x, "y": y, **attributes}
    rendered = " ".join(
        f'{key.replace("_", "-")}="{escape(str(val))}"'
        for key, val in props.items()
    )
    return f"<text {rendered}>{escape(value)}</text>"


def build_chart() -> None:
    with RESULTS_PATH.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))

    for row in rows:
        row["label"] = LABELS[(row["model"], row["configuration"])]
        row["f1"] = float(row["f1_at_30"])
        row["rmse_value"] = float(row["rmse"])
    rows.sort(key=lambda row: row["f1"], reverse=True)

    width, height = 1400, 790
    chart_top, row_height = 236, 61
    f1_x, f1_width = 350, 370
    rmse_x, rmse_width = 955, 265
    font = "Inter,Segoe UI,Arial,sans-serif"
    elements = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" '
            'aria-labelledby="chart-title chart-description">'
        ),
        '<title id="chart-title">Offline model comparison</title>',
        (
            '<desc id="chart-description">Comparison of F1 at 30 and RMSE across '
            "eight recorded recommender configurations.</desc>"
        ),
        '<rect width="1400" height="790" rx="20" fill="#ffffff" stroke="#e2e8f0"/>',
        text(
            62,
            72,
            "Offline model comparison",
            fill=INK,
            font_family=font,
            font_size=30,
            font_weight=750,
        ),
        text(
            62,
            108,
            "40% holdout · k=30 · relevance threshold=1.5 · recorded experiment results",
            fill=MUTED,
            font_family=font,
            font_size=16,
        ),
        text(
            350,
            170,
            "Ranking quality",
            fill=INK,
            font_family=font,
            font_size=21,
            font_weight=700,
        ),
        text(
            955,
            170,
            "Prediction error",
            fill=INK,
            font_family=font,
            font_size=21,
            font_weight=700,
        ),
        text(
            350,
            197,
            "F1@30 · higher is better",
            fill=MUTED,
            font_family=font,
            font_size=14,
        ),
        text(
            955,
            197,
            "RMSE · lower is better",
            fill=MUTED,
            font_family=font,
            font_size=14,
        ),
    ]

    for tick in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        x = f1_x + tick / 0.56 * f1_width
        elements.append(
            f'<line x1="{x:.1f}" y1="215" x2="{x:.1f}" y2="690" stroke="{GRID}"/>'
        )
        elements.append(
            text(
                x,
                716,
                f"{tick:.1f}",
                fill=MUTED,
                font_family=font,
                font_size=13,
                text_anchor="middle",
            )
        )

    for tick in (1.00, 1.02, 1.04, 1.06, 1.08, 1.10):
        x = rmse_x + (tick - 1.0) / 0.10 * rmse_width
        elements.append(
            f'<line x1="{x:.1f}" y1="215" x2="{x:.1f}" y2="690" stroke="{GRID}"/>'
        )
        elements.append(
            text(
                x,
                716,
                f"{tick:.2f}",
                fill=MUTED,
                font_family=font,
                font_size=13,
                text_anchor="middle",
            )
        )

    for index, row in enumerate(rows):
        y = chart_top + index * row_height
        label = str(row["label"])
        f1 = float(row["f1"])
        rmse = float(row["rmse_value"])
        f1_color = BLUE if label == "User-User KNN · tuned" else CONTEXT
        rmse_color = GOLD if label == "SVD · tuned" else CONTEXT
        label_weight = 700 if label in {"User-User KNN · tuned", "SVD · tuned"} else 500

        elements.append(
            text(
                62,
                y + 6,
                label,
                fill=INK,
                font_family=font,
                font_size=15,
                font_weight=label_weight,
            )
        )
        bar_width = f1 / 0.56 * f1_width
        elements.append(
            f'<rect x="{f1_x}" y="{y - 13}" width="{bar_width:.1f}" '
            f'height="24" rx="5" fill="{f1_color}"/>'
        )
        elements.append(
            text(
                f1_x + bar_width + 10,
                y + 6,
                f"{f1:.3f}",
                fill=INK,
                font_family=font,
                font_size=14,
                font_weight=650,
            )
        )

        dot_x = rmse_x + (rmse - 1.0) / 0.10 * rmse_width
        elements.append(
            f'<line x1="{rmse_x}" y1="{y}" x2="{dot_x:.1f}" y2="{y}" '
            f'stroke="{CONTEXT}" stroke-width="3"/>'
        )
        elements.append(
            f'<circle cx="{dot_x:.1f}" cy="{y}" r="8" fill="{rmse_color}" '
            'stroke="#ffffff" stroke-width="2"/>'
        )
        elements.append(
            text(
                dot_x + 13,
                y + 6,
                f"{rmse:.4f}",
                fill=INK,
                font_family=font,
                font_size=14,
                font_weight=650,
            )
        )

    elements.extend(
        [
            text(
                62,
                758,
                "Blue marks the best recorded ranking model. Gold marks the lowest "
                "recorded RMSE. The proposed hybrid was not scored in this experiment.",
                fill=MUTED,
                font_family=font,
                font_size=14,
            ),
            "</svg>",
        ]
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(elements), encoding="utf-8")


if __name__ == "__main__":
    build_chart()
