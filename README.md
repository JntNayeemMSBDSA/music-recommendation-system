<p align="center">
  <img src="assets/readme/hero.svg" alt="Music Recommendation System project overview" width="100%">
</p>

<p align="center">
  <strong>A recommendation case study built around one practical question:</strong><br>
  Which ten unheard songs should appear next for each listener?
</p>

<p align="center">
  <a href="#the-problem">Problem</a> ·
  <a href="#the-solution">Solution</a> ·
  <a href="#model-results">Results</a> ·
  <a href="#system-design">System design</a> ·
  <a href="#technical-method">Technical method</a> ·
  <a href="#run-the-project">Run the project</a>
</p>

## The problem

A large music catalog solves access, but it creates a discovery problem. A listener does not want to search thousands of plausible tracks every time one song ends. A generic popularity list reduces that search, but it gives the same answer to everyone and repeatedly favors the catalog's most exposed artists.

The data adds three constraints:

- **Feedback is implicit.** A play count indicates behavior, not a direct rating.
- **Interactions are sparse and uneven.** Many listeners and songs have too little history for stable collaborative signals.
- **Cold start is unavoidable.** A collaborative model cannot infer useful neighbors for a new listener or a song with little interaction history.

The task is therefore a ranking problem, not just a rating-prediction problem: produce a relevant Top-10 list of unheard songs while maintaining a sensible fallback when personalization is weak.

## The solution

I evaluated six recommendation approaches and used their different strengths to define a practical serving design:

1. **User-User KNN** is the primary personalized ranker because it produced the strongest recorded F1@30 and Recall@30.
2. **SVD** supplies a second preference estimate because it produced the lowest recorded RMSE.
3. **TF-IDF content similarity** recommends related songs from title, release, and artist metadata when interaction history is limited.
4. **Popularity ranking** covers users with no usable history.
5. **A final re-ranker** removes heard songs, penalizes weakly supported candidates, and limits repeated artists.

The repository implements a configurable KNN/SVD score blend. That blend is the proposed serving design, not a claimed experiment result; the recorded study evaluated the component models separately.

<table>
  <tr>
    <td align="center"><strong>117,876</strong><br><sub>modeled interactions</sub></td>
    <td align="center"><strong>3,155</strong><br><sub>listeners</sub></td>
    <td align="center"><strong>563</strong><br><sub>songs</sub></td>
    <td align="center"><strong>0.527</strong><br><sub>best F1@30</sub></td>
    <td align="center"><strong>0.728</strong><br><sub>best Recall@30</sub></td>
  </tr>
</table>

## From raw activity to a modeling set

The project starts with 2,000,000 anonymized user-song-play records and joins them to song metadata. The original identifiers are retained because `scikit-surprise` accepts raw user and item IDs.

```text
2,000,000 raw interactions
        │
        ├── join deduplicated song metadata
        ├── retain users with at least 90 interactions
        ├── retain songs heard by at least 120 listeners
        └── remove play counts above 5
        │
        ▼
117,876 interactions · 3,155 users · 563 songs · 232 artists
```

These thresholds improve neighborhood density and make model comparison tractable. They also narrow catalog coverage, which is an explicit limitation rather than a production assumption.

## Model results

The recorded experiment used a deterministic 60/40 interaction split with `random_state=42`. Ranking metrics were calculated at `k=30` with a relevance threshold of `1.5` plays.

The serving interface returns ten songs, while the recorded study evaluated ranking at 30. The results are valid for comparing the tested models, but the final Top-10 configuration should also be evaluated at `k=10` before deployment.

![Offline comparison of recommender models](assets/readme/model_comparison.svg)

### What the results mean

- **Tuned User-User KNN won the ranking decision.** Its F1@30 reached `0.527`, with Recall@30 of `0.728`. It recovered the largest share of relevant songs while keeping precision competitive.
- **Tuned SVD minimized prediction error.** Its RMSE of `1.0141` was the lowest recorded value, but its F1@30 remained below the tuned User-User model.
- **Item-Item KNN was less discriminative for Top-K ranking.** Its best recorded F1@30 was `0.418` despite competitive RMSE.
- **Co-Clustering did not improve after tuning.** The tuned configuration was worse than its baseline on every recorded metric.

<details>
<summary><strong>Full experiment table</strong></summary>

| Model | Configuration | RMSE | Precision@30 | Recall@30 | F1@30 |
|---|---|---:|---:|---:|---:|
| User-User KNN | Cosine baseline | 1.0878 | 0.396 | 0.692 | 0.504 |
| **User-User KNN** | **Pearson baseline, `k=40`, `min_k=9`** | **1.0517** | **0.413** | **0.728** | **0.527** |
| Item-Item KNN | Cosine baseline | 1.0394 | 0.307 | 0.562 | 0.397 |
| Item-Item KNN | Cosine, `k=30`, `min_k=6` | 1.0398 | 0.325 | 0.587 | 0.418 |
| SVD | Baseline | 1.0252 | 0.410 | 0.633 | 0.498 |
| **SVD** | **30 epochs, learning rate 0.01, regularization 0.2** | **1.0141** | **0.415** | **0.635** | **0.502** |
| Co-Clustering | Baseline | 1.0487 | 0.397 | 0.582 | 0.472 |
| Co-Clustering | 5 user clusters, 5 item clusters, 10 epochs | 1.0654 | 0.394 | 0.566 | 0.465 |

The machine-readable record is available in [`results/model_metrics.csv`](results/model_metrics.csv).

</details>

## System design

```mermaid
flowchart LR
    A["Play counts"] --> C["Validate and join"]
    B["Song metadata"] --> C
    C --> D["Density and signal filters"]
    D --> E{"Available signal"}

    E -->|"Known listener"| F["User-User KNN"]
    E -->|"Known listener"| G["SVD"]
    F --> H["Weighted score blend"]
    G --> H
    H --> I["Remove heard songs"]
    I --> J["Support penalty and artist cap"]

    E -->|"Known song or sparse history"| K["TF-IDF content similarity"]
    E -->|"New listener"| L["Popularity fallback"]
    K --> M["Top-10 recommendations"]
    L --> M
    J --> M
```

### Component decisions

| Component | Role | Why it is included |
|---|---|---|
| User-User KNN | Primary personalized ranker | Best recorded F1@30 and Recall@30 |
| SVD | Secondary preference score | Lowest recorded RMSE and useful latent-factor signal |
| TF-IDF | Content fallback | Works from song metadata without user neighbors |
| Popularity model | New-user fallback | Always returns supported catalog items |
| Re-ranker | Final list control | Removes heard songs, discounts weak support, and caps artist repetition |

## Technical method

### Collaborative filtering

The selected neighborhood model uses Pearson-baseline similarity with `k=40`, `min_k=9`, and `min_support=2`. Predictions come from listeners with comparable play patterns rather than catalog-wide popularity.

### Matrix factorization

The SVD model uses 30 epochs, a learning rate of `0.01`, regularization of `0.2`, and `random_state=1`. It maps users and songs into a shared latent space and provides a smoother score when a neighborhood estimate is unstable.

### Ranking and evaluation

For every listener in the test set, predictions are sorted by estimated preference. An item is treated as relevant when its observed play count is at least `1.5`, and recommended when its predicted value reaches the same threshold within the first 30 candidates. The project reports macro-averaged Precision@30, Recall@30, F1@30, and RMSE.

RMSE is retained for comparison with the original experiment, but it is not the model-selection metric. Recommendation is a ranking task, so the final decision prioritizes F1 and recall at the list cutoff.

### Candidate generation and re-ranking

Recommendations are generated only from songs the listener has not heard. The candidate score is:

```text
blended_score = user_weight × KNN_score + (1 - user_weight) × SVD_score
final_score   = blended_score - support_penalty / √listener_count
```

The default blend assigns `0.70` to User-User KNN and `0.30` to SVD. The re-ranker then applies an artist-frequency cap. These are configurable implementation defaults and still require controlled evaluation.

### Content similarity

The content model builds sparse TF-IDF vectors from `title + release + artist_name`. Cosine similarity is calculated on demand for the requested song, avoiding a dense catalog-wide similarity matrix.

## Run the project

Python 3.10 through 3.12 is supported. The raw data is not tracked in Git because the two files are large and remain subject to the source terms.

```bash
# Create and activate an environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS or Linux
source .venv/bin/activate

# Install the project and development tools
python -m pip install --upgrade pip
python -m pip install -e ".[analysis,dev]"

# Verify the package
python -m pytest

# Open the analysis notebook
jupyter lab notebooks/music_recommender_analysis.ipynb
```

Place `count_data.csv` and `song_data.csv` in `data/` first. Required columns, file sizes, and checksums are documented in [`data/README.md`](data/README.md).

### Command-line examples

```bash
# Inspect the filtered data and popularity fallback
music-recommender --data-dir data

# Train KNN and SVD, then recommend ten songs for a known raw user ID
music-recommender --data-dir data --user-id <user_id> --top-n 10
```

<details>
<summary><strong>Repository structure</strong></summary>

```text
.
├── assets/readme/                # README header and result visual
├── data/                         # Data instructions; raw CSV files are ignored
├── notebooks/
│   └── music_recommender_analysis.ipynb
├── results/
│   └── model_metrics.csv
├── scripts/
│   └── build_readme_chart.py      # Rebuilds the README result visual
├── src/music_recommender/
│   ├── data.py                   # Loading, validation, and filtering
│   ├── evaluation.py             # RMSE and Top-K metrics
│   ├── models.py                 # User-User KNN and SVD training
│   ├── pipeline.py               # Command-line workflow
│   └── recommend.py              # Popularity, hybrid, and content ranking
├── tests/
├── pyproject.toml
└── README.md
```

</details>

## What remains before production

| Current limitation | Why it matters | Next validation step |
|---|---|---|
| Random interaction split | It does not reproduce the order in which listening occurs | Add timestamps and run a temporal holdout |
| Evaluation at 30, serving at 10 | Performance at one cutoff does not establish performance at another | Recompute Precision, Recall, F1, MAP, and NDCG at 10 |
| Play count as the only preference signal | Repeated exposure can look like preference | Add skips, likes, completion, and recency |
| Density thresholds | They exclude new listeners and long-tail songs | Report coverage by listener and catalog segment |
| Unscored hybrid | Component performance does not prove blend performance | Tune blend weights on a validation set and score the final list |
| Metadata-only content model | Similar titles or artists are not the same as similar sound | Add genre, audio embeddings, or track features |
| Offline-only evidence | Offline relevance does not establish product impact | A/B test listening time, skips, saves, and return rate |

## Data and attribution

The analysis uses the [Echo Nest Taste Profile subset](https://millionsongdataset.com/tasteprofile/) of the [Million Song Dataset](https://millionsongdataset.com/). The dataset is not included in this repository. Review the source terms before redistributing data or derived extracts.

This project was completed during an MIT Professional Education certificate program delivered in collaboration with Great Learning (by me: **Jannatul Nayeem**). This repository is an independent portfolio implementation. Course notebooks, rubrics, and reference solutions are not distributed.

No open-source license is granted at this time. Third-party data and course materials remain subject to their respective terms.
