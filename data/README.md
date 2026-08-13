# Data

The raw files are excluded from version control because of their size and source terms.

Place the following files in this directory before running the notebook or command-line pipeline:

| File | Required columns | Rows including header | Size | SHA-256 of the project copy |
|---|---|---:|---:|---|
| `count_data.csv` | `user_id`, `song_id`, `play_count` | 2,000,001 | 132.56 MiB | `40F360D47BEE7E3EDF4CE4D626838D39DC4BF33D9925B618695C1B1F835B2208` |
| `song_data.csv` | `song_id`, `title`, `release`, `artist_name`, `year` | 1,000,001 | 78.44 MiB | `865028B3B33A0FCA77A2C80E246FD236933EB13F6E2E121E5A745BDCAB2B9819` |

The project copy of `count_data.csv` also contains an exported index column. The loader removes unnamed index columns automatically.

Source: [Echo Nest Taste Profile subset](https://millionsongdataset.com/tasteprofile/) and [Million Song Dataset](https://millionsongdataset.com/).

The public source describes a larger collection than the two project files. Exact reproduction therefore requires the same course-provided extracts or a documented reconstruction from the original dataset.
