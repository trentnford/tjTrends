# tjTrends

UCL injury risk analytics for MLB pitchers — predicting Tommy John surgery from publicly available Statcast data.

This project builds a reproducible pipeline that:

1. Pulls 12 seasons of MLB pitch-by-pitch Statcast data (2015–2026)
2. Identifies pitchers who have had TJ surgery from a community-maintained tracker
3. Constructs a tier-matched control cohort and a separate re-tear cohort
4. Trains two XGBoost models — first-TJ risk and second-TJ risk
5. Scores currently active MLB pitchers and surfaces watchlists in a Streamlit dashboard

> ⚠️ **This is exploratory analysis, not medical advice.** Cross-validated AUC is 0.63–0.72 — informed signal, not strong prediction. See the dashboard's About & Limitations page before drawing conclusions from any score.

## Setup

### 1. Clone and install

```bash
git clone https://github.com/trentnford/tjTrends.git
cd tjTrends
pip install -r spike/app/requirements.txt
```

Python 3.10+ recommended. On macOS, XGBoost needs libomp:

```bash
brew install libomp
```

### 2. Source data

Download the community-maintained TJ surgery tracker as a CSV:

- **Joe Roegele's TJ tracker spreadsheet** — https://docs.google.com/spreadsheets/d/1gQujXQQGOVNaiuwSN680Hq-FDVsCwvN-3AazykOBON0/edit?gid=0#gid=0

File → Download → Comma-separated values, save as `tjNamesList.csv` in the project root.

This file is gitignored — it's third-party data and shouldn't be redistributed through this repo. The dashboard credits Roegele on the About page.

### 3. Seed the bulk Statcast cache

```bash
cd spike
python3 bulk_pull.py pull 2015 2016 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026
```

One-time pull from Baseball Savant: ~10 minutes, ~2 GB on disk. The cache is gitignored — never gets committed.

### 4. Build cohorts, train models, score active pitchers

```bash
python3 run_full_cohort.py    # builds the tier-matched TJ-1 cohort
python3 retear_dataset.py     # builds the expanded re-tear cohort
python3 model_retear.py       # trains the re-tear model
python3 score_active.py       # produces active_pitcher_scores.parquet
```

### 5. Launch the dashboard

```bash
streamlit run app/Home.py
```

Open http://localhost:8501.

### Refreshing during the season

```bash
python3 bulk_pull.py pull 2026    # pull any new data
python3 score_active.py           # re-score active pitchers
# refresh the browser
```

## What's in the repo

```
spike/
├── bulk_pull.py            # batched Statcast season pulls → parquet cache
├── load_tj.py              # TJ CSV parser (fixes name encoding)
├── sample.py               # MLB TJ cohort selection
├── match_controls.py       # tier-matched control sampler via bref
├── snapshot.py             # P-500 snapshot computation
├── features.py             # role-specific pitch-count bucket features
├── retear_dataset.py       # expanded re-tear training cohort builder
├── model.py                # logistic regression on TJ-vs-control
├── model_xgb.py            # XGBoost on TJ-vs-control
├── model_retear.py         # re-tear model (logreg + XGBoost)
├── score_active.py         # scores active 2025–2026 pitchers
├── shap_analysis.py        # SHAP feature attribution
├── multi_tj_analysis.py    # multi-TJ descriptive analysis
├── soft_tosser_diag.py     # blind-spot diagnostic
└── app/                    # Streamlit dashboard
    ├── Home.py
    ├── lib/data.py
    └── pages/
        ├── 1_Player_Lookup.py
        ├── 2_At_Risk_Watchlists.py
        └── 3_About_and_Limitations.py
```

## Models

| Model | Cohort | Positives | Negatives | CV AUC |
| --- | --- | --- | --- | --- |
| **TJ-1** (XGBoost) | first MLB TJ vs tier-matched controls | 194 | 404 | 0.63 ± 0.05 |
| **Re-tear** (XGBoost) | second TJ vs single-TJ survivors (any level) | 29 | 498 | 0.72 ± 0.08 |

Each active pitcher is routed by TJ history:

- No surgery in the Roegele tracker → TJ-1 model
- At least one prior surgery at any level (HS / college / minors / MLB) → re-tear model

Both models use the same feature family:

- FB velocity (mean and 95th percentile)
- Spin rate, breaking-ball %, induced vertical break, release extension, arm angle (median)
- Within-pitcher change deltas comparing the last 100 pitches to the prior 400
- Role indicator (SP / RP), age, and for re-tear: months since first TJ

## Methodology

**P-500 snapshot**: every feature row summarizes a pitcher's most recent 500 pitches before an anchor date. Anchor depends on the cohort:

- TJ cases — surgery date
- TJ-1 controls — end-of-season date matched to the case
- Re-tear cases — date of second surgery
- Re-tear controls — last pitch in the bulk Statcast cache
- Active pitchers (the dashboard) — their most recent pitch in 2025–2026

**Tier-matched controls**: for each TJ case we sample non-TJ controls from the same season with age (±2 yrs), role (SP/RP), and innings-pitched tier (±40%) similar to the case. Pitchers with any prior TJ at any level are excluded from controls.

**Re-tear cohort**: positives are the 29 pre-TJ-2 snapshots in 2017–2024. Negatives are every single-TJ pitcher (any surgery level) who later pitched at least 200 pitches in MLB — including pitchers who tore their UCL in high school, college, or the minors and went on to make the majors. This expansion eliminated significant age-related survivor bias that an MLB-only negative pool was producing.

## Limitations

The dashboard's About & Limitations page documents these in full. Headlines:

1. **Velocity-pathway focus** — misses the ~25% of TJ cases that occur in low-velocity pitchers (knuckleballers, submariners, finesse). Their TJs likely follow workload / mechanical pathways our features don't capture.
2. **Survivor bias in the re-tear model** — partially controlled for by including months-since-TJ-1, but older pitchers with declining velocity are likely under-flagged.
3. **Small re-tear positive class** (n=29) — wide CV variance; treat individual coefficients as exploratory, not threshold-quality.
4. **Score scales differ between models** — TJ-1 median ≈ 0.33, re-tear median ≈ 0.05. Compare percentile ranks within each pool, never raw scores across them.
5. **Snapshot edge cases** — pitchers with very recent TJ-1 surgery may have data that includes pre-TJ pitches if they haven't accumulated 200 post-TJ pitches yet. The dashboard flags this via `months_since_tj1 < 0`.
6. **No medical history** — the model has no access to IL stints, minor elbow inflammations, or mechanical assessments. Pitchers with documented issues this model can't see should not be considered "low risk" just because they score low.

## Data sources

- **Baseball Savant** — pitch-level Statcast data, via [pybaseball](https://github.com/jldbc/pybaseball)
- **Baseball Reference** — pitcher season stats (age, IP, role), via pybaseball
- **Joe Roegele's TJ tracker** — community-maintained surgery list ([@MLBPlayerAnalys](https://twitter.com/MLBPlayerAnalys))

## Disclaimer

Exploratory analysis built from public data. **Not medical advice**, not a substitute for clinical assessment, and not intended to inform roster or clinical decisions. Read the About & Limitations page in the dashboard before drawing conclusions from any score.
