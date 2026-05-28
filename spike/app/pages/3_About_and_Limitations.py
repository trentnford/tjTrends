"""About / methodology / limitations page."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import cache_freshness, load_scored_active

st.set_page_config(page_title="About — tjTrends", layout="wide")
st.title("About & Limitations")
st.caption(f"Data refreshed: {cache_freshness()}")

scored = load_scored_active()
n_tj1 = (scored["model_used"] == "TJ-1").sum()
n_re = (scored["model_used"] == "re-tear").sum()

st.warning(
    "This dashboard is exploratory analysis built from public data. "
    "**It is not medical advice and should not inform clinical or roster decisions.** "
    "Read the limitations below before drawing conclusions from any score."
)

st.header("Methodology")

st.markdown("""
### 1. Cohorts

- **TJ cases**: every pitcher in the all-time TJ surgery list whose MLB
  surgery occurred 2017–2024, with a valid MLBAM ID. Total: 204 pitchers.
- **TJ-1 controls** (for the first-tear model): every MLB pitcher in the
  same season as a TJ case, matched on age (±2 years), role (SP/RP, with
  GS/G ≥ 0.5 as starter), and innings-pitched tier (±40%). Pitchers with
  any prior TJ at any level are excluded from controls. Total: 458 control
  snapshots from 367 unique pitchers.
- **Re-tear cases**: all 29 pre-TJ-2 snapshots in the cohort.
- **Re-tear controls**: every single-TJ pitcher (any level — HS, college,
  minors, or MLB) who subsequently pitched at least 200 pitches in MLB.
  Total: 498 controls.

### 2. Snapshot

For each pitcher, we build a "P-500 snapshot" — features summarizing their
**last 500 pitches before the anchor date**. The anchor is:

- For TJ cases: the surgery date.
- For TJ-1 controls: a synthetic end-of-season date matched to the case.
- For re-tear cases: the date of TJ-2.
- For re-tear controls: the last pitch they threw in our bulk Statcast cache.
- For active pitchers (this dashboard): their most recent pitch in 2025–2026.

Features computed:

- FB velocity: mean and 95th percentile
- Spin rate: mean
- Breaking-ball usage %
- Release extension, induced vertical break (IVB), arm angle median
- Within-pitcher *change* features comparing last 100 pitches vs prior 400:
  velo delta, spin delta, breaking % delta, pitches/app delta

### 3. Models

Both models are **XGBoost classifiers** with conservative regularization
(max_depth=3, learning_rate=0.05, subsample=0.8). Cross-validated AUC:

| Model | AUC | Notes |
| --- | --- | --- |
| TJ-1 (XGBoost) | 0.63 ± 0.05 | Strong top-decile precision (~90%) |
| Re-tear (XGBoost) | 0.72 ± 0.08 | Small positive class (n=29) — wide CV variance |

### 4. Routing

Each active pitcher is routed to a model based on **TJ history**:

- No surgery in the all-time TJ list → TJ-1 model
- One or more surgeries (any level) → re-tear model
""")

st.header("Limitations")
st.markdown("""
These are real and should shape how you read any score.

#### 1. Modest predictive power

AUC 0.63–0.72 is "informed signal, not prediction." Even with a top-decile
precision of ~90%, TJ events are individually rare and stochastic. **Most
high-risk-flagged pitchers will not need surgery in any given year.** The
model identifies elevated-probability *profiles*, not specific cases.

#### 2. Velocity-pathway focus, soft-tosser blind spot

The TJ-1 model achieves its signal almost entirely from velocity, spin, and
within-pitcher velo decline. It systematically **fails** on the ~25% of TJ
cases that occur in low-velocity pitchers (knuckleballers, submariners,
high-control finesse types). Their TJs follow a different mechanism — likely
accumulated workload, mechanical issues, or chronic stress — that none of
our public-data features capture.

#### 3. Survivor bias in the re-tear model

The re-tear control cohort is, by definition, pitchers who survived their
first TJ without re-tearing. This creates an age skew (controls older than
cases) that we partially correct for with `months_since_tj1`, but the
correction is imperfect. **Older pitchers with declining velocity are
under-flagged** for re-tear risk.

#### 4. Small positive class for re-tear

Only 29 re-tear positives in training. CV AUC has wide error bars
(±0.08). Coefficients should be treated as exploratory; the watchlist
ranking is the appropriate use of the model, not threshold-based decisions.

#### 5. Score scales differ between models

Median TJ-1 score ≈ 0.33, median re-tear score ≈ 0.05. This reflects the
different base rates of the two training sets and does **not** mean
no-prior-TJ pitchers are higher risk than post-TJ pitchers. We present
scores as *percentile bands within each pool* — never compare scores
across the two tabs directly.

#### 6. Snapshot edge cases

- Pitchers with very recent (2025) TJ-1 surgeries may have snapshot data
  that includes pre-TJ pitches if they have not yet accumulated 200 post-TJ
  pitches in our cache. The re-tear score for these pitchers reflects their
  pre-injury profile, not their post-recovery state. `months_since_tj1`
  values below zero indicate this case.
- Pitchers who debuted very recently (less than 200 MLB pitches total)
  are excluded from scoring.

#### 7. Data freshness

Bulk Statcast cache currently spans 2015 through partial 2026
(through {2026 date placeholder}). Models were trained on data through
2024. The 2025–2026 active scores are inference-only — they should be
re-evaluated periodically as more data accumulates.

#### 8. No medical history

The model has no access to pitcher injury history beyond TJ events —
no IL stints, no minor elbow inflammations, no mechanical assessments.
A pitcher with elevated risk on this dashboard may have a documented
issue this model has no way to know about. **Use this as one input,
not a source of truth.**
""")

st.header("Refresh workflow")
st.code("""
# Pull current-season MLB Statcast data
python3 bulk_pull.py pull 2026

# Re-score all active pitchers
python3 score_active.py

# Restart the app
streamlit run app/app.py
""", language="bash")

st.header("Data sources")
st.markdown("""
- **Baseball Savant** — pitch-level Statcast data (via the `pybaseball` library)
- **Baseball Reference** — pitcher season stats including age, IP, role (via `pybaseball`)
- **Joe Roegele (@MLBPlayerAnalys)** — surgery dates, levels, surgeons

All data is publicly available. This project does not redistribute upstream
data; the dashboard surfaces analysis derived from it.
""")

st.header("Pipeline code")
st.markdown("""
The full pipeline is local and reproducible:

```
spike/
├── bulk_pull.py             # Statcast season pulls (2015–2026)
├── load_tj.py               # TJ CSV parser
├── sample.py                # cohort selection
├── match_controls.py        # tier-matched controls via bref
├── snapshot.py              # P-500 snapshot computation
├── features.py              # role-specific pitch-count buckets
├── model.py                 # logreg on TJ-vs-control
├── model_xgb.py             # XGBoost on TJ-vs-control
├── model_retear.py          # re-tear model
├── retear_dataset.py        # builds expanded re-tear cohort
├── shap_analysis.py         # explanation plots
├── score_active.py          # produces active_pitcher_scores.parquet
└── app/                     # this Streamlit dashboard
```
""")

with st.expander("Current data summary"):
    st.markdown(f"""
- Active pitchers scored: **{len(scored):,}**
- With prior TJ: **{n_re:,}** (re-tear model)
- Without prior TJ: **{n_tj1:,}** (TJ-1 model)
- Cache last refreshed: **{cache_freshness()}**
""")
