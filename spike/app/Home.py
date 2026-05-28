"""tjTrends -- UCL injury risk analytics dashboard.

Run with: streamlit run app/app.py
"""
from pathlib import Path

import streamlit as st

# Ensure lib/ is importable from pages
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.data import cache_freshness, load_scored_active

st.set_page_config(
    page_title="tjTrends - trentnford",
    page_icon="⚾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Tommy John Trends — UCL injury risk")
st.caption(f"Data refreshed: {cache_freshness()}")

df = load_scored_active()
n_tj1 = (df["model_used"] == "TJ-1").sum()
n_re = (df["model_used"] == "re-tear").sum()

col1, col2, col3 = st.columns(3)
col1.metric("Active pitchers scored", f"{len(df):,}")
col2.metric("No prior TJ", f"{n_tj1:,}")
col3.metric("Has prior TJ", f"{n_re:,}")

st.markdown("---")
st.markdown("""
### What this tool does

This dashboard scores currently active MLB pitchers (2025–2026) for elbow
(UCL / Tommy John) surgery risk based on their recent pitching profile.

Two models run side by side, routed by TJ history:

- **TJ-1 model** — for pitchers with no prior Tommy John surgery. Identifies
  the high-effort velocity-pathway risk profile that distinguishes TJ
  candidates from tier-matched controls.
- **Re-tear model** — for pitchers with one prior TJ (any level: high school
  through MLB). Predicts likelihood of needing a second surgery.

Use the sidebar to navigate:

- **Player Lookup** — search by name, see the snapshot, score, and which
  features are driving the prediction.
- **At-Risk Watchlists** — ranked tables of the highest-risk pitchers in
  each cohort.
- **About & Limitations** — methodology, model performance, caveats. Please
  read this before drawing conclusions from any score.

### Risk bands

Scores are presented as percentile bands within each model pool, not raw
probabilities:
""")

bands_html = """
<div style="display: flex; gap: 12px; margin: 12px 0;">
  <div style="background: #c0392b; color: white; padding: 8px 14px; border-radius: 4px;">Very High (top 5%)</div>
  <div style="background: #e67e22; color: white; padding: 8px 14px; border-radius: 4px;">High (next 10%)</div>
  <div style="background: #f1c40f; color: black; padding: 8px 14px; border-radius: 4px;">Elevated (next 20%)</div>
  <div style="background: #7f8c8d; color: white; padding: 8px 14px; border-radius: 4px;">Baseline (bottom 65%)</div>
</div>
"""
st.markdown(bands_html, unsafe_allow_html=True)

st.warning(
    "This is exploratory analysis, **not medical advice**. The models have "
    "modest predictive power (AUC 0.63 to 0.72) and are best read as *signal*, "
    "not prediction. See the About page for explicit limitations."
)
