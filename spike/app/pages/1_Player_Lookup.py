"""Player lookup page: search a pitcher, see their score, snapshot, and explanation."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import (
    feature_label,
    get_player_contributions,
    headshot_url,
    load_scored_active,
    load_tj_history,
)

st.set_page_config(page_title="Player Lookup — tjTrends", layout="wide")
st.title("Player Lookup")

scored = load_scored_active()
tj_hist = load_tj_history()

# ---- Pre-select via query param (links from watchlist) ----
players = sorted(scored["player"].dropna().unique().tolist())
preselect = None
qp_id = st.query_params.get("id")
qp_player = st.query_params.get("player")
if qp_id is not None:
    try:
        match = scored[scored["mlbamid"] == int(qp_id)]
        if not match.empty:
            preselect = match.iloc[0]["player"]
    except (ValueError, TypeError):
        pass
elif qp_player is not None and qp_player in players:
    preselect = qp_player

default_idx = (
    players.index(preselect) if preselect in players
    else (players.index("Spencer Strider") if "Spencer Strider" in players else 0)
)
selected = st.selectbox("Search for a pitcher", options=players, index=default_idx)
row = scored[scored["player"] == selected].iloc[0]


# ---- Number formatting helpers ----
def fmt(value, kind="float1"):
    if pd.isna(value):
        return "—"
    if kind == "int":
        return f"{int(round(value))}"
    if kind == "float1":
        return f"{value:.1f}".rstrip("0").rstrip(".")
    if kind == "float2":
        return f"{value:.2f}".rstrip("0").rstrip(".")
    if kind == "float3":
        return f"{value:.3f}".rstrip("0").rstrip(".")
    if kind == "delta1":
        return f"{value:+.1f}".rstrip("0").rstrip(".") or "0"
    if kind == "delta2":
        return f"{value:+.2f}".rstrip("0").rstrip(".") or "0"
    if kind == "pct":
        return f"{value*100:.0f}%"
    if kind == "pct1":
        return f"{value*100:.1f}%".rstrip("0").rstrip(".") + ("%" if not f"{value*100:.1f}".rstrip("0").rstrip(".").endswith("%") else "")
    return str(value)


# ---- Header with headshot ----
img_col, info_col = st.columns([1, 5])

with img_col:
    headshot_html = f"""
    <div style="display:flex; justify-content:center;">
      <img src="{headshot_url(row['mlbamid'])}"
           style="width: 150px; height: 150px; border-radius: 50%;
                  object-fit: cover; border: 4px solid #2c3e50;
                  background: #ecf0f1;"
           onerror="this.style.display='none';" />
    </div>
    """
    st.markdown(headshot_html, unsafe_allow_html=True)

with info_col:
    st.subheader(selected)
    age_val = row["age"] if pd.notna(row.get("age")) else row.get("age_at_anchor")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Role", row["role"])
    c2.metric("Age", fmt(age_val, "int"))
    c3.metric("Model", row["model_used"])
    c4.metric("Risk band", row["risk_band"])

    c5, c6 = st.columns(2)
    c5.metric("Score percentile (within model)", fmt(row["score_pct"], "pct"))
    c6.metric("Raw score", fmt(row["score"], "float3"))

# Coloured band header
st.markdown(
    f"<div style='background:{row['band_color']};color:white;padding:10px 14px;"
    f"border-radius:4px;text-align:center;font-weight:bold;margin:18px 0;'>"
    f"{row['risk_band']} risk &mdash; "
    f"{'TJ-1 (no prior surgery)' if row['model_used']=='TJ-1' else 're-tear (post-TJ-1)'}"
    f"</div>",
    unsafe_allow_html=True,
)

# ---- Snapshot table ----
st.subheader("Current snapshot")
st.caption(f"Last 500 pitches before {pd.to_datetime(row['anchor']).date()}")

snapshot_fields = [
    ("fb_velo_p95",         lambda v: f"{fmt(v,'float1')} mph"),
    ("fb_velo_mean",        lambda v: f"{fmt(v,'float1')} mph"),
    ("fb_velo_mean_delta",  lambda v: f"{fmt(v,'delta2')} mph"),
    ("fb_velo_p95_delta",   lambda v: f"{fmt(v,'delta2')} mph"),
    ("spin_rate_mean",      lambda v: f"{int(round(v))} rpm"),
    ("spin_rate_delta",     lambda v: f"{int(round(v)):+d} rpm"),
    ("breaking_pct",        lambda v: f"{v*100:.1f}".rstrip("0").rstrip(".") + "%"),
    ("breaking_pct_delta",  lambda v: f"{v*100:+.1f}".rstrip("0").rstrip(".") + " pp"),
    ("ivb_mean",            lambda v: f"{fmt(v,'float1')} in"),
    ("extension_mean",      lambda v: f"{fmt(v,'float2')} ft"),
    ("arm_angle_median",    lambda v: f"{fmt(v,'float1')}°"),
    ("pitches_per_app",     lambda v: f"{fmt(v,'float1')}"),
]
rows = []
for field, formatter in snapshot_fields:
    if field in row and pd.notna(row[field]):
        try:
            rows.append({"Metric": feature_label(field), "Value": formatter(row[field])})
        except (ValueError, TypeError):
            rows.append({"Metric": feature_label(field), "Value": str(row[field])})
snap_df = pd.DataFrame(rows)
st.dataframe(snap_df, hide_index=True, use_container_width=True)

# ---- TJ history ----
st.subheader("Tommy John history")
hist = tj_hist[tj_hist["mlbamid"] == int(row["mlbamid"])].sort_values("surgery_date")
if hist.empty:
    st.info("No recorded Tommy John surgery in our dataset.")
else:
    for _, h in hist.iterrows():
        line = f"- **{h['surgery_date'].date()}** &mdash; {h['level']} level"
        if pd.notna(h.get("surgeon")) and h["surgeon"]:
            line += f" &middot; Dr. {h['surgeon']}"
        st.markdown(line)
    if "months_since_tj1" in row and pd.notna(row.get("months_since_tj1")):
        st.caption(
            f"Months since first TJ at this snapshot: {fmt(row['months_since_tj1'], 'int')}"
        )

# ---- SHAP contribution chart ----
st.subheader("What's driving this score")
st.caption("Top features pushing the score up (red) or down (blue) for this pitcher")

try:
    contrib = get_player_contributions(row)
    top = contrib.head(8).iloc[::-1]  # reverse so top is at top of bar chart

    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#c0392b" if v > 0 else "#2980b9" for v in top["shap"]]
    ax.barh(
        [feature_label(f) for f in top["feature"]],
        top["shap"],
        color=colors,
    )
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlabel("SHAP value (impact on score)")
    ax.grid(True, alpha=0.3, axis="x")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("See all feature values"):
        display = contrib[["feature", "value", "shap"]].copy()
        display["feature"] = display["feature"].apply(feature_label)
        display["value"] = display["value"].apply(lambda v: fmt(v, "float2"))
        display["shap"] = display["shap"].apply(lambda v: fmt(v, "float3"))
        display.columns = ["Feature", "Value", "SHAP impact"]
        st.dataframe(display, hide_index=True, use_container_width=True)
except Exception as e:
    st.warning(f"Could not compute feature contributions: {e}")
