"""At-risk watchlists: top-ranked active pitchers by model."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import load_scored_active

st.set_page_config(page_title="At-Risk Watchlists — tjTrends", layout="wide")
st.title("At-Risk Watchlists")
st.caption(
    "Ranked by model risk score within each cohort. "
    "Scores are not comparable across the two tabs. "
    "Click any pitcher's name to see their full profile."
)

scored = load_scored_active()

# ---- Sidebar filters ----
st.sidebar.header("Filters")
roles = st.sidebar.multiselect(
    "Role", options=["SP", "RP"], default=["SP", "RP"]
)
age_field = "age_at_anchor"
all_ages = scored[age_field].dropna()
age_range = st.sidebar.slider(
    "Age range",
    int(all_ages.min()),
    int(all_ages.max()),
    (int(all_ages.min()), int(all_ages.max())),
)
top_n = st.sidebar.slider("Show top N", 10, 170, 50, step=10)
band_filter = st.sidebar.multiselect(
    "Risk band",
    options=["Very High", "High", "Elevated", "Baseline"],
    default=["Very High", "High", "Elevated"],
)

filtered = scored[
    scored["role"].isin(roles)
    & scored[age_field].between(age_range[0], age_range[1])
    & scored["risk_band"].isin(band_filter)
].copy()

tj1_tab, retear_tab = st.tabs(["No prior TJ (TJ-1 model)", "Prior TJ (re-tear model)"])


def style_band(val: str) -> str:
    colors = {
        "Very High": "background-color: #c0392b; color: white; font-weight: bold;",
        "High":      "background-color: #e67e22; color: white; font-weight: bold;",
        "Elevated":  "background-color: #f1c40f; color: black; font-weight: bold;",
        "Baseline":  "background-color: #ecf0f1; color: #555;",
    }
    return colors.get(val, "")


def render_table(df: pd.DataFrame, model: str):
    sub = df[df["model_used"] == model].sort_values("score", ascending=False).head(top_n)
    if sub.empty:
        st.info("No pitchers match the current filters.")
        return

    # Build display columns. The "Pitcher" column carries the URL so it renders
    # as a clickable link; display_text in column_config shows just the name.
    base_cols = [
        "player", "mlbamid", "risk_band", "score_pct", "role", "age_at_anchor",
        "fb_velo_p95", "fb_velo_mean_delta", "spin_rate_mean",
        "spin_rate_delta", "breaking_pct", "anchor",
    ]
    if model == "re-tear":
        base_cols.insert(7, "months_since_tj1")
        base_cols.insert(8, "n_prior_tj")
    cols = [c for c in base_cols if c in sub.columns]
    display = sub[cols].copy().reset_index(drop=True)

    # The Pitcher cell stores a URL to the player page (using mlbamid avoids
    # encoding pain with special characters). LinkColumn's display_text regex
    # extracts the player name from the trailing #name fragment.
    display["pitcher_link"] = display.apply(
        lambda r: f"/Player_Lookup?id={int(r['mlbamid'])}#{r['player']}", axis=1
    )
    display = display.drop(columns=["player", "mlbamid"])

    # Numeric prep
    display["score_pct"] = (display["score_pct"] * 100).round(0).astype(int)
    if "age_at_anchor" in display.columns:
        display["age_at_anchor"] = display["age_at_anchor"].round(0).astype(int)
    if "spin_rate_mean" in display.columns:
        display["spin_rate_mean"] = display["spin_rate_mean"].round(0).astype(int)
    if "spin_rate_delta" in display.columns:
        display["spin_rate_delta"] = display["spin_rate_delta"].round(0).astype(int)
    if "breaking_pct" in display.columns:
        display["breaking_pct"] = (display["breaking_pct"] * 100).round(1)
    if "months_since_tj1" in display.columns:
        display["months_since_tj1"] = display["months_since_tj1"].round(0).astype("Int64")
    if "n_prior_tj" in display.columns:
        display["n_prior_tj"] = display["n_prior_tj"].astype("Int64")
    if "anchor" in display.columns:
        display["anchor"] = pd.to_datetime(display["anchor"]).dt.date

    # Column order: pitcher link first
    order = ["pitcher_link", "risk_band", "score_pct", "role", "age_at_anchor"]
    if model == "re-tear":
        order += ["months_since_tj1", "n_prior_tj"]
    order += ["fb_velo_p95", "fb_velo_mean_delta", "spin_rate_mean",
              "spin_rate_delta", "breaking_pct", "anchor"]
    display = display[[c for c in order if c in display.columns]]

    rename = {
        "pitcher_link": "Pitcher",
        "risk_band": "Band",
        "score_pct": "Pct",
        "role": "Role",
        "age_at_anchor": "Age",
        "fb_velo_p95": "FB p95 (mph)",
        "fb_velo_mean_delta": "Velo Δ (mph)",
        "spin_rate_mean": "Spin (rpm)",
        "spin_rate_delta": "Spin Δ (rpm)",
        "breaking_pct": "Breaking %",
        "anchor": "Anchor",
        "months_since_tj1": "Mo since TJ-1",
        "n_prior_tj": "# prior TJ",
    }
    display = display.rename(columns=rename)

    column_config = {
        "Pitcher": st.column_config.LinkColumn(
            "Pitcher",
            display_text=r"#(.+)$",  # extract everything after the #
            help="Click to open this pitcher's profile",
            width="medium",
        ),
        "Band": st.column_config.TextColumn("Band", width="small"),
        "Pct": st.column_config.NumberColumn("Pct", format="%d%%", width="small"),
        "Age": st.column_config.NumberColumn("Age", format="%d", width="small"),
        "FB p95 (mph)": st.column_config.NumberColumn("FB p95 (mph)", format="%.1f"),
        "Velo Δ (mph)": st.column_config.NumberColumn("Velo Δ (mph)", format="%+.2f"),
        "Spin (rpm)": st.column_config.NumberColumn("Spin (rpm)", format="%d"),
        "Spin Δ (rpm)": st.column_config.NumberColumn("Spin Δ (rpm)", format="%+d"),
        "Breaking %": st.column_config.NumberColumn("Breaking %", format="%.1f%%"),
        "Mo since TJ-1": st.column_config.NumberColumn("Mo since TJ-1", format="%d"),
        "# prior TJ": st.column_config.NumberColumn("# prior TJ", format="%d", width="small"),
        "Anchor": st.column_config.DateColumn("Anchor", format="YYYY-MM-DD"),
    }

    styled = display.style.map(style_band, subset=["Band"])
    st.dataframe(
        styled,
        hide_index=True,
        use_container_width=True,
        height=min(60 + 35 * len(display), 800),
        column_config=column_config,
    )

    st.caption(f"Showing top {len(display)} of {(scored['model_used']==model).sum()} {model} pitchers")


with tj1_tab:
    st.markdown(
        "Pitchers with **no recorded TJ surgery** at any level. "
        "Scored by the velocity-pathway TJ-1 model."
    )
    render_table(filtered, "TJ-1")

with retear_tab:
    st.markdown(
        "Pitchers with **at least one prior TJ surgery** (high school through MLB). "
        "Scored by the re-tear model. Note re-tear scores are typically lower in "
        "absolute terms — read the percentile within this pool."
    )
    render_table(filtered, "re-tear")
