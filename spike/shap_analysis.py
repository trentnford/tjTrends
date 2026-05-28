"""SHAP analysis of the XGBoost model.

Produces:
  - Global summary plot (mean |SHAP| + effect direction)
  - Beeswarm plot (per-instance SHAP across the cohort)
  - Per-pitcher waterfalls for diagnostic cases:
      * top 4 controls (the model's at-risk watch list)
      * bottom 4 TJs (the soft-tosser misses)
  - Tabular breakdown of feature contributions for both groups
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from model import FEATURES, prepare
from model_xgb import PARAMS

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.float_format", "{:.3f}".format)

CACHE = Path(__file__).resolve().parent / "cache"
OUT = Path(__file__).resolve().parent / "plots"
OUT.mkdir(exist_ok=True)


def fit_model(df: pd.DataFrame) -> xgb.XGBClassifier:
    """Refit XGBoost at the same n_estimators we used in CV (median best=5)."""
    p = dict(PARAMS)
    p["n_estimators"] = 5
    clf = xgb.XGBClassifier(**p)
    clf.fit(df[FEATURES].astype(float).values,
            df["target"].astype(int).values, verbose=False)
    return clf


def main():
    use_full = os.environ.get("TJ_FULL_COHORT") == "1"
    fp = CACHE / ("snapshots_full.parquet" if use_full else "snapshots_spike.parquet")
    df = pd.read_parquet(fp)
    df = prepare(df)

    X = df[FEATURES].astype(float).values
    clf = fit_model(df)

    print("computing SHAP values...")
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X)
    base_value = explainer.expected_value
    print(f"base value (avg log-odds): {base_value:.3f}")
    print(f"shap shape: {sv.shape}")

    df = df.copy()
    df["risk_score"] = clf.predict_proba(X)[:, 1]

    # ---- Global summary ----
    print("\n=== global mean |SHAP| per feature ===")
    mean_abs = np.abs(sv).mean(axis=0)
    direction = (sv.mean(axis=0))  # avg signed shap value
    imp = pd.DataFrame({
        "feature": FEATURES,
        "mean_abs_shap": mean_abs,
        "mean_signed_shap": direction,
    }).sort_values("mean_abs_shap", ascending=False)
    print(imp.to_string(index=False))

    # ---- Summary plot ----
    shap.summary_plot(sv, df[FEATURES], feature_names=FEATURES, show=False, plot_type="bar")
    plt.tight_layout()
    plt.savefig(OUT / "shap_summary_bar.png", dpi=130, bbox_inches="tight")
    plt.close()

    shap.summary_plot(sv, df[FEATURES], feature_names=FEATURES, show=False)
    plt.tight_layout()
    plt.savefig(OUT / "shap_beeswarm.png", dpi=130, bbox_inches="tight")
    plt.close()
    print(f"\nwrote: {OUT/'shap_summary_bar.png'}")
    print(f"wrote: {OUT/'shap_beeswarm.png'}")

    # ---- Per-pitcher waterfall plots ----
    # Top 4 controls (the watch list)
    top_ctrl = df[df["cohort"]=="control"].nlargest(4, "risk_score")
    # Bottom 4 TJs (the soft-tosser misses)
    bot_tj = df[df["cohort"]=="TJ"].nsmallest(4, "risk_score")

    def waterfall(idx: int, label: str, ax_title: str, fig, ax_pos: int):
        ax = fig.add_subplot(2, 4, ax_pos)
        plt.sca(ax)
        ex = shap.Explanation(
            values=sv[idx], base_values=base_value,
            data=X[idx], feature_names=FEATURES,
        )
        shap.plots.waterfall(ex, max_display=8, show=False)
        plt.title(ax_title, fontsize=10)

    fig = plt.figure(figsize=(28, 12))
    for i, (_, row) in enumerate(top_ctrl.iterrows()):
        idx = df.index.get_loc(row.name)
        title = f"HIGH-RISK CONTROL\n{row['player']} ({row['role']}, age {int(row['age'])})\nscore={row['risk_score']:.2f}"
        waterfall(idx, "ctrl", title, fig, i + 1)
    for i, (_, row) in enumerate(bot_tj.iterrows()):
        idx = df.index.get_loc(row.name)
        title = f"MISSED TJ\n{row['player']} ({row['role']}, age {int(row['age'])})\nscore={row['risk_score']:.2f}"
        waterfall(idx, "tj", title, fig, i + 5)
    plt.tight_layout()
    plt.savefig(OUT / "shap_waterfalls.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"wrote: {OUT/'shap_waterfalls.png'}")

    # ---- Tabular contribution breakdown ----
    print("\n=== TOP 4 high-risk controls: feature contributions ===")
    for i, (_, row) in enumerate(top_ctrl.iterrows()):
        idx = df.index.get_loc(row.name)
        contribs = pd.Series(sv[idx], index=FEATURES).sort_values(key=abs, ascending=False)
        print(f"\n{row['player']} ({row['role']}, age {int(row['age'])}) "
              f"score={row['risk_score']:.3f}")
        print(f"  velo_p95={row['fb_velo_p95']:.1f}  velo_mean_delta={row['fb_velo_mean_delta']:+.2f}  "
              f"spin={row['spin_rate_mean']:.0f}  arm_angle={row['arm_angle_median']:.1f}")
        for feat, val in contribs.head(6).items():
            arrow = "+" if val > 0 else ""
            print(f"  {feat:25s} {arrow}{val:+.3f}")

    print("\n=== BOTTOM 4 missed TJs: feature contributions ===")
    for i, (_, row) in enumerate(bot_tj.iterrows()):
        idx = df.index.get_loc(row.name)
        contribs = pd.Series(sv[idx], index=FEATURES).sort_values(key=abs, ascending=False)
        print(f"\n{row['player']} ({row['role']}, age {int(row['age'])}) "
              f"score={row['risk_score']:.3f}")
        print(f"  velo_p95={row['fb_velo_p95']:.1f}  velo_mean_delta={row['fb_velo_mean_delta']:+.2f}  "
              f"spin={row['spin_rate_mean']:.0f}  arm_angle={row['arm_angle_median']:.1f}")
        for feat, val in contribs.head(6).items():
            arrow = "+" if val > 0 else ""
            print(f"  {feat:25s} {arrow}{val:+.3f}")

    # ---- Soft-tosser group SHAP analysis ----
    print("\n=== average SHAP contribution: soft-tosser TJ vs control ===")
    df["velo_band"] = np.where(df["fb_velo_p95"] < 95.0, "soft", "velo_pathway")
    soft_mask = (df["velo_band"] == "soft").values
    soft_tj_mask = soft_mask & (df["target"] == 1).values
    soft_ctrl_mask = soft_mask & (df["target"] == 0).values

    avg_tj = sv[soft_tj_mask].mean(axis=0)
    avg_ctrl = sv[soft_ctrl_mask].mean(axis=0)
    comp = pd.DataFrame({
        "feature": FEATURES,
        "soft_TJ_avg_shap": avg_tj,
        "soft_ctrl_avg_shap": avg_ctrl,
        "diff": avg_tj - avg_ctrl,
    }).sort_values("diff", key=abs, ascending=False)
    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()
