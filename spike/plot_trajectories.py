"""Plot TJ-vs-control trajectories using role-specific pitch-count buckets.

SPs and RPs have different bucket schemes, so they get separate figures:
  - trajectory_grid_SP.png
  - trajectory_grid_RP.png
  - multi_vs_single_SP.png / multi_vs_single_RP.png
  - spaghetti_velo.png (two panels, role-aware x-axes)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import os

from features import BUCKET_LABELS_BY_ROLE, build_all
from report2 import attach_tj_bref, build_control_sample_df
from sample import pick_full_cohort, pick_sample


def _pick():
    if os.environ.get("TJ_FULL_COHORT") == "1":
        return pick_full_cohort()
    return pick_sample()


def _matched_filename():
    if os.environ.get("TJ_FULL_COHORT") == "1":
        return "matched_controls_full.parquet"
    return "matched_controls.parquet"

OUT_DIR = Path(__file__).resolve().parent / "plots"
OUT_DIR.mkdir(exist_ok=True)
CACHE = Path(__file__).resolve().parent / "cache"


# Each bucket label maps to a negative x-coord = -pitch_count_to_anchor.
# Use the right-edge of the bucket (most-distant pitch in that window).
BUCKET_X = {
    "P-100": -100,
    "P-200": -200,
    "P-300": -300,
    "P-500": -500,
    "P-700": -700,
    "P-1500": -1500,
    "P-3000": -3000,
    "P-5000": -5000,
}

METRICS = [
    ("fb_velo",       "Avg FB velocity (mph)"),
    ("fb_velo_p95",   "95th-pct FB velocity (mph)"),
    ("spin",          "Avg spin rate (rpm)"),
    ("breaking_pct",  "Breaking-ball usage (%)"),
    ("pit_per_app",   "Avg pitches per appearance"),
    ("extension",     "Release extension (ft)"),
    ("ivb",           "Induced vertical break (in)"),
    ("arm_angle_med", "Arm angle median (deg)"),
]
RAW_TO_AGG = {
    "fb_velo": "fb_velo_mean",
    "fb_velo_p95": "fb_velo_p95",
    "spin": "spin_rate_mean",
    "breaking_pct": "breaking_pct",
    "pit_per_app": "pitches_per_app",
    "extension": "extension_mean",
    "ivb": "ivb_mean",
    "arm_angle_med": "arm_angle_median",
}

COHORT_STYLE = {
    "TJ":      {"color": "#c0392b", "marker": "o", "label": "TJ"},
    "control": {"color": "#2c3e50", "marker": "s", "label": "Control"},
}


def build_traj() -> pd.DataFrame:
    tj_sample = attach_tj_bref(_pick())
    matched = pd.read_parquet(CACHE / _matched_filename())
    ctrl_sample = build_control_sample_df(matched)
    tj_traj = build_all(tj_sample).assign(cohort="TJ")
    ctrl_traj = build_all(ctrl_sample).assign(cohort="control")
    return pd.concat([tj_traj, ctrl_traj], ignore_index=True)


def _role_agg(traj: pd.DataFrame, role: str) -> pd.DataFrame:
    sub = traj[traj["role"] == role]
    agg = sub.groupby(["cohort", "bucket"], observed=True).agg(
        fb_velo=("fb_velo_mean", "mean"),
        fb_velo_p95=("fb_velo_p95", "mean"),
        spin=("spin_rate_mean", "mean"),
        breaking_pct=("breaking_pct", "mean"),
        pit_per_app=("pitches_per_app", "mean"),
        extension=("extension_mean", "mean"),
        ivb=("ivb_mean", "mean"),
        arm_angle_med=("arm_angle_median", "mean"),
    ).reset_index()
    agg["x"] = agg["bucket"].astype(str).map(BUCKET_X)
    return agg


def plot_role_grid(traj: pd.DataFrame, role: str) -> Path:
    agg = _role_agg(traj, role)
    labels = BUCKET_LABELS_BY_ROLE[role]
    ticks = [BUCKET_X[l] for l in labels]

    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    axes = axes.flatten()
    for ax, (metric, title) in zip(axes, METRICS):
        for cohort, style in COHORT_STYLE.items():
            sub = agg[agg["cohort"] == cohort].dropna(subset=[metric]).sort_values("x")
            if sub.empty:
                continue
            ax.plot(sub["x"], sub[metric], color=style["color"],
                    marker=style["marker"], linewidth=2, markersize=8,
                    label=style["label"])
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(f"Pitches before anchor ({role} scheme)")
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=9, framealpha=0.9)
    fig.suptitle(
        f"{role}s: TJ pitchers vs tier-matched controls "
        f"(pitch-count buckets, role-specific)",
        fontsize=14, fontweight="bold", y=0.995,
    )
    fig.tight_layout()
    out = OUT_DIR / f"trajectory_grid_{role}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_multi_vs_single(tj_traj: pd.DataFrame, role: str) -> Path:
    df = tj_traj[tj_traj["role"] == role].copy()
    df["group"] = df["is_multi_tj"].map({True: "multi-TJ", False: "single-TJ"})
    agg = df.groupby(["group", "bucket"], observed=True).agg(
        n=("player", "nunique"),
        fb_velo=("fb_velo_mean", "mean"),
        spin=("spin_rate_mean", "mean"),
        breaking_pct=("breaking_pct", "mean"),
        arm_angle_med=("arm_angle_median", "mean"),
        ivb=("ivb_mean", "mean"),
    ).reset_index()
    agg["x"] = agg["bucket"].astype(str).map(BUCKET_X)

    style = {
        "multi-TJ":  {"color": "#8e44ad", "marker": "o"},
        "single-TJ": {"color": "#16a085", "marker": "s"},
    }
    metrics = [
        ("fb_velo",       "Avg FB velocity (mph)"),
        ("spin",          "Avg spin rate (rpm)"),
        ("breaking_pct",  "Breaking-ball usage (%)"),
        ("arm_angle_med", "Arm angle median (deg)"),
    ]
    labels = BUCKET_LABELS_BY_ROLE[role]
    ticks = [BUCKET_X[l] for l in labels]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for ax, (m, title) in zip(axes, metrics):
        for grp, st in style.items():
            sub = agg[agg["group"] == grp].dropna(subset=[m]).sort_values("x")
            if sub.empty:
                continue
            ax.plot(sub["x"], sub[m], color=st["color"], marker=st["marker"],
                    linewidth=2, markersize=8, label=grp)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(f"Pitches before TJ-1 ({role} scheme)")
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=9)
    fig.suptitle(f"{role}: Multi-TJ vs single-TJ pre-first-surgery trajectory",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = OUT_DIR / f"multi_vs_single_{role}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_spaghetti(traj: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for ax, role in zip(axes, ["SP", "RP"]):
        sub = traj[traj["role"] == role].dropna(subset=["fb_velo_mean"]).copy()
        sub["x"] = sub["bucket"].astype(str).map(BUCKET_X)
        for cohort, color, alpha in [("control", "#7f8c8d", 0.35),
                                      ("TJ", "#c0392b", 0.55)]:
            for _, g in sub[sub["cohort"] == cohort].groupby("player"):
                g = g.sort_values("x")
                if len(g) < 2:
                    continue
                ax.plot(g["x"], g["fb_velo_mean"], color=color, alpha=alpha, linewidth=1.1)
        labels = BUCKET_LABELS_BY_ROLE[role]
        ticks = [BUCKET_X[l] for l in labels]
        ax.set_title(f"{role}: per-pitcher FB velo trajectories", fontsize=12, fontweight="bold")
        ax.set_xlabel(f"Pitches before anchor ({role} scheme)")
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Avg FB velocity (mph)")
    from matplotlib.lines import Line2D
    proxies = [Line2D([0], [0], color="#c0392b", lw=2, label="TJ pitcher"),
               Line2D([0], [0], color="#7f8c8d", lw=2, label="Control pitcher")]
    axes[0].legend(handles=proxies, loc="lower left")
    fig.tight_layout()
    out = OUT_DIR / "spaghetti_velo.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    traj = build_traj()
    tj_traj = traj[traj["cohort"] == "TJ"]
    out = []
    for role in ("SP", "RP"):
        out.append(plot_role_grid(traj, role))
        out.append(plot_multi_vs_single(tj_traj, role))
    out.append(plot_spaghetti(traj))
    for p in out:
        print(f"wrote: {p}")


if __name__ == "__main__":
    main()
