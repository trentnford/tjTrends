"""Logistic regression: TJ vs tier-matched control on P-500 snapshot.

Outputs:
  - Coefficient table (raw units + standardized, odds ratios with 95% CI, p-values)
  - 5-fold CV AUC
  - Top-decile precision (relevant for at-risk-today scoring)
  - Score distribution diagnostics
  - Top-scored TJ pitchers (model sanity) and top-scored controls (false-positive learning)
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.float_format", "{:.3f}".format)

CACHE = Path(__file__).resolve().parent / "cache"

# Level features (P-500 snapshot summaries)
LEVEL_FEATURES = [
    "fb_velo_p95",
    "spin_rate_mean",
    "breaking_pct",
    "extension_mean",
    "ivb_mean",
    "arm_angle_median",
    "is_submarine",
    "arm_angle_missing",
    "pitches_per_app",
    "age",
    "is_SP",
]
# Within-pitcher change features (last 100 minus prior 400)
DELTA_FEATURES = [
    "fb_velo_p95_delta",
    "fb_velo_mean_delta",
    "spin_rate_delta",
    "breaking_pct_delta",
    "pitches_per_app_delta",
    "delta_available",
]
FEATURES = LEVEL_FEATURES + DELTA_FEATURES


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_SP"] = (df["role"] == "SP").astype(float)
    # Impute arm_angle_median with overall median; missing-indicator captures
    # the "no data available" signal separately.
    am_med = df["arm_angle_median"].median()
    df["arm_angle_median"] = df["arm_angle_median"].fillna(am_med)
    df["is_submarine"] = df["is_submarine"].fillna(0.0)
    # Delta features: impute missing as 0 (no change prior); `delta_available`
    # is the missing indicator so the model can downweight imputed rows.
    for c in ("fb_velo_p95_delta", "fb_velo_mean_delta", "spin_rate_delta",
              "breaking_pct_delta", "pitches_per_app_delta"):
        df[c] = df[c].fillna(0.0)
    df["delta_available"] = df["delta_available"].fillna(0.0)
    df = df.dropna(subset=FEATURES + ["target"]).reset_index(drop=True)
    return df


def fit_logit(df: pd.DataFrame, features: list[str]) -> sm.iolib.summary.Summary:
    X = sm.add_constant(df[features].astype(float))
    y = df["target"].astype(int)
    return sm.Logit(y, X).fit(disp=False)


def standardized_coefs(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    z = df.copy()
    means = z[features].mean()
    stds = z[features].std().replace(0, np.nan)
    z[features] = (z[features] - means) / stds
    res = fit_logit(z, features)
    ci = res.conf_int()
    ci.columns = ["ci_low", "ci_high"]
    tbl = pd.DataFrame({
        "z_coef": res.params,
        "p": res.pvalues,
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
    })
    tbl = tbl.loc[features]  # drop intercept
    tbl["abs_z"] = tbl["z_coef"].abs()
    tbl = tbl.sort_values("abs_z", ascending=False).drop(columns="abs_z")
    return tbl


def raw_unit_coefs(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    res = fit_logit(df, features)
    ci = res.conf_int()
    ci.columns = ["ci_low", "ci_high"]
    odds = pd.DataFrame({
        "beta": res.params,
        "odds_ratio_per_unit": np.exp(res.params),
        "or_ci_low": np.exp(ci["ci_low"]),
        "or_ci_high": np.exp(ci["ci_high"]),
        "p": res.pvalues,
    }).loc[features]
    # Per-unit can be too granular for some features. Add per-meaningful-step OR.
    step = {
        "fb_velo_p95": 1.0,  # +1 mph
        "spin_rate_mean": 100.0,  # +100 rpm
        "breaking_pct": 0.05,  # +5 percentage points
        "extension_mean": 0.1,  # +0.1 ft
        "ivb_mean": 1.0,  # +1 inch
        "arm_angle_median": 5.0,  # +5 deg
        "is_submarine": 1.0,
        "arm_angle_missing": 1.0,
        "pitches_per_app": 5.0,
        "age": 1.0,
        "is_SP": 1.0,
        "fb_velo_p95_delta": 0.5,  # +0.5 mph change
        "fb_velo_mean_delta": 0.5,
        "spin_rate_delta": 50.0,  # +50 rpm change
        "breaking_pct_delta": 0.05,
        "pitches_per_app_delta": 2.0,
        "delta_available": 1.0,
    }
    odds["step"] = odds.index.map(step)
    odds["or_per_step"] = odds["odds_ratio_per_unit"] ** odds["step"]
    return odds


def cv_auc(df: pd.DataFrame, features: list[str], n_splits: int = 5) -> tuple[float, float]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs = []
    X = df[features].astype(float).values
    y = df["target"].astype(int).values
    for tr, te in skf.split(X, y):
        Xtr = sm.add_constant(pd.DataFrame(X[tr], columns=features))
        Xte = sm.add_constant(pd.DataFrame(X[te], columns=features))
        res = sm.Logit(y[tr], Xtr).fit(disp=False)
        probs = res.predict(Xte)
        aucs.append(roc_auc_score(y[te], probs))
    return float(np.mean(aucs)), float(np.std(aucs))


def top_decile_precision(df: pd.DataFrame, probs: np.ndarray) -> tuple[float, int]:
    n = len(df)
    k = max(1, n // 10)
    order = np.argsort(-probs)
    top_idx = order[:k]
    top_tj = df.iloc[top_idx]["target"].sum()
    return top_tj / k, k


def main():
    use_full = os.environ.get("TJ_FULL_COHORT") == "1"
    fp = CACHE / ("snapshots_full.parquet" if use_full else "snapshots_spike.parquet")
    df = pd.read_parquet(fp)
    df = prepare(df)
    print(f"dataset: {len(df)} rows  ({df['target'].sum()} TJ, {(df['target']==0).sum()} control)")
    print(f"by role: {df['role'].value_counts().to_dict()}")
    print(f"pitchers with full delta window (>=500 pitches): {int(df['delta_available'].sum())}")

    print("\n=== AUC comparison: levels-only vs levels+deltas ===")
    mean_l, std_l = cv_auc(df, LEVEL_FEATURES)
    mean_f, std_f = cv_auc(df, FEATURES)
    print(f"levels only        AUC = {mean_l:.3f} +/- {std_l:.3f}")
    print(f"levels + deltas    AUC = {mean_f:.3f} +/- {std_f:.3f}")
    print(f"delta contribution AUC gain = {mean_f - mean_l:+.3f}")

    print("\n=== STANDARDIZED coefficients on FULL feature set (ranked by |coef|) ===")
    print("positive coef => higher value increases TJ probability")
    z_tbl = standardized_coefs(df, FEATURES)
    print(z_tbl.to_string())

    print("\n=== RAW UNITS: odds ratios with confidence intervals ===")
    print("'or_per_step' = OR for a substantively-meaningful change (+1 mph velo, +100 rpm spin, +5 pp slider, +5 yrs age, etc.)")
    odds = raw_unit_coefs(df, FEATURES)
    print(odds.to_string())

    print("\n=== 5-fold CV AUC ===")
    mean, std = cv_auc(df, FEATURES)
    print(f"AUC = {mean:.3f} +/- {std:.3f}")

    # Final model on all data for score reporting
    res = fit_logit(df, FEATURES)
    probs = res.predict(sm.add_constant(df[FEATURES].astype(float)))
    df = df.copy()
    df["risk_score"] = probs

    print("\n=== top decile precision on full data ===")
    prec, k = top_decile_precision(df, probs.values)
    print(f"top {k} highest-scored pitchers: {prec:.1%} are TJ ({int(prec*k)} of {k})")

    print("\n=== top 15 highest risk scores (model's most-confident TJ predictions) ===")
    top = df.nlargest(15, "risk_score")[
        ["player","cohort","role","age","fb_velo_p95","spin_rate_mean",
         "breaking_pct","arm_angle_median","is_submarine","risk_score"]
    ]
    print(top.to_string(index=False))

    print("\n=== top 10 control pitchers by risk score (potential future-TJs to watch) ===")
    top_ctrl = df[df["cohort"]=="control"].nlargest(10, "risk_score")[
        ["player","anchor","role","age","fb_velo_p95","spin_rate_mean",
         "breaking_pct","arm_angle_median","risk_score"]
    ]
    print(top_ctrl.to_string(index=False))

    print("\n=== bottom 10 TJ pitchers by risk score (model misses) ===")
    bot_tj = df[df["cohort"]=="TJ"].nsmallest(10, "risk_score")[
        ["player","anchor","role","age","fb_velo_p95","spin_rate_mean",
         "breaking_pct","arm_angle_median","risk_score"]
    ]
    print(bot_tj.to_string(index=False))

    print("\n=== risk score distribution ===")
    summary = df.groupby("cohort")["risk_score"].describe()
    print(summary.to_string())

    # save scored snapshots
    out = CACHE / "scored_snapshots.parquet"
    df.to_parquet(out, index=False)
    print(f"\nsaved scored snapshots -> {out}")


if __name__ == "__main__":
    main()
