"""Re-tear prediction model.

Logistic regression + XGBoost on the re-tear dataset (29 positives, 175 negatives).

CAVEATS up front:
  - Small positives (n=29). CV will be noisy. Coefficients are exploratory.
  - Survivor bias in negatives: TJ-survivors who kept pitching long enough to
    accumulate 200+ post-TJ-1 pitches are by definition NOT immediate re-tears.
    Negatives skew older than positives (median age 32 vs 27).
  - `months_since_tj1` MUST be included as a feature to absorb this bias --
    longer values strongly correlate with the negative class for survival reasons,
    not biological reasons. Other coefficients are interpretable as "conditional
    on months-since-TJ-1, what predicts re-tear."
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from model_xgb import PARAMS as XGB_PARAMS

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 240)
pd.set_option("display.float_format", "{:.3f}".format)

CACHE = Path(__file__).resolve().parent / "cache"

FEATURES = [
    "fb_velo_p95",
    "fb_velo_mean",
    "spin_rate_mean",
    "breaking_pct",
    "extension_mean",
    "ivb_mean",
    "arm_angle_median",
    "is_submarine",
    "arm_angle_missing",
    "pitches_per_app",
    "age_at_anchor",
    "is_SP",
    "months_since_tj1",
    "fb_velo_p95_delta",
    "fb_velo_mean_delta",
    "spin_rate_delta",
    "breaking_pct_delta",
    "pitches_per_app_delta",
    "delta_available",
]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_SP"] = (df["role"] == "SP").astype(float)
    am_med = df["arm_angle_median"].median()
    df["arm_angle_median"] = df["arm_angle_median"].fillna(am_med)
    df["is_submarine"] = df["is_submarine"].fillna(0.0)
    for c in ("fb_velo_p95_delta", "fb_velo_mean_delta", "spin_rate_delta",
              "breaking_pct_delta", "pitches_per_app_delta"):
        df[c] = df[c].fillna(0.0)
    df["delta_available"] = df["delta_available"].fillna(0.0)
    df["arm_angle_missing"] = df["arm_angle_missing"].fillna(0.0)
    df = df.dropna(subset=FEATURES + ["target"]).reset_index(drop=True)
    return df


def descriptive(df: pd.DataFrame):
    print("\n=== mean feature comparison: re-tear (cases) vs single-TJ survivors (controls) ===")
    cmp_ = df.groupby("target")[FEATURES].mean().T
    cmp_.columns = ["control", "re_tear"]
    cmp_["diff"] = cmp_["re_tear"] - cmp_["control"]
    print(cmp_.to_string())


def standardized_coefs(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    z = df.copy()
    means = z[features].mean()
    stds = z[features].std().replace(0, np.nan)
    z[features] = (z[features] - means) / stds
    X = sm.add_constant(z[features].astype(float))
    y = z["target"].astype(int)
    res = sm.Logit(y, X).fit(disp=False, method="bfgs", maxiter=500)
    ci = res.conf_int()
    ci.columns = ["ci_low", "ci_high"]
    tbl = pd.DataFrame({
        "z_coef": res.params,
        "p": res.pvalues,
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
    }).loc[features]
    tbl["abs_z"] = tbl["z_coef"].abs()
    tbl = tbl.sort_values("abs_z", ascending=False).drop(columns="abs_z")
    return tbl


def cv_auc_logit(df: pd.DataFrame, features: list[str], n_splits: int = 5) -> tuple[float, float]:
    X = df[features].astype(float).values
    y = df["target"].astype(int).values
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs = []
    for tr, te in skf.split(X, y):
        Xtr = sm.add_constant(pd.DataFrame(X[tr], columns=features))
        Xte = sm.add_constant(pd.DataFrame(X[te], columns=features))
        try:
            r = sm.Logit(y[tr], Xtr).fit(disp=False, method="bfgs", maxiter=500)
            p = r.predict(Xte)
            aucs.append(roc_auc_score(y[te], p))
        except Exception:
            aucs.append(np.nan)
    return aucs


def cv_auc_xgb(df: pd.DataFrame, features: list[str], n_splits: int = 5) -> tuple[float, float, list[int]]:
    X = df[features].astype(float).values
    y = df["target"].astype(int).values
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs = []
    best_iters = []
    for tr, te in skf.split(X, y):
        params = {**XGB_PARAMS, "n_estimators": 300, "early_stopping_rounds": 30}
        clf = xgb.XGBClassifier(**params)
        clf.fit(X[tr], y[tr], eval_set=[(X[te], y[te])], verbose=False)
        probs = clf.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], probs))
        best_iters.append(clf.best_iteration)
    return float(np.mean(aucs)), float(np.std(aucs)), best_iters


def main():
    df = pd.read_parquet(CACHE / "retear_dataset.parquet")
    df = prepare(df)
    print(f"dataset: {len(df)} rows  ({int(df['target'].sum())} re-tears, "
          f"{int((df['target']==0).sum())} single-TJ survivors)")
    print(f"by role: {df['role'].value_counts().to_dict()}")
    print(f"\nNOTE: median months_since_tj1 = "
          f"{df[df['target']==1]['months_since_tj1'].median():.0f} (cases), "
          f"{df[df['target']==0]['months_since_tj1'].median():.0f} (controls). "
          f"Survivor bias: controls had more time without re-tearing.")

    descriptive(df)

    print("\n=== STANDARDIZED logistic regression coefficients ===")
    print("positive coef => higher value increases RE-TEAR probability")
    print("(conditional on months_since_tj1, which is the survivor-bias control)")
    tbl = standardized_coefs(df, FEATURES)
    print(tbl.to_string())

    print("\n=== 5-fold CV AUC (LOGREG) ===")
    aucs_l = cv_auc_logit(df, FEATURES)
    print(f"per-fold AUC: {[f'{a:.3f}' if not np.isnan(a) else 'fail' for a in aucs_l]}")
    valid = [a for a in aucs_l if not np.isnan(a)]
    if valid:
        print(f"mean AUC: {np.mean(valid):.3f} +/- {np.std(valid):.3f}")

    print("\n=== 5-fold CV AUC (XGBOOST) ===")
    mean_x, std_x, iters = cv_auc_xgb(df, FEATURES)
    print(f"AUC = {mean_x:.3f} +/- {std_x:.3f}  best_iters per fold: {iters}")

    # Final XGB model on all data
    params = {**XGB_PARAMS, "n_estimators": max(5, int(np.median(iters)) + 1)}
    clf = xgb.XGBClassifier(**params)
    clf.fit(df[FEATURES].astype(float).values, df["target"].astype(int).values, verbose=False)
    probs = clf.predict_proba(df[FEATURES].astype(float).values)[:, 1]
    df = df.copy()
    df["risk_score"] = probs

    print("\n=== XGBoost feature importance (gain) ===")
    gain = clf.get_booster().get_score(importance_type="gain")
    name_map = {f"f{i}": name for i, name in enumerate(FEATURES)}
    rows = [{"feature": name_map.get(k, k), "gain": g} for k, g in gain.items()]
    imp = pd.DataFrame(rows).sort_values("gain", ascending=False)
    print(imp.to_string(index=False))

    print("\n=== top 15 highest re-tear risk pitchers (all rows) ===")
    top = df.nlargest(15, "risk_score")[
        ["player","anchor","role","age_at_anchor","months_since_tj1",
         "fb_velo_p95","fb_velo_mean_delta","spin_rate_delta",
         "breaking_pct_delta","target","risk_score"]
    ]
    print(top.to_string(index=False))

    print("\n=== top 10 control (single-TJ survivor) by risk score -- the re-tear watch list ===")
    top_ctrl = df[df["target"]==0].nlargest(10, "risk_score")[
        ["player","anchor","role","age_at_anchor","months_since_tj1",
         "fb_velo_p95","fb_velo_mean_delta","spin_rate_delta",
         "breaking_pct_delta","risk_score"]
    ]
    print(top_ctrl.to_string(index=False))

    print("\n=== bottom 5 actual re-tears (model misses) ===")
    bot = df[df["target"]==1].nsmallest(5, "risk_score")[
        ["player","anchor","role","age_at_anchor","months_since_tj1",
         "fb_velo_p95","fb_velo_mean_delta","spin_rate_delta","risk_score"]
    ]
    print(bot.to_string(index=False))

    # save
    out = CACHE / "scored_retear.parquet"
    df.to_parquet(out, index=False)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
