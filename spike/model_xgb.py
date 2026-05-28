"""XGBoost on the P-500 snapshot. Apples-to-apples comparison with logistic regression.

Conservative settings to avoid overfitting on ~600 rows:
  - max_depth=3 (shallow interactions)
  - n_estimators=300 with early stopping inside CV
  - reg_lambda=1.0 (L2)
  - subsample=0.8, colsample_bytree=0.8 (stochasticity)
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from model import FEATURES, LEVEL_FEATURES, prepare

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.float_format", "{:.3f}".format)

CACHE = Path(__file__).resolve().parent / "cache"

PARAMS = dict(
    n_estimators=400,
    max_depth=3,
    learning_rate=0.05,
    reg_lambda=1.0,
    reg_alpha=0.0,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    objective="binary:logistic",
    eval_metric="auc",
    tree_method="hist",
    random_state=42,
    n_jobs=-1,
    verbosity=0,
)


def cv_auc_xgb(df: pd.DataFrame, features: list[str], n_splits: int = 5,
               early_stop_rounds: int = 30) -> tuple[float, float, list[int]]:
    X = df[features].astype(float).values
    y = df["target"].astype(int).values
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs = []
    best_iters = []
    for tr, te in skf.split(X, y):
        clf = xgb.XGBClassifier(**PARAMS, early_stopping_rounds=early_stop_rounds)
        clf.fit(X[tr], y[tr], eval_set=[(X[te], y[te])], verbose=False)
        probs = clf.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], probs))
        best_iters.append(clf.best_iteration)
    return float(np.mean(aucs)), float(np.std(aucs)), best_iters


def fit_final(df: pd.DataFrame, features: list[str], n_estimators: int) -> xgb.XGBClassifier:
    """Fit on all data using the median best-iteration from CV (no early stopping)."""
    params = dict(PARAMS)
    params["n_estimators"] = max(50, n_estimators)
    clf = xgb.XGBClassifier(**params)
    clf.fit(df[features].astype(float).values,
            df["target"].astype(int).values, verbose=False)
    return clf


def feature_importance(clf: xgb.XGBClassifier, features: list[str]) -> pd.DataFrame:
    gain = clf.get_booster().get_score(importance_type="gain")
    weight = clf.get_booster().get_score(importance_type="weight")
    # XGBoost names features f0, f1, ... if no feature_names set; we have indices
    name_map = {f"f{i}": name for i, name in enumerate(features)}
    rows = []
    for k, g in gain.items():
        name = name_map.get(k, k)
        rows.append({"feature": name, "gain": g, "splits": weight.get(k, 0)})
    out = pd.DataFrame(rows).sort_values("gain", ascending=False).reset_index(drop=True)
    return out


def main():
    use_full = os.environ.get("TJ_FULL_COHORT") == "1"
    fp = CACHE / ("snapshots_full.parquet" if use_full else "snapshots_spike.parquet")
    df = pd.read_parquet(fp)
    df = prepare(df)
    print(f"dataset: {len(df)} rows  ({df['target'].sum()} TJ, {(df['target']==0).sum()} control)")

    print("\n=== AUC comparison (5-fold CV) ===")
    auc_logreg_level = 0.585
    auc_logreg_full = 0.616
    mean_l, std_l, iters_l = cv_auc_xgb(df, LEVEL_FEATURES)
    mean_f, std_f, iters_f = cv_auc_xgb(df, FEATURES)
    print(f"                           AUC                  best_iters (per fold)")
    print(f"logreg levels only         {auc_logreg_level:.3f}")
    print(f"logreg levels + deltas     {auc_logreg_full:.3f}")
    print(f"xgb    levels only         {mean_l:.3f} +/- {std_l:.3f}        {iters_l}")
    print(f"xgb    levels + deltas     {mean_f:.3f} +/- {std_f:.3f}        {iters_f}")
    print(f"xgb delta gain over levels: {mean_f - mean_l:+.3f}")

    # Final model on all data, n_estimators = median best from CV
    n_final = int(np.median(iters_f)) + 1
    print(f"\nfinal model: n_estimators = {n_final} (median of CV best iters)")
    clf = fit_final(df, FEATURES, n_final)
    probs = clf.predict_proba(df[FEATURES].astype(float).values)[:, 1]
    df = df.copy()
    df["risk_score"] = probs

    print("\n=== feature importance (gain) ===")
    imp = feature_importance(clf, FEATURES)
    print(imp.to_string(index=False))

    print("\n=== top decile precision on full data ===")
    n = len(df)
    k = max(1, n // 10)
    top_idx = np.argsort(-probs)[:k]
    top_tj = df.iloc[top_idx]["target"].sum()
    print(f"top {k} highest-scored pitchers: {top_tj/k:.1%} are TJ ({int(top_tj)} of {k})")

    print("\n=== top 15 highest risk scores ===")
    top = df.nlargest(15, "risk_score")[
        ["player","cohort","role","age","fb_velo_p95","spin_rate_mean",
         "breaking_pct","arm_angle_median","fb_velo_mean_delta","risk_score"]
    ]
    print(top.to_string(index=False))

    print("\n=== top 10 control pitchers (XGB watch list) ===")
    top_ctrl = df[df["cohort"]=="control"].nlargest(10, "risk_score")[
        ["player","anchor","role","age","fb_velo_p95","spin_rate_mean",
         "breaking_pct","arm_angle_median","fb_velo_mean_delta","risk_score"]
    ]
    print(top_ctrl.to_string(index=False))

    print("\n=== bottom 10 TJ pitchers (still missed?) ===")
    bot_tj = df[df["cohort"]=="TJ"].nsmallest(10, "risk_score")[
        ["player","anchor","role","age","fb_velo_p95","spin_rate_mean",
         "breaking_pct","arm_angle_median","fb_velo_mean_delta","risk_score"]
    ]
    print(bot_tj.to_string(index=False))

    print("\n=== risk score distribution ===")
    summary = df.groupby("cohort")["risk_score"].describe()
    print(summary.to_string())

    # save xgb scores alongside logreg
    out = CACHE / "scored_snapshots_xgb.parquet"
    df.to_parquet(out, index=False)
    print(f"\nsaved -> {out}")

    # Cross-check: same pitcher in top-15 across both models?
    logreg_scored = pd.read_parquet(CACHE / "scored_snapshots.parquet")
    join = df[["player","anchor","risk_score"]].merge(
        logreg_scored[["player","anchor","risk_score"]],
        on=["player","anchor"], suffixes=("_xgb","_logreg")
    )
    join["both_top10pct"] = (
        (join["risk_score_xgb"].rank(pct=True) > 0.9)
        & (join["risk_score_logreg"].rank(pct=True) > 0.9)
    )
    print(f"\npitchers in top 10% on BOTH models: {join['both_top10pct'].sum()}")
    corr = join[["risk_score_xgb","risk_score_logreg"]].corr().iloc[0,1]
    print(f"Spearman-ish corr between model scores: {corr:.3f}")


if __name__ == "__main__":
    main()
