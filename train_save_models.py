# AI-generated out of laziness
"""
Train the final CatBoost / LightGBM / XGBoost models on train.csv and save
them under models/. Run this once, on the machine that prepares the repo.

predict.py only loads these files; it never trains.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping
from sklearn.model_selection import train_test_split

from feature_utils import (
    DROP,
    ID,
    TARGET,
    apply_bool_columns,
    apply_categories,
    clean_columns,
    detect_bool_columns,
    edit_features,
    fit_categories,
    map_ordinals,
)

HERE = Path(__file__).resolve().parent
TRAIN_CSV = HERE / "train.csv"
MODELS = HERE / "models"

# Fitted on the 3,600-row OOF split: CB 0.384, LGBM 0.488, XGB 0.127.
# OOF 0.6531.
WEIGHTS = [0.3843, 0.4883, 0.1273]


def build_training():
    train = clean_columns(pd.read_csv(TRAIN_CSV))
    if TARGET not in train.columns:
        raise ValueError(f"{TARGET!r} not found in {TRAIN_CSV}")

    train = train.drop_duplicates().dropna(subset=[ID]).reset_index(drop=True)

    y = np.log1p(train[TARGET].astype(float).to_numpy())
    strat = train["hours_bucket"].astype(str).to_numpy() if "hours_bucket" in train.columns else None

    bool_cols = detect_bool_columns(train)
    apply_bool_columns(train, bool_cols)
    map_ordinals(train)

    raw_features = [c for c in train.columns if c not in DROP]
    X = train[raw_features].copy()
    X = edit_features(X)

    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    categories = fit_categories(X, cat_cols)
    X = apply_categories(X, categories)

    meta = {
        "raw_features": raw_features,
        "final_features": list(X.columns),
        "cat_cols": cat_cols,
        "categories": categories,
        "bool_cols": bool_cols,
        "weights": WEIGHTS,
        "fallback_log_mean": float(y.mean()),
    }
    return X, y, strat, meta


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    X, y, strat, meta = build_training()
    print(f"train {X.shape}, cat {len(meta['cat_cols'])}", flush=True)

    if strat is not None and len(np.unique(strat)) > 1:
        X_tr, X_va, y_tr, y_va = train_test_split(
            X, y, test_size=0.1, random_state=42, stratify=strat
        )
    else:
        X_tr, X_va, y_tr, y_va = train_test_split(
            X, y, test_size=0.1, random_state=42
        )

    # ---------------------------------------------------------------- CatBoost
    # cb = CatBoostRegressor(
    #     iterations=4000, learning_rate=0.03, depth=8, l2_leaf_reg=10,
    #     loss_function="RMSE", eval_metric="RMSE", random_seed=42,
    #     od_type="Iter", od_wait=300, verbose=False, thread_count=-1,
    # )
    # cb.fit(
    #     X_tr, y_tr,
    #     cat_features=meta["cat_cols"],
    #     eval_set=(X_va, y_va),
    #     use_best_model=True,
    # )
    # best_cb = max(50, int(cb.get_best_iteration()) + 1)
    # print(f"CatBoost best iteration: {best_cb}", flush=True)
    #
    cb_full = CatBoostRegressor(
        iterations=5118,
        learning_rate=0.02026124970265711,
        depth=8,
        l2_leaf_reg=7.085376700296176,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=1,
        od_type="Iter",
        od_wait=488,
        seed=42,
        verbose=False,
        thread_count=-1,
    )
    cb_full.fit(X, y, cat_features=meta["cat_cols"], verbose=False)
    cb_full.save_model(str(MODELS / "catboost.cbm"), format="cbm")

    # ---------------------------------------------------------------- LightGBM
    lgb_params = dict(
        n_estimators=7749,
        learning_rate=0.013424929123824024,
        num_leaves=86,
        min_child_samples=50,
        subsample=0.6855434923912977,
        subsample_freq=1,
        colsample_bytree=0.36486475737339213,
        reg_lambda=7.145003233749852,
        reg_alpha=0.6794544072072265,
        random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb = LGBMRegressor(**lgb_params)
    lgb.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="rmse",
        callbacks=[early_stopping(300, verbose=False)],
    )
    best_lgb = max(50, int(getattr(lgb, "best_iteration_", 0) or lgb.n_estimators))
    print(f"LightGBM best iteration: {best_lgb}", flush=True)

    lgb_full = LGBMRegressor(**{**lgb_params, "n_estimators": best_lgb})
    lgb_full.fit(X, y)
    lgb_full.booster_.save_model(str(MODELS / "lightgbm.txt"))

    # ---------------------------------------------------------------- XGBoost
    xgb_params = dict(
        n_estimators=4642,
        learning_rate=0.011654102801583235,
        subsample=0.6614025970481872,
        colsample_bytree=0.5009688865419812,
        reg_lambda=2.9614999108757845,
        max_depth=10, min_child_weight=20,
        early_stopping_rounds=227,
        tree_method="hist", enable_categorical=True,
        eval_metric="rmse", random_state=42, n_jobs=-1,
    )
    xg = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=300)
    xg.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    best_xgb = max(50, int(xg.best_iteration) + 1)
    print(f"XGBoost best iteration: {best_xgb}", flush=True)

    xg_full = xgb.XGBRegressor(**{**xgb_params, "n_estimators": best_xgb})
    xg_full.fit(X, y, verbose=False)
    xg_full.save_model(str(MODELS / "xgboost.json"))

    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2))

    sizes = {p.name: p.stat().st_size for p in sorted(MODELS.iterdir())}
    print("saved:", {k: f"{v/1e6:.1f} MB" for k, v in sizes.items()}, flush=True)


if __name__ == "__main__":
    main()
