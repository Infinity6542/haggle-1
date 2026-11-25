# AI-generated code
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
import lightgbm as lgb

from feature_utils import (
    ID,
    TARGET,
    apply_bool_columns,
    apply_categories,
    clean_columns,
    edit_features,
    map_ordinals,
)

HERE = Path(__file__).resolve().parent
TRAIN_CSV = HERE / "train.csv"
TEST_CSV = HERE / "test.csv"
OUT_CSV = HERE / "predictions.csv"
MODELS = HERE / "models"


def load_meta() -> dict:
    path = MODELS / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run train_save_models.py first")
    return json.loads(path.read_text())


def read_test() -> tuple[pd.DataFrame, np.ndarray]:
    if not TEST_CSV.exists():
        raise FileNotFoundError(f"{TEST_CSV} not found")
    test = clean_columns(pd.read_csv(TEST_CSV, encoding="utf-8-sig"))
    if ID not in test.columns:
        raise ValueError(f"{ID!r} not found in {TEST_CSV}")
    ids = test[ID].fillna("").astype(str).to_numpy()
    return test, ids


def build_matrix(test: pd.DataFrame, meta: dict) -> pd.DataFrame:
    missing = [c for c in meta["raw_features"] if c not in test.columns]
    if missing:
        # Better a degraded prediction than a constant fallback.
        print(f"warning: test.csv is missing {missing}; filling with NaN", file=sys.stderr)

    X = test.reindex(columns=meta["raw_features"]).copy()
    apply_bool_columns(X, meta["bool_cols"])
    map_ordinals(X)
    X = edit_features(X)
    X = apply_categories(X, meta["categories"])
    X = X.reindex(columns=meta["final_features"])

    if X.columns.tolist() != meta["final_features"]:
        raise ValueError("Feature alignment failed")
    return X


def predict(X: pd.DataFrame, meta: dict) -> np.ndarray:
    w = np.asarray(meta["weights"], dtype=float)
    parts: list[np.ndarray] = []
    used: list[int] = []

    try:
        cb = CatBoostRegressor()
        cb.load_model(str(MODELS / "catboost.cbm"))
        parts.append(cb.predict(X))
        used.append(0)
    except Exception as exc:  # noqa: BLE001 - keep the other models alive
        print(f"warning: CatBoost unavailable: {exc}", file=sys.stderr)

    try:
        booster = lgb.Booster(model_file=str(MODELS / "lightgbm.txt"))
        parts.append(booster.predict(X))
        used.append(1)
    except Exception as exc:  # noqa: BLE001
        print(f"warning: LightGBM unavailable: {exc}", file=sys.stderr)

    try:
        xg = xgb.XGBRegressor()
        xg.load_model(str(MODELS / "xgboost.json"))
        parts.append(xg.predict(X))
        used.append(2)
    except Exception as exc:  # noqa: BLE001
        print(f"warning: XGBoost unavailable: {exc}", file=sys.stderr)

    if not parts:
        raise RuntimeError("no model could produce predictions")

    ww = w[used]
    ww = ww / ww.sum()
    pred_log = np.zeros(len(X), dtype=float)
    for weight, part in zip(ww, parts):
        pred_log += weight * part

    # Training target spans log1p(0.1)..log1p(140.7); cap wild extrapolation.
    pred_log = np.clip(pred_log, 0.0, 6.5)
    pred = np.expm1(pred_log)
    return np.nan_to_num(
        pred,
        nan=float(np.expm1(meta["fallback_log_mean"])),
        posinf=float(np.expm1(6.5)),
        neginf=0.0,
    )


def main() -> None:
    meta = load_meta()
    test, ids = read_test()
    X = build_matrix(test, meta)
    print(f"test {X.shape}, loaded models from {MODELS}", flush=True)

    pred = predict(X, meta)
    out = pd.DataFrame({ID: ids, TARGET: pred})
    out.to_csv(OUT_CSV, index=False)

    print(
        f"wrote {OUT_CSV} rows={len(out)} "
        f"min={pred.min():.3f} mean={pred.mean():.3f} max={pred.max():.3f}",
        flush=True,
    )


def fallback() -> None:
    """Write a valid file even if model loading or inference fails."""
    test = clean_columns(pd.read_csv(TEST_CSV, encoding="utf-8-sig"))
    ids = test[ID].fillna("").astype(str).to_numpy()
    try:
        mean_log = float(json.loads((MODELS / "meta.json").read_text())["fallback_log_mean"])
    except Exception:
        mean_log = float(np.log1p(pd.read_csv(TRAIN_CSV, encoding="utf-8-sig")[TARGET].astype(float)).mean())
    pred = np.full(len(test), np.expm1(mean_log))
    pd.DataFrame({ID: ids, TARGET: pred}).to_csv(OUT_CSV, index=False)
    print(f"wrote fallback predictions to {OUT_CSV}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        try:
            fallback()
        except Exception:
            traceback.print_exc()
            sys.exit(1)
