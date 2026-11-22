import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.model_selection import StratifiedKFold, train_test_split

seed = 1
train = pd.read_csv("./train.csv")
# determined by the docs
LOG_CAP = np.log1p(140.7)

def rmsle(answer, prediction):
    return np.sqrt(np.mean((np.clip(prediction, 0, LOG_CAP) - answer) ** 2))

def prep(df):
    df = df.copy()
    for c, m in ordinal_maps.items():
        df[c] = df[c].astype(str).str.strip().map(m)
    for c in df.columns:
        vals = set(df[c].dropna().unique())
        if vals and vals <= set(bool_map):
            df[c] = df[c].map(bool_map)
    return df

def score(name, oof, hold):
    print(f"{name:9s} CV RMSLE={rmsle(yd, oof):.4f} HOLDOUT RMSLE={rmsle(yh, hold):.4f}")

def add_features(df):
    df = df.copy()
    def ratio(a, b):
        return df[a] / df[b].replace(0, np.nan)
    df["commits_per_active_day"] = ratio("num_commits", "active_commit_days")
    df["lines_per_active_day"] = ratio("lines_added_total", "active_commit_days")
    df["loc_per_active_day"] = ratio("lines_of_code", "active_commit_days")
    df["active_day_fraction"] = ratio("active_commit_days", "project_span_days")
    df["lines_per_commit"] = ratio("lines_added_total", "num_commits")
    df["loc_per_file"] = ratio("lines_of_code", "num_source_files")
    df["desc_words_per_loc"] = ratio("description_word_count", "lines_of_code")
    df["readme_words_per_loc"] = ratio("readme_word_count", "lines_of_code")
    df["n_missing"] = df.isna().sum(axis=1)
    return df

strat = train["hours_bucket"]
y = np.log1p(train["hours_spent"])
X = train.drop(columns=["project_id", "hours_spent", "log_hours", "hours_bucket"])

ordinal_maps = {
        "author_prior_projects": {"0": 0, "1-2": 1, "3-5": 2, "6+": 3},
        "author_account_age_years": {"<1": 0, "1-2": 1, "3-5": 2, "6+": 3}
}
bool_map = {True: 1., False: 0., "True": 1., "False": 0., "true": 1., "false": 0., 1: 1., 0: 0.}

X = add_features(prep(X))
cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]

X_lgb = X.copy()
for c in cat_cols:
    X_lgb[c] = X_lgb[c].astype("category")

X_cb = X.copy()
for c in cat_cols:
    X_cb[c] = X_cb[c].fillna("missing").astype(str)

dev, hold = train_test_split(np.arange(len(train)), random_state=seed, test_size=0.15, stratify=strat)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
oof_lgb = np.zeros(len(dev))
oof_cb = np.zeros(len(dev))
hold_lgb = np.zeros(len(hold))
hold_cb = np.zeros(len(hold))

lgb_params = dict(
    objective="regression", learning_rate=0.02, n_estimators=5000,
    num_leaves=15, min_child_samples=20,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
    reg_lambda=5.0, verbose=-1)

Xd_lgb, Xh_lgb = X_lgb.iloc[dev], X_lgb.iloc[hold]
Xd_cb,  Xh_cb  = X_cb.iloc[dev],  X_cb.iloc[hold]
yd, yh = y.iloc[dev], y.iloc[hold]

for fold, (tr, va) in enumerate(skf.split(Xd_lgb, strat.iloc[dev])):
    m = lgb.LGBMRegressor(**lgb_params, random_state=fold)
    m.fit(Xd_lgb.iloc[tr], yd.iloc[tr],
          eval_X=Xd_lgb.iloc[va], eval_y=yd.iloc[va],
          callbacks=[lgb.early_stopping(200, verbose=False)])
    oof_lgb[va] = m.predict(Xd_lgb.iloc[va])
    hold_lgb += m.predict(Xh_lgb) / skf.n_splits

    c = CatBoostRegressor(
        iterations=5000, learning_rate=0.03, depth=6, l2_leaf_reg=5,
        loss_function="RMSE", cat_features=cat_cols,
        early_stopping_rounds=200, random_seed=fold, verbose=0)
    c.fit(Xd_cb.iloc[tr], yd.iloc[tr], eval_set=(Xd_cb.iloc[va], yd.iloc[va]))
    oof_cb[va] = c.predict(Xd_cb.iloc[va])
    hold_cb += c.predict(Xh_cb) / skf.n_splits
    fold_pred = (oof_lgb[va] + oof_cb[va]) / 2
    print(f"Fold {fold + 1}: blend RMSLE = {rmsle(yd.iloc[va], fold_pred):.4f}")
    if fold == 4:
# ---------- LightGBM ----------
        lgb_importance = pd.Series(
            m.booster_.feature_importance(importance_type="gain"),
            index=Xd_lgb.columns,
        )

# Express each feature's gain as a percentage of the total
        lgb_importance = (
            100 * lgb_importance / lgb_importance.sum()
        ).sort_values(ascending=False)

        print("\nLightGBM: share of total gain (%)")
        print(lgb_importance.head(15).round(2).to_string())


# ---------- CatBoost ----------
        cb_importance = pd.Series(
            np.asarray(c.get_feature_importance(), dtype=float),
            index=Xd_cb.columns,
        ).sort_values(ascending=False)

        print("\nCatBoost: feature importance")
        print(cb_importance.head(15).round(2).to_string())

print("\n\n\n\n")
score("LightGBM", oof_lgb, hold_lgb)
score("CatBoost", oof_cb,  hold_cb)
score("Blend", (oof_lgb + oof_cb) / 2, (hold_lgb + hold_cb) / 2)
print("Baseline (constant) RMSLE:", yh.sub(yd.mean()).pow(2).mean()**0.5)
