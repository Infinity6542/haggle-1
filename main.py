import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold, train_test_split

seed = 1
train = pd.read_csv("./train.csv")

def rmsle(answer, prediction):
    # max is 140.7 per the docs
    return np.sqrt(np.mean((np.clip(answer, 0, 140.7) - prediction) ** 2))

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

y = np.log1p(train["hours_spent"])
X = train.drop(columns=["project_id", "hours_spent", "log_hours", "hours_bucket"])

ordinal_maps = {
        "author_prior_projects": {"0": 0, "1-2": 1, "3-5": 2, "6+": 3},
        "author_account_age_years": {"<1": 0, "1-2": 1, "3-5": 2, "6+": 3}
}
bool_map = {True: 1., False: 0., "True": 1., "False": 0., "true": 1., "false": 0., 1: 1., 0: 0.}

X = prep(X)
cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]

X_lgb = X.copy()
for c in cat_cols:
    X_lgb[c] = X_lgb[c].astype("category")

X_cb = X.copy()
for c in cat_cols:
    X_cb[c] = X_cb[c].fillna("missing").astype(str)

dev, hold = train_test_split(np.arange(len(train)), random_state=seed, test_size=0.15)

kf = KFold(n_splits=5, shuffle=True, random_state=seed)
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

for fold, (tr, va) in enumerate(kf.split(Xd_lgb)):
    m = lgb.LGBMRegressor(**lgb_params, random_state=fold)
    m.fit(Xd_lgb.iloc[tr], yd.iloc[tr],
          eval_X=Xd_lgb.iloc[va], eval_y=yd.iloc[va],
          callbacks=[lgb.early_stopping(200, verbose=False)])
    oof_lgb[va] = m.predict(Xd_lgb.iloc[va])
    hold_lgb += m.predict(Xh_lgb) / kf.n_splits

    c = CatBoostRegressor(
        iterations=5000, learning_rate=0.03, depth=6, l2_leaf_reg=5,
        loss_function="RMSE", cat_features=cat_cols,
        early_stopping_rounds=200, random_seed=fold, verbose=0)
    c.fit(Xd_cb.iloc[tr], yd.iloc[tr], eval_set=(Xd_cb.iloc[va], yd.iloc[va]))
    oof_cb[va] = c.predict(Xd_cb.iloc[va])
    hold_cb += c.predict(Xh_cb) / kf.n_splits
    print(f"Fold no. {fold + 1}:")
    score("Blend", oof_lgb + oof_cb / 2, (hold_lgb + hold_cb) / 2)

print("\n\n\n\n")
score("LightGBM", oof_lgb, hold_lgb)
score("CatBoost", oof_cb,  hold_cb)
score("Blend", (oof_lgb + oof_cb) / 2, (hold_lgb + hold_cb) / 2)
print("Baseline (constant) RMSLE:", yh.sub(yd.mean()).pow(2).mean()**0.5)
