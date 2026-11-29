import pandas as pd
import numpy as np
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import train_test_split, StratifiedKFold
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping
import xgboost as xgb
from scipy.optimize import minimize
import random

def rmsle(answer, prediction):
    real_pred = np.expm1(prediction)
    return root_mean_squared_log_error(answer, real_pred)

train = pd.read_csv("./train.csv")
train.columns = train.columns.str.strip().str.strip().str.replace(" ", "_")
train = train.drop_duplicates().dropna(subset=["project_id"]).reset_index(drop=True)

bool = {"True": 1, "False": 0, "true": 1, "false": 0, True: 1, False: 0}
for col in train.columns:
    vals = set(train[col].dropna().unique())
    if vals and vals <= set(bool):
        train[col] = train[col].map(bool)

for col, mapping in {
        "author_prior_projects": {"0": 0, "1-2": 1, "3-5": 2, "6+": 3},
        "author_account_age_years": {"<1": 0, "1-2": 1, "3-5": 2, "6+": 3},
        }.items():
    if col in train:
        train[col] = train[col].astype(str).str.strip().map(mapping)

flags = [
    "has_ci_config", "has_dockerfile", "has_backend", "has_database",
    "has_tests", "has_license", "has_docs_folder", "url_is_live",
    "has_custom_domain", "is_clone_or_tutorial", "mentions_ai_api",
    "is_multiplayer", "has_custom_art", "uses_game_engine",
    "readme_has_install_instructions", "is_forked_from_template",
    "is_mobile_responsive",
]

logs = [
    "num_commits", "active_commit_days", "project_span_days",
    "lines_added_total", "lines_deleted_total", "median_lines_per_commit",
    "max_lines_in_one_commit", "num_commit_authors", "num_branches",
    "num_merge_commits", "lines_of_code", "num_source_files",
    "num_directories", "num_languages", "num_dependencies",
    "avg_file_length", "num_image_files", "num_audio_files",
    "num_3d_model_files", "num_font_files", "asset_size_mb",
    "readme_word_count", "readme_num_headings", "readme_num_images",
    "readme_num_code_blocks", "page_weight_kb", "num_js_files_loaded",
    "num_internal_pages", "description_word_count", "stars", "forks",
    "num_issues", "num_pull_requests", "num_releases", "max_dir_depth",
    "num_test_files", "load_time_ms",
]


def edit_features(df):
    df = df.copy()
    n_missing = df.isna().sum(axis=1)

    df["commits_per_day"] = df["num_commits"] / df["active_commit_days"].replace(0, np.nan)
    df["lines_per_commit"] = df["lines_added_total"] / df["num_commits"].replace(0, np.nan)
    df["loc_per_file"] = df["lines_of_code"] / df["num_source_files"].replace(0, np.nan)
    df["loc_per_author"] = df["lines_of_code"] / df["num_commit_authors"].replace(0, np.nan)
    df["churn_ratio"] = df["lines_deleted_total"] / df["lines_added_total"].replace(0, np.nan)

    df["flagsum"] = df[[c for c in flags if c in df.columns]].sum(axis=1)
    df["n_missing"] = n_missing
    df["loc_x_flags"] = df["flagsum"] * np.log1p(df["lines_of_code"])
    df["commits_x_flags"] = df["flagsum"] * np.log1p(df["num_commits"])

    for col in logs:
        if col in df.columns:
            df["log_" + col] = np.log1p(df[col])
    return df
y_raw = train["hours_spent"].astype(float)
y = np.log1p(y_raw)
X = edit_features(train.drop(columns=["hours_spent", "log_hours", "hours_bucket", "project_id", "load_time_ms"]))
for col in X.columns:
    if not pd.api.types.is_numeric_dtype(X[col]):
        X[col] = X[col].fillna("NA").astype(str).astype("category")
cat_cols = [col for col in X.columns if str(X[col].dtype) == "category"]

idx_tr, idx_va = train_test_split(np.arange(len(train)), test_size=0.2, random_state=random.randint(1, 4294967295), stratify=train["hours_bucket"])
X_train, X_test = X.iloc[idx_tr], X.iloc[idx_va]
y_train, y_test = y.iloc[idx_tr], y.iloc[idx_va]

# CB
def fit_cb(X_train, y_train, X_test, y_test, cat_features, seed=1):
    model = CatBoostRegressor(
        iterations=5118,
        learning_rate=0.02026124970265711,
        depth=8,
        l2_leaf_reg=7.085376700296176,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=seed,
        od_type="Iter",
        od_wait=488,
    )
    model.fit(
        X_train, y_train,
        cat_features=cat_features,
        eval_set=(X_test, y_test),
        use_best_model=True,
    )
    return model.predict(X_test)

# LGBM
def fit_lgb(X_train, y_train, X_test, y_test, seed=1):
    model = LGBMRegressor(
        n_estimators=7961,
        learning_rate=0.010666709870156407,
        num_leaves=77,
        min_child_samples=32,
        subsample=0.666595758076703,
        subsample_freq=1,
        colsample_bytree=0.4036661408709556,
        reg_lambda=8.344168518213605,
        reg_alpha=0.5609906606423385,
        random_state=seed, n_jobs=-1, verbose=-1,
    )
    model.fit(
        X_train, y_train,
        eval_X=X_test, eval_y=y_test,
        eval_metric="rmse",
        callbacks=[early_stopping(300, verbose=False)],
    )
    return model.predict(X_test)

# XGB
def fit_xgb(X_train, y_train, X_test, y_test, seed=1):
    model = xgb.XGBRegressor(
        n_estimators=3671,
        learning_rate=0.011823493613984238,
        subsample=0.5482355987950082,
        colsample_bytree=0.3325734434910728,
        reg_lambda=2.6215441367187666,
        max_depth=10,
        min_child_weight=19,
        early_stopping_rounds=221,
        tree_method="hist", enable_categorical=True,
        eval_metric="rmse", random_state=seed, n_jobs=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )
    return model.predict(X_test)

# p_cb = fit_cb(X_train, y_train, X_test, y_test, cat_cols)
# p_lgb = fit_lgb(X_train, y_train, X_test, y_test)
# p_xgb = fit_xgb(X_train, y_train, X_test, y_test)
# print("CB RMSLE:", rmsle(y_raw.iloc[idx_va], p_cb))
# print("LGB RMSLE:", rmsle(y_raw.iloc[idx_va], p_lgb))
# print("XGB RMSLE:", rmsle(y_raw.iloc[idx_va], p_xgb))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random.randint(1, 4294967295))
strat = train["hours_bucket"].iloc[idx_tr].reset_index(drop=True)
oof = np.zeros((len(X_train), 3))

for fold, (train, test) in enumerate(skf.split(X_train, strat)):
    X_training, X_testing = X_train.iloc[train], X_train.iloc[test]
    y_training, y_testing = y_train.iloc[train], y_train.iloc[test]

    oof[test, 0] = fit_cb(X_training, y_training, X_testing, y_testing, cat_cols)
    oof[test, 1] = fit_lgb(X_training, y_training, X_testing, y_testing)
    oof[test, 2] = fit_xgb(X_training, y_training, X_testing, y_testing)

y_oof = y_train.to_numpy()

def blend_loss(w):
    w = np.abs(w) + 1e-12
    w = w / w.sum()
    return np.sqrt(np.mean((oof @ w - y_oof) ** 2))

res = minimize(
    blend_loss,
    np.full(3, 1 / 3),
    method="Nelder-Mead",
)

weights = np.abs(res.x) + 1e-12
weights = weights / weights.sum()

print("OOF blend RMSLE:", round(blend_loss(res.x), 4))

for j, name in enumerate(["CB", "LGBM", "XGB"]):
    score = rmsle(y_raw.iloc[idx_tr].to_numpy(), oof[:, j])
    print(f"{name} OOF RMSLE:", round(score, 4))

p_cb  = fit_cb(X_train, y_train, X_test, y_test, cat_cols, seed=random.randint(1, 4294967295))
p_lgb = fit_lgb(X_train, y_train, X_test, y_test, seed=random.randint(1, 4294967295))
p_xgb = fit_xgb(X_train, y_train, X_test, y_test, seed=random.randint(1, 4294967295))

p_blend = (
    weights[0] * p_cb
    + weights[1] * p_lgb
    + weights[2] * p_xgb
)

print("Weights:", weights)

y_va = y_raw.iloc[idx_va].to_numpy()

print("holdout CB:  ", rmsle(y_va, p_cb))
print("holdout LGBM:", rmsle(y_va, p_lgb))
print("holdout XGB:  ", rmsle(y_va, p_xgb))
print("holdout blend:", rmsle(y_va, p_blend))
