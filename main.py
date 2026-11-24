import pandas as pd
import numpy as np
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import train_test_split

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

    df["flagsum"] = df[flags].sum(axis=1)
    df["n_missing"] = n_missing
    df["loc_x_flags"] = df["flagsum"] * np.log1p(df["lines_of_code"])
    df["commits_x_flags"] = df["flagsum"] * np.log1p(df["num_commits"])

    for col in logs:
        df["log_" + col] = np.log1p(df[col])
    return df
y_raw = train["hours_spent"].astype(float)
y = np.log1p(y_raw)
X = edit_features(train.drop(columns=["hours_spent", "log_hours", "hours_bucket"]))
for col in X.columns:
    if not pd.api.types.is_numeric_dtype(X[col]):
        X[col] = X[col].fillna("NA").astype(str).astype("category")
cat_cols = [col for col in X.columns if str(X[col].dtype) == "category"]

idx_tr, idx_va = train_test_split(np.arange(len(train)), test_size=0.2, random_state=1, stratify=train["hours_bucket"])

def fit_cb(X_train, y_train, X_test, y_test, cat_features, seed=1):
    model = CatBoostRegressor(
        iterations=4000,
        learning_rate=0.03,
        depth=8,
        l2_leaf_reg=10,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=seed,
        od_type="Iter",
        od_wait=300,
        verbose=False,
        thread_count=-1,
    )
    model.fit(
        X_train, y_train,
        cat_features=cat_features,
        eval_set=(X_test, y_test),
        use_best_model=True,
    )
    return model.predict(X_test)

X_train, X_test = X.iloc[idx_tr], X.iloc[idx_va]
y_train, y_test = y.iloc[idx_tr], y.iloc[idx_va]

