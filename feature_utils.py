# AI-generated code
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "hours_spent"
ID = "project_id"
DROP = {TARGET, "log_hours", "hours_bucket", ID, "load_time_ms"}

FLAGS = [
    "has_ci_config", "has_dockerfile", "has_backend", "has_database",
    "has_tests", "has_license", "has_docs_folder", "url_is_live",
    "has_custom_domain", "is_clone_or_tutorial", "mentions_ai_api",
    "is_multiplayer", "has_custom_art", "uses_game_engine",
    "readme_has_install_instructions", "is_forked_from_template",
    "is_mobile_responsive",
]

LOGS = [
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
    "num_test_files",
]

BOOL_MAP = {
    "True": 1, "False": 0, "true": 1, "false": 0,
    True: 1, False: 0, 1: 1, 0: 0,
}

ORDINAL = {
    "author_prior_projects": {"0": 0, "1-2": 1, "3-5": 2, "6+": 3},
    "author_account_age_years": {"<1": 0, "1-2": 1, "3-5": 2, "6+": 3},
}

UNSEEN = "__UNSEEN__"


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip().str.replace(" ", "_")
    return df


def detect_bool_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for col in df.columns:
        vals = set(df[col].dropna().unique())
        if vals and vals <= set(BOOL_MAP):
            cols.append(col)
    return cols


def apply_bool_columns(df: pd.DataFrame, bool_cols: list[str]) -> None:
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].map(BOOL_MAP)


def map_ordinals(df: pd.DataFrame) -> None:
    for col, mapping in ORDINAL.items():
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().map(mapping)


def edit_features(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FLAGS + LOGS if c not in df.columns and c not in DROP]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    df = df.copy()
    n_missing = df.isna().sum(axis=1)

    df["commits_per_day"] = df["num_commits"] / df["active_commit_days"].replace(0, np.nan)
    df["lines_per_commit"] = df["lines_added_total"] / df["num_commits"].replace(0, np.nan)
    df["loc_per_file"] = df["lines_of_code"] / df["num_source_files"].replace(0, np.nan)
    df["loc_per_author"] = df["lines_of_code"] / df["num_commit_authors"].replace(0, np.nan)
    df["churn_ratio"] = df["lines_deleted_total"] / df["lines_added_total"].replace(0, np.nan)

    df["flagsum"] = df[[c for c in FLAGS if c in df.columns]].sum(axis=1)
    df["n_missing"] = n_missing
    df["loc_x_flags"] = df["flagsum"] * np.log1p(df["lines_of_code"])
    df["commits_x_flags"] = df["flagsum"] * np.log1p(df["num_commits"])

    for col in LOGS:
        if col in df.columns:
            df["log_" + col] = np.log1p(df[col])

    return df


def fit_categories(df: pd.DataFrame, cat_cols: list[str]) -> dict[str, list[str]]:
    categories = {}
    for col in cat_cols:
        vals = set(df[col].astype(object).fillna("NA").astype(str).unique())
        vals.add("NA")
        vals.add(UNSEEN)
        categories[col] = sorted(vals)
    return categories


def apply_categories(
    df: pd.DataFrame, categories: dict[str, list[str]]
) -> pd.DataFrame:
    df = df.copy()
    for col, cats in categories.items():
        s = df[col].astype(object).fillna("NA").astype(str)
        s = s.where(s.isin(cats), UNSEEN)
        df[col] = pd.Categorical(s, categories=cats)
    return df
