import glob, os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.svm import SVR

SEED = 1
CACHE_DIR = "oof_cache"
os.makedirs(CACHE_DIR, exist_ok=True)
LOG_CAP = np.log1p(140.7)
train = pd.read_csv("./train.csv")

def rmsle(answer, prediction):
    return np.sqrt(np.mean((np.clip(prediction, 0, LOG_CAP) - answer) ** 2))

# ============ preprocessing (same as before) ============
ordinal_maps = {
    "author_prior_projects":    {"0": 0, "1-2": 1, "3-5": 2, "6+": 3},
    "author_account_age_years": {"<1": 0, "1-2": 1, "3-5": 2, "6+": 3},
}
bool_map = {True: 1., False: 0., "True": 1., "False": 0.,
            "true": 1., "false": 0., 1: 1., 0: 0.}

def prep(df):
    df = df.copy()
    for col, mapping in ordinal_maps.items():
        df[col] = df[col].astype(str).str.strip().map(mapping)
    for col in df.columns:
        vals = set(df[col].dropna().unique())
        if vals and vals <= set(bool_map):
            df[col] = df[col].map(bool_map)
    return df

def add_features(df):
    df = df.copy()
    n_missing = df.isna().sum(axis=1)          # raw blanks, before any ratios
    ratios = {
        "commits_per_active_day": ("num_commits", "active_commit_days"),
        "lines_per_active_day":   ("lines_added_total", "active_commit_days"),
        "loc_per_active_day":     ("lines_of_code", "active_commit_days"),
        "active_day_fraction":    ("active_commit_days", "project_span_days"),
        "lines_per_commit":       ("lines_added_total", "num_commits"),
        "loc_per_file":           ("lines_of_code", "num_source_files"),
        "desc_words_per_loc":     ("description_word_count", "lines_of_code"),
        "readme_words_per_loc":   ("readme_word_count", "lines_of_code"),
    }
    for name, (num, den) in ratios.items():
        df[name] = df[num].div(df[den].mask(df[den] == 0))
    df["n_missing"] = n_missing
    return df

# ============ data and folds (identical split) ============
strat = train["hours_bucket"]
y = np.log1p(train["hours_spent"])
X = add_features(prep(train.drop(columns=["project_id", "hours_spent", "log_hours", "hours_bucket"])))

dev, hold = train_test_split(np.arange(len(train)), random_state=SEED,
                             test_size=0.15, stratify=strat)
yd, strat_dev = y.iloc[dev], strat.iloc[dev]
yd_np = yd.to_numpy()
folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
             .split(np.zeros(len(dev)), strat_dev))

cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
num_cols = [c for c in X.columns if c not in cats]
print("categorical:", cats)

Xs = X.copy()
for c in cats:
    Xs[c] = Xs[c].fillna("missing").astype(str)
Xd = Xs.iloc[dev]

# ============ SVR pipeline ============
def make_pre():
    # quantile-transform first (it ignores NaN), then fill NaN with 0 (= the median
    # after the normal transform) and add "was missing" indicator columns
    num = make_pipeline(
        QuantileTransformer(n_quantiles=200, output_distribution="normal"),
        SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=True))
    cat = OneHotEncoder(handle_unknown="ignore", min_frequency=20)
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cats)])

def svr_oof(**svr_kwargs):
    oof = np.zeros(len(dev))
    for tr, va in folds:
        m = make_pipeline(make_pre(), SVR(**svr_kwargs))
        m.fit(Xd.iloc[tr], yd.iloc[tr])
        oof[va] = m.predict(Xd.iloc[va])
    return oof

n_feats = len(num_cols) + len(cats)
print(f"baseline (const): {yd_np.std():.4f}")

configs = {
    "C=0.5":            dict(C=0.5, epsilon=0.1),
    "C=1":              dict(C=1.0, epsilon=0.1),
    "C=3":              dict(C=3.0, epsilon=0.1),
    "C=1, gamma/2":     dict(C=1.0, epsilon=0.1, gamma=0.5 / n_feats),
    "C=3, gamma/2":     dict(C=3.0, epsilon=0.1, gamma=0.5 / n_feats),
}
results = {}
for name, kw in configs.items():
    results[name] = svr_oof(**kw)
    print(f"svr {name:14s} RMSLE = {rmsle(yd_np, results[name]):.4f}")

best = min(results, key=lambda k: rmsle(yd_np, results[k]))
best_oof = results[best]
print(f"\nbest: {best}  ({rmsle(yd_np, best_oof):.4f})")
np.save(f"{CACHE_DIR}/svr_seed{SEED}_full.npy", best_oof)

# ============ compare with TabPFN if its OOF is cached ============
files = glob.glob(f"{CACHE_DIR}/tabpfn_seed{SEED}_full_*.npy")
if files:
    tab = np.load(files[0])
    print(f"\nTabPFN RMSLE: {rmsle(yd_np, tab):.4f}   corr with SVR: {np.corrcoef(tab, best_oof)[0, 1]:.3f}")
    for w in (0.1, 0.2, 0.3, 0.5):
        print(f"  blend {1 - w:.1f} TabPFN + {w:.1f} SVR: {rmsle(yd_np, (1 - w) * tab + w * best_oof):.4f}")
