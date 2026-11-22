import os, time
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

# ============ switches ============
SMOKE         = True    # True: first fold only (timing + sanity). False: full 5-fold OOF
SEED          = 1
N_ESTIMATORS  = 8       # TabPFN ensemble size; lower = faster, higher = slightly better
PRED_CHUNK    = 512     # predict in chunks to limit GPU memory
REQUIRE_GPU   = True    # stop instead of silently falling back to CPU
CACHE_DIR     = "oof_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# ============ GPU check ============
print("torch:", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    DEVICE = "cuda"
elif REQUIRE_GPU:
    raise SystemExit("No GPU visible to torch. Install a CUDA (or ROCm) build of torch, "
                     "or set REQUIRE_GPU = False to run on CPU.")
else:
    DEVICE = "cpu"
    os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")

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
    n_missing = df.isna().sum(axis=1)
    def ratio(a, b):
        return df[a] / df[b].replace(0, np.nan)
    df["commits_per_active_day"] = ratio("num_commits", "active_commit_days")
    df["lines_per_active_day"]   = ratio("lines_added_total", "active_commit_days")
    df["loc_per_active_day"]     = ratio("lines_of_code", "active_commit_days")
    df["active_day_fraction"]    = ratio("active_commit_days", "project_span_days")
    df["lines_per_commit"]       = ratio("lines_added_total", "num_commits")
    df["loc_per_file"]           = ratio("lines_of_code", "num_source_files")
    df["desc_words_per_loc"]     = ratio("description_word_count", "lines_of_code")
    df["readme_words_per_loc"]   = ratio("readme_word_count", "lines_of_code")
    df["n_missing"]              = n_missing
    return df

# ============ data and folds (identical split to the other script) ============
strat = train["hours_bucket"]
y = np.log1p(train["hours_spent"])
X = add_features(prep(train.drop(columns=["project_id", "hours_spent", "log_hours", "hours_bucket"])))

dev, hold = train_test_split(np.arange(len(train)), random_state=SEED,
                             test_size=0.15, stratify=strat)
yd, strat_dev = y.iloc[dev], strat.iloc[dev]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(skf.split(np.zeros(len(dev)), strat_dev))
if SMOKE:
    folds = folds[:1]

# ============ TabPFN input: everything numeric, NaN kept as NaN ============
cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
print("categorical:", cats)
X_tab = X.copy()
for c in cats:
    codes = X_tab[c].astype("category").cat.codes.astype(float)
    X_tab[c] = codes.where(codes >= 0, np.nan)
cat_idx = [X_tab.columns.get_loc(c) for c in cats]
Xd = X_tab.iloc[dev].to_numpy(dtype=float)
yd_np = yd.to_numpy()

# ============ TabPFN OOF ============
from tabpfn import TabPFNRegressor

def predict_chunked(model, Xv):
    parts = [np.asarray(model.predict(Xv[i:i + PRED_CHUNK]))
             for i in range(0, len(Xv), PRED_CHUNK)]
    return np.concatenate(parts)

oof = np.full(len(dev), np.nan)
for i, (tr, va) in enumerate(folds):
    t0 = time.time()
    model = TabPFNRegressor(
        device=DEVICE,
        n_estimators=N_ESTIMATORS,
        categorical_features_indices=cat_idx,
        random_state=SEED,
    )
    model.fit(Xd[tr], yd_np[tr])
    oof[va] = predict_chunked(model, Xd[va])
    fold_rmsle = rmsle(yd_np[va], oof[va])
    print(f"fold {i + 1}/{len(folds)}: RMSLE={fold_rmsle:.4f}  ({time.time() - t0:.0f}s)")
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

# ============ save and report ============
path = f"{CACHE_DIR}/tabpfn_seed{SEED}_{'smoke' if SMOKE else 'full'}.npy"
np.save(path, oof)
print("saved:", path)

mask = ~np.isnan(oof)
print(f"\nscored rows: {mask.sum()}")
print(f"TabPFN RMSLE: {rmsle(yd_np[mask], oof[mask]):.4f}")
print(f"baseline (const): {np.sqrt(np.mean((yd_np[mask] - yd_np[mask].mean()) ** 2)):.4f}")

# compare with cached LightGBM / CatBoost OOFs if they exist (same folds, same rows)
suffix = "smoke" if SMOKE else "full"
for name in ["lgb", "cb"]:
    p = f"{CACHE_DIR}/{name}_seed{SEED}_{suffix}.npy"
    if os.path.exists(p):
        other = np.load(p)
        m2 = mask & ~np.isnan(other)
        print(f"{name:4s} RMSLE: {rmsle(yd_np[m2], other[m2]):.4f}   "
              f"corr with tabpfn: {np.corrcoef(oof[m2], other[m2])[0, 1]:.3f}   "
              f"blend 50/50: {rmsle(yd_np[m2], (oof[m2] + other[m2]) / 2):.4f}")
