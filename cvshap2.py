import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import FeatureAgglomeration
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
from scipy.stats import spearmanr, t
import shap
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────────────────────────────────────
N_LIST = [8, 7, 6]
DIGITS = 3

# ─────────────────────────────────────────────────────────────────────────────
# Load dataset
# ─────────────────────────────────────────────────────────────────────────────
df = pd.read_csv('StressLevelDataset.csv')
X  = df.drop('stress_level', axis=1)
y  = df['stress_level']
n_features = X.shape[1]

print("Dataset Shape:", X.shape)
print("\nTarget Distribution:")
print(y.value_counts().sort_index())
print()

# 100 shared random instances for SHAP
np.random.seed(42)
sample_idx = np.random.choice(len(X), size=100, replace=False)
X_sample   = X.iloc[sample_idx].reset_index(drop=True)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def shap_top_features(shap_raw, feature_names):
    """Mean |SHAP| per feature, robust to any SHAP output layout."""
    n = len(feature_names)
    if hasattr(shap_raw, 'values'):
        shap_raw = shap_raw.values
    if isinstance(shap_raw, list):
        shap_raw = np.array(shap_raw)
    arr = np.array(shap_raw, dtype=float)
    feature_axes = [i for i, s in enumerate(arr.shape) if s == n]
    if len(feature_axes) == 0:
        raise ValueError(f"No axis of length n_features={n} in array shape {arr.shape}.")
    feat_ax = feature_axes[-1]
    arr      = np.moveaxis(arr, feat_ax, 0)
    arr      = arr.reshape(n, -1)
    mean_abs = np.abs(arr).mean(axis=1)
    return pd.Series(mean_abs, index=feature_names).sort_values(ascending=False)


def cv_ci(model, X_sub, y, cv=5, confidence=0.95):
    """'mean [lower, upper]' (3 decimals) using a t-interval over CV fold scores."""
    scores = cross_val_score(model, X_sub, y, cv=cv, scoring='accuracy')
    mean   = scores.mean()
    sem    = scores.std(ddof=1) / np.sqrt(len(scores))
    h      = sem * t.ppf((1 + confidence) / 2, len(scores) - 1)
    lower  = max(mean - h, 0.0)
    upper  = min(mean + h, 1.0)
    return f"{mean:.{DIGITS}f} [{lower:.{DIGITS}f}, {upper:.{DIGITS}f}]"


def exact_position_rate(top_n, top_nm1):
    """
    Compare the bottom (n-1) features of top_n (ranks 2..n) with top_nm1
    position by position. Returns fraction of identical positions.
    """
    bottom = top_n[1:]
    matches = sum(1 for a, b in zip(bottom, top_nm1) if a == b)
    return round(matches / len(top_nm1), DIGITS)

# ─────────────────────────────────────────────────────────────────────────────
# Model factories
# ─────────────────────────────────────────────────────────────────────────────
def make_rf():  return RandomForestClassifier(n_estimators=100, random_state=42)
def make_xgb(): return XGBClassifier(n_estimators=100, random_state=42, eval_metric='mlogloss')
def make_lr():  return LogisticRegression(max_iter=1000, random_state=42)

# ─────────────────────────────────────────────────────────────────────────────
# Ranking functions: each returns (full_ranking, reduced_ranking, cv_model_factory)
#   full_ranking    : all features ranked on the full data
#   reduced_ranking : remaining features ranked after dropping the #1 feature
# ─────────────────────────────────────────────────────────────────────────────
def rank_rf():
    m = make_rf().fit(X, y)
    full = pd.Series(m.feature_importances_, index=X.columns).sort_values(ascending=False)
    Xr = X.drop(full.index[0], axis=1)
    mr = make_rf().fit(Xr, y)
    red = pd.Series(mr.feature_importances_, index=Xr.columns).sort_values(ascending=False)
    return list(full.index), list(red.index), make_rf

def rank_xgb():
    m = make_xgb().fit(X, y)
    full = pd.Series(m.feature_importances_, index=X.columns).sort_values(ascending=False)
    Xr = X.drop(full.index[0], axis=1)
    mr = make_xgb().fit(Xr, y)
    red = pd.Series(mr.feature_importances_, index=Xr.columns).sort_values(ascending=False)
    return list(full.index), list(red.index), make_xgb

def rank_lr():
    m = make_lr().fit(X, y)
    full = pd.Series(np.abs(m.coef_).mean(axis=0), index=X.columns).sort_values(ascending=False)
    Xr = X.drop(full.index[0], axis=1)
    mr = make_lr().fit(Xr, y)
    red = pd.Series(np.abs(mr.coef_).mean(axis=0), index=Xr.columns).sort_values(ascending=False)
    return list(full.index), list(red.index), make_lr

def rank_rf_shap():
    m = make_rf().fit(X, y)
    full = shap_top_features(shap.TreeExplainer(m).shap_values(X_sample), X.columns)
    Xr = X.drop(full.index[0], axis=1)
    mr = make_rf().fit(Xr, y)
    red = shap_top_features(
        shap.TreeExplainer(mr).shap_values(Xr.iloc[sample_idx].reset_index(drop=True)),
        Xr.columns)
    return list(full.index), list(red.index), make_rf

def rank_xgb_shap():
    m = make_xgb().fit(X, y)
    full = shap_top_features(shap.TreeExplainer(m).shap_values(X_sample), X.columns)
    Xr = X.drop(full.index[0], axis=1)
    mr = make_xgb().fit(Xr, y)
    red = shap_top_features(
        shap.TreeExplainer(mr).shap_values(Xr.iloc[sample_idx].reset_index(drop=True)),
        Xr.columns)
    return list(full.index), list(red.index), make_xgb

def rank_lr_shap():
    m = make_lr().fit(X, y)
    bg = shap.sample(X, 50, random_state=42)
    full = shap_top_features(shap.LinearExplainer(m, bg).shap_values(X_sample), X.columns)
    Xr = X.drop(full.index[0], axis=1)
    mr = make_lr().fit(Xr, y)
    bg_r = shap.sample(Xr, 50, random_state=42)
    red = shap_top_features(
        shap.LinearExplainer(mr, bg_r).shap_values(Xr.iloc[sample_idx].reset_index(drop=True)),
        Xr.columns)
    return list(full.index), list(red.index), make_lr

def rank_fa():
    fa = FeatureAgglomeration(n_clusters=min(n_features, 20))
    fa.fit(X)
    full = pd.Series({c: abs(np.corrcoef(X[c], y)[0, 1]) for c in X.columns}
                     ).sort_values(ascending=False)
    Xr = X.drop(full.index[0], axis=1)
    red = pd.Series({c: abs(np.corrcoef(Xr[c], y)[0, 1]) for c in Xr.columns}
                    ).sort_values(ascending=False)
    return list(full.index), list(red.index), make_rf

def rank_hvgs():
    full = X.var().sort_values(ascending=False)
    Xr = X.drop(full.index[0], axis=1)
    red = Xr.var().sort_values(ascending=False)
    return list(full.index), list(red.index), make_rf

def rank_spearman():
    full = pd.Series({c: abs(spearmanr(X[c], y)[0]) for c in X.columns}
                     ).sort_values(ascending=False)
    Xr = X.drop(full.index[0], axis=1)
    red = pd.Series({c: abs(spearmanr(Xr[c], y)[0]) for c in Xr.columns}
                    ).sort_values(ascending=False)
    return list(full.index), list(red.index), make_rf

METHODS = [
    ('RF',       rank_rf),
    ('XGB',      rank_xgb),
    ('LR',       rank_lr),
    ('RF-SHAP',  rank_rf_shap),
    ('XGB-SHAP', rank_xgb_shap),
    ('LR-SHAP',  rank_lr_shap),
    ('FA',       rank_fa),
    ('HVGS',     rank_hvgs),
    ('Spearman', rank_spearman),
]

# ─────────────────────────────────────────────────────────────────────────────
# Compute rankings once per method
# ─────────────────────────────────────────────────────────────────────────────
rankings = {}
for i, (name, fn) in enumerate(METHODS, 1):
    print("=" * 60)
    print(f"{i}. {name}")
    print("=" * 60)
    full, red, factory = fn()
    rankings[name] = (full, red, factory)
    print(f"Full ranking              : {full}")
    print(f"Ranking after removing #1 : {red}\n")

# ─────────────────────────────────────────────────────────────────────────────
# Build a single table: (n, method, 95%CI, top n features, top n-1 features,
#                        exact position rate) for n = 8, 7, 6
# ─────────────────────────────────────────────────────────────────────────────
rows = []
for n in N_LIST:
    for name, _ in METHODS:
        full, red, factory = rankings[name]
        top_n   = full[:n]
        top_nm1 = red[:n - 1]
        rows.append({
            'n'                    : n,
            'method'               : name,
            '95%CI'                : cv_ci(factory(), X[top_n], y),
            'top n features'       : ', '.join(top_n),
            'top n-1 features'     : ', '.join(top_nm1),
            'exact position rate'  : exact_position_rate(top_n, top_nm1),
        })

results_df = pd.DataFrame(
    rows,
    columns=['n', 'method', '95%CI', 'top n features',
             'top n-1 features', 'exact position rate']
)

# ─────────────────────────────────────────────────────────────────────────────
# Print and save
# ─────────────────────────────────────────────────────────────────────────────
pd.set_option('display.max_colwidth', None, 'display.width', 250)
print("\n" + "=" * 60)
print("=== Summary Table (n = 8, 7, 6) ===")
print("=" * 60)
print(results_df.to_string(index=False))

results_df.to_csv('result.csv', index=False)
print("\nResults saved to result.csv")