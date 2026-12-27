# %% [markdown]
# # Assignment 2 — Case 1, Task 1: URLs, domain split, TF-IDF baseline
#
# **Aim:** find what separates the classes in the PhiUSIIL data, build splits that
# share no domain, and set a baseline for the character-level CNN.
#
# Conventions used throughout the assignment: **1 = phishing / anomaly**,
# **0 = legitimate / normal**, all seeds fixed to **42**.

# %%
from pathlib import Path
import json
import random
import re
import warnings

import joblib

warnings.filterwarnings("ignore", category=FutureWarning)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ROOT = Path.cwd()
DATA = ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
ART = ROOT / "artifacts"; ART.mkdir(exist_ok=True)
MODELS = ROOT / "models"; MODELS.mkdir(exist_ok=True)
FIGS = ROOT / "figures"; FIGS.mkdir(exist_ok=True)

print("data:", DATA, "exists:", DATA.exists())

# %% [markdown]
# ## Step 1 — Load PhiUSIIL, invert the label
#
# In the released file `label = 1` means **legitimate**, so we invert it:
# `phishing = 1 - label`.

# %%
df = pd.read_csv(
    DATA,
    usecols=["URL", "Domain", "label"],
    dtype={"URL": str, "Domain": str},
    encoding="utf-8-sig",
)
df["label"] = 1 - df["label"].astype(int)          # 1 = phishing

n_rows = len(df)
n_domains = df["Domain"].nunique()
balance = df["label"].value_counts().sort_index()
print(f"rows: {n_rows:,}")
print(f"class balance: legitimate (0) = {balance[0]:,} ({balance[0]/n_rows:.2%}), "
      f"phishing (1) = {balance[1]:,} ({balance[1]/n_rows:.2%})")
print(f"unique domains: {n_domains:,}")

# %% [markdown]
# ## Step 2 — Compare the two classes (what separates them?)
#
# We only look at raw string properties of the URL: length histogram, the share
# that starts with `https://`, and the share that contains `www.`.

# %%
df["url_len"] = df["URL"].str.len()
df["is_https"] = df["URL"].str.lower().str.startswith("https://")
df["has_www"] = df["URL"].str.lower().str.contains("www.", regex=False)

summary = df.groupby("label").agg(
    n=("URL", "size"),
    mean_len=("url_len", "mean"),
    median_len=("url_len", "median"),
    share_https=("is_https", "mean"),
    share_www=("has_www", "mean"),
)
summary.index = ["legitimate (0)", "phishing (1)"]
print(summary.to_string())

# length histogram
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
bins = np.arange(0, 500, 10)
for lab, name, color in [(0, "legitimate", "#2ca02c"), (1, "phishing", "#d62728")]:
    axes[0].hist(df.loc[df.label == lab, "url_len"].clip(upper=500),
                 bins=bins, alpha=0.55, label=name, color=color, density=True)
axes[0].set_xlabel("URL length (clipped at 500)")
axes[0].set_ylabel("density")
axes[0].set_title("URL length by class")
axes[0].legend()

shares = summary[["share_https", "share_www"]]
shares.plot(kind="bar", ax=axes[1], color=["#1f77b4", "#ff7f0e"])
axes[1].set_ylim(0, 1.05)
axes[1].set_title("Share of URLs with https:// and www.")
axes[1].set_xticklabels(["legitimate", "phishing"], rotation=0)
axes[1].legend(["starts with https://", "contains www."])
fig.tight_layout()
fig.savefig(FIGS / "task1_class_comparison.png", dpi=120)
plt.close(fig)

# A single rule built from the two flags: "no https or no www => phishing"
rule_pred = (~df["is_https"] | ~df["has_www"]).astype(int)
acc_rule = (rule_pred == df["label"]).mean()
both = df["is_https"] & df["has_www"]
print(f"\nrule 'predict phishing when the URL lacks https:// or www.': accuracy = {acc_rule:.4f}")
print(f"share of URLs with both https:// and www.: {both.mean():.4f} "
      f"(class 0: {df.loc[df.label==0,'is_https'].mean():.4f} https / "
      f"{df.loc[df.label==0,'has_www'].mean():.4f} www; "
      f"class 1: {df.loc[df.label==1,'is_https'].mean():.4f} https / "
      f"{df.loc[df.label==1,'has_www'].mean():.4f} www)")

# %% [markdown]
# **Shortcut found:** surface formatting almost separates the classes on its own.
# Legitimate URLs are normalised (`https://`, leading `www.`, trailing `/`),
# phishing URLs usually are not — a rule that only looks at `https://` and `www.`
# already reaches ~96% accuracy. This is the shortcut we will attack in Task 3.

# %% [markdown]
# ## Step 3 — 70/15/15 split by domain (GroupShuffleSplit, seed 42)
#
# First cut out the 15% test groups, then cut 15/85 of the rest into validation.

# %%
gss1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
trainval_idx, test_idx = next(gss1.split(df, groups=df["Domain"]))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=SEED)
train_rel, val_rel = next(
    gss2.split(df.iloc[trainval_idx], groups=df["Domain"].iloc[trainval_idx])
)
train_idx = trainval_idx[train_rel]
val_idx = trainval_idx[val_rel]

splits = {"train": np.sort(train_idx), "val": np.sort(val_idx), "test": np.sort(test_idx)}
np.savez_compressed(ART / "urls_splits.npz", **splits)

dom = {k: set(df["Domain"].iloc[v]) for k, v in splits.items()}
print(f"rows:   train {len(splits['train']):,} ({len(splits['train'])/n_rows:.1%}) | "
      f"val {len(splits['val']):,} ({len(splits['val'])/n_rows:.1%}) | "
      f"test {len(splits['test']):,} ({len(splits['test'])/n_rows:.1%})")
print(f"domains: train {len(dom['train']):,} | val {len(dom['val']):,} | test {len(dom['test']):,}")

# zero-overlap check
pairs = [("train", "val"), ("train", "test"), ("val", "test")]
for a, b in pairs:
    shared = dom[a] & dom[b]
    print(f"shared domains {a} <-> {b}: {len(shared)}")
    assert len(shared) == 0, f"domain leakage between {a} and {b}"

shared_urls = (set(df["URL"].iloc[splits["train"]]) & set(df["URL"].iloc[splits["test"]]))
print(f"shared URL strings train <-> test: {len(shared_urls)}")
print("=> the three splits share 0 domains.")

# %% [markdown]
# **Why split by domain and not by URL?** Many URLs from the same domain share
# the same template, path structure and certificate style. A random URL split
# would put near-duplicate URLs of one domain into train and test, so the model
# could simply memorise domain fingerprints — the test score would describe
# "seen domains", while in production every new phishing domain is unseen.

# %% [markdown]
# ## Step 4 — TF-IDF baseline (char n-grams 3–5 + logistic regression)
#
# Vectoriser is fitted **on the training split only**; `C` is chosen on
# validation PR-AUC.

# %%
y = df["label"].to_numpy()
tr, va, te = splits["train"], splits["val"], splits["test"]

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=2,
    max_features=150_000,
    sublinear_tf=True,
    dtype=np.float32,
)
X_train = vectorizer.fit_transform(df["URL"].iloc[tr])
X_val = vectorizer.transform(df["URL"].iloc[va])
print("TF-IDF matrix:", X_train.shape)

c_scores = {}
for C in (0.1, 1.0, 10.0):
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=SEED)
    lr.fit(X_train, y[tr])
    prauc = average_precision_score(y[va], lr.predict_proba(X_val)[:, 1])
    c_scores[C] = prauc
    print(f"C = {C:>4}: validation PR-AUC = {prauc:.5f}")

best_C = max(c_scores, key=c_scores.get)
print(f"chosen C = {best_C} (validation PR-AUC {c_scores[best_C]:.5f})")

baseline = LogisticRegression(C=best_C, class_weight="balanced", max_iter=1000, random_state=SEED)
baseline.fit(X_train, y[tr])
_ = joblib.dump(vectorizer, MODELS / "tfidf_vectorizer.joblib")
_ = joblib.dump(baseline, MODELS / "tfidf_lr.joblib")
print("saved models/tfidf_vectorizer.joblib, models/tfidf_lr.joblib")

# %% [markdown]
# ## Step 5 — Format check
#
# Normalise every URL (lower-case, drop `http://` / `https://`, a leading `www.`
# and a trailing `/`), retrain the same baseline once and compare validation
# PR-AUC.

# %%
def normalise_url(u: str) -> str:
    u = u.lower().strip()
    if u.startswith("https://"):
        u = u[len("https://"):]
    elif u.startswith("http://"):
        u = u[len("http://"):]
    if u.startswith("www."):
        u = u[len("www."):]
    return u.rstrip("/")


df["url_norm"] = df["URL"].map(normalise_url)

vec_n = TfidfVectorizer(
    analyzer="char", ngram_range=(3, 5), min_df=2, max_features=150_000,
    sublinear_tf=True, dtype=np.float32,
)
X_train_n = vec_n.fit_transform(df["url_norm"].iloc[tr])
X_val_n = vec_n.transform(df["url_norm"].iloc[va])
lr_n = LogisticRegression(C=best_C, class_weight="balanced", max_iter=1000, random_state=SEED)
lr_n.fit(X_train_n, y[tr])
prauc_norm = average_precision_score(y[va], lr_n.predict_proba(X_val_n)[:, 1])

print(f"baseline (raw URLs)   validation PR-AUC = {c_scores[best_C]:.5f}")
print(f"format check (normalised) validation PR-AUC = {prauc_norm:.5f}")
print(f"change = {prauc_norm - c_scores[best_C]:+.5f}")

baseline_meta = {
    "C": float(best_C),
    "val_prauc_raw": float(c_scores[best_C]),
    "val_prauc_normalised": float(prauc_norm),
    "c_scores": {str(k): float(v) for k, v in c_scores.items()},
    "n_rows": int(n_rows),
    "n_domains": int(n_domains),
    "balance": {"legitimate": int(balance[0]), "phishing": int(balance[1])},
    "rule_accuracy": float(acc_rule),
}
(ART / "url_baseline_meta.json").write_text(json.dumps(baseline_meta, indent=2))

# %% [markdown]
# **What does the format check tell us?** After removing the surface formatting,
# the baseline loses part of its validation PR-AUC: a sizeable chunk of the
# original score came from the trivial `https://` / `www.` / trailing-slash
# normalisation difference between the two datasets, not from the URL content
# itself. The remaining drop shows the baseline also used real lexical patterns
# (n-grams such as `login`, `verify`, `.exe`, IP literals) — but the dataset is
# systematically formatted, so any model trained on raw strings will lean on
# that shortcut too (see Task 3).
#
# **Deliverables of this notebook:** `artifacts/urls_splits.npz`,
# `models/tfidf_vectorizer.joblib`, `models/tfidf_lr.joblib`,
# `artifacts/url_baseline_meta.json`, `figures/task1_class_comparison.png`.
