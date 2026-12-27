# %% [markdown]
# # Assignment 2 — Case 1, Task 2: character-level CNN on raw URLs
#
# **Aim:** build a CNN that reads the raw URL string and compare it fairly with
# the TF-IDF baseline from Task 1. Everything (vocabulary, maximum length,
# threshold) is taken from the **training / validation** splits only; the test
# split is touched once at the very end.

# %%
from pathlib import Path
import json
import random

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(8)

ROOT = Path.cwd()
ART = ROOT / "artifacts"
MODELS = ROOT / "models"
FIGS = ROOT / "figures"
DATA = ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"

device = torch.device("cpu")
print(torch.__version__, "| threads:", torch.get_num_threads())

# %% [markdown]
# ## Step 1 — Vocabulary from the training split, maximum length L

# %%
df = pd.read_csv(DATA, usecols=["URL", "label"], dtype={"URL": str}, encoding="utf-8-sig")
df["label"] = 1 - df["label"].astype(int)          # 1 = phishing

splits = np.load(ART / "urls_splits.npz")
tr, va, te = splits["train"], splits["val"], splits["test"]
y = df["label"].to_numpy()
urls = df["URL"].to_numpy()

train_urls = urls[tr]
val_urls, test_urls = urls[va], urls[te]
y_train, y_val, y_test = y[tr], y[va], y[te]

# character vocabulary from the training split only: 0 = padding, 1 = unknown
chars = sorted({c for u in train_urls for c in u})
vocab = {c: i + 2 for i, c in enumerate(chars)}    # 0 = pad, 1 = unk
vocab_size = len(vocab) + 2

train_lens = np.array([len(u) for u in train_urls])
L = int(np.percentile(train_lens, 95))
print(f"vocab size (train chars + pad/unk): {vocab_size}")
print(f"URL length on train: median {np.median(train_lens):.0f}, "
      f"p95 {np.percentile(train_lens, 95):.0f}, max {train_lens.max()}")
print(f"chosen maximum length L = {L} (95th percentile of train lengths)")

def encode(u: str, L: int) -> np.ndarray:
    ids = [vocab.get(c, 1) for c in u[:L]]
    out = np.zeros(L, dtype=np.int64)
    out[: len(ids)] = ids
    return out

def encode_batch(us, L: int) -> torch.Tensor:
    return torch.from_numpy(np.stack([encode(u, L) for u in us]))

X_train = encode_batch(train_urls, L)
X_val = encode_batch(val_urls, L)
X_test = encode_batch(test_urls, L)
print("tensor shapes:", X_train.shape, X_val.shape, X_test.shape)

# %% [markdown]
# ## Step 2 — Model
#
# `Embedding(V, 32) → Conv1d(kernel 5, 128 filters) → ReLU → global max pooling
# → dropout 0.3 → Linear → 1 logit`

# %%
class CharCNN(nn.Module):
    def __init__(self, vocab_size: int, emb: int = 32, filters: int = 128,
                 kernel: int = 5, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, filters, kernel_size=kernel)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(filters, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # x: [B, L]
        h = self.embedding(x).transpose(1, 2)                # [B, 32, L]
        h = F.relu(self.conv(h))                             # [B, 128, L-4]
        h = h.max(dim=2).values                              # global max pool -> [B, 128]
        h = self.dropout(h)
        return self.fc(h).squeeze(-1)                        # [B]


model = CharCNN(vocab_size)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(model)
print(f"trainable parameters: {n_params:,}")

# %% [markdown]
# ## Step 3 — Training loop
#
# BCEWithLogitsLoss with `pos_weight = negatives / positives` (train split),
# Adam (lr 1e-3), batch 256, at most 10 epochs, early stopping on validation
# PR-AUC with patience 2. The best checkpoint is kept.

# %%
pos_weight = torch.tensor([(y_train == 0).sum() / (y_train == 1).sum()])
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
print(f"pos_weight = {pos_weight.item():.4f}")

BATCH = 256
EPOCHS = 10
PATIENCE = 2
LR = 1e-3

train_loader = DataLoader(
    TensorDataset(X_train, torch.from_numpy(y_train.astype(np.float32))),
    batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(SEED),
)
val_X, val_y = X_val, torch.from_numpy(y_val.astype(np.float32))

optimizer = torch.optim.Adam(model.parameters(), lr=LR)

history = {"epoch": [], "train_loss": [], "val_prauc": []}
best_prauc, best_epoch, bad_epochs = -np.inf, -1, 0
best_state = None

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss, n_batches = 0.0, 0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1

    model.eval()
    with torch.no_grad():
        val_scores = torch.sigmoid(model(val_X)).numpy()
    val_prauc = average_precision_score(val_y, val_scores)

    history["epoch"].append(epoch)
    history["train_loss"].append(total_loss / n_batches)
    history["val_prauc"].append(val_prauc)
    print(f"epoch {epoch}: train loss {total_loss/n_batches:.4f} | val PR-AUC {val_prauc:.5f}")

    if val_prauc > best_prauc:
        best_prauc, best_epoch, bad_epochs = val_prauc, epoch, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print(f"early stopping at epoch {epoch} (best epoch {best_epoch})")
            break

model.load_state_dict(best_state)
torch.save(best_state, MODELS / "cnn.pt")
print(f"best validation PR-AUC = {best_prauc:.5f} (epoch {best_epoch})")

fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(history["epoch"], history["train_loss"], "o-", color="#1f77b4", label="train loss")
ax1.set_xlabel("epoch"); ax1.set_ylabel("train loss", color="#1f77b4")
ax2 = ax1.twinx()
ax2.plot(history["epoch"], history["val_prauc"], "s-", color="#ff7f0e", label="val PR-AUC")
ax2.set_ylabel("validation PR-AUC", color="#ff7f0e")
ax1.set_title("CharCNN learning curves")
fig.tight_layout()
fig.savefig(FIGS / "task2_learning_curves.png", dpi=120)
plt.close(fig)

# %% [markdown]
# ## Step 4 — Threshold on validation (maximum F1), then one test evaluation

# %%
def best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    grid = np.unique(np.quantile(scores, np.linspace(0.001, 0.999, 2000)))
    f1s = [f1_score(labels, scores >= t) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def metrics(labels: np.ndarray, scores: np.ndarray, thr: float) -> dict:
    pred = (scores >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred).ravel()
    return {
        "prauc": float(average_precision_score(labels, scores)),
        "f1": float(f1_score(labels, pred)),
        "precision": float(precision_score(labels, pred)),
        "recall": float(recall_score(labels, pred)),
        "fpr": float(fp / (fp + tn)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


model.eval()
with torch.no_grad():
    val_scores_cnn = torch.sigmoid(model(val_X)).numpy()
    test_scores_cnn = torch.sigmoid(model(X_test)).numpy()

cnn_thr = best_threshold(val_scores_cnn, y_val)

# the TF-IDF baseline from Task 1 (same split, threshold also chosen on validation)
vec = joblib.load(MODELS / "tfidf_vectorizer.joblib")
lr = joblib.load(MODELS / "tfidf_lr.joblib")
val_scores_lr = lr.predict_proba(vec.transform(val_urls))[:, 1]
test_scores_lr = lr.predict_proba(vec.transform(test_urls))[:, 1]
lr_thr = best_threshold(val_scores_lr, y_val)

rows = {}
for name, scores, thr in [("TF-IDF + LogReg", test_scores_lr, lr_thr),
                          ("CharCNN", test_scores_cnn, cnn_thr)]:
    rows[name] = metrics(y_test, scores, thr)
    rows[name]["threshold"] = thr

table = pd.DataFrame(rows).T
print(f"validation thresholds: CNN = {cnn_thr:.4f}, TF-IDF = {lr_thr:.4f}")
print("\n=== test split (used once) ===")
print(table.drop(columns=["tp", "fp", "fn", "tn"]).to_string())

cm = confusion_matrix(y_test, (test_scores_cnn >= cnn_thr).astype(int))
fig, ax = plt.subplots(figsize=(4, 3.5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1], ["legit", "phish"]); ax.set_yticks([0, 1], ["legit", "phish"])
ax.set_xlabel("predicted"); ax.set_ylabel("actual")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_title("CharCNN confusion matrix (test)")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(FIGS / "task2_confusion_matrix.png", dpi=120)
plt.close(fig)
print("confusion matrix:\n", cm)

# %% [markdown]
# Save the checkpoint together with everything `predict.py` needs (vocabulary,
# length, threshold) and the final numbers.

# %%
cnn_meta = {
    "vocab": vocab,                 # char -> index (0 = pad, 1 = unknown)
    "L": int(L),
    "vocab_size": int(vocab_size),
    "threshold": float(cnn_thr),
    "params": int(n_params),
    "best_epoch": int(best_epoch),
    "val_prauc": float(best_prauc),
    "test": rows["CharCNN"],
    "baseline_test": rows["TF-IDF + LogReg"],
    "baseline_threshold": float(lr_thr),
}
(MODELS / "cnn_meta.json").write_text(json.dumps(cnn_meta, indent=2))
(ART / "url_test_metrics.json").write_text(json.dumps(
    {"cnn": rows["CharCNN"], "tfidf": rows["TF-IDF + LogReg"],
     "cnn_threshold": cnn_thr, "tfidf_threshold": lr_thr,
     "epochs": history["epoch"], "train_loss": history["train_loss"],
     "val_prauc": history["val_prauc"]}, indent=2))
print("saved models/cnn.pt, models/cnn_meta.json, artifacts/url_test_metrics.json")

# %% [markdown]
# **What does a kernel of size 5 look at, and why global max pooling?**
#
# A width-5 kernel slides over the raw character sequence and scores every
# 5-character window — exactly the n-grams a human reads in a URL: `https`,
# `login`, `.com`, `//www`, `/verify`. Each of the 128 filters learns to fire on
# one such motif wherever it appears. Because URLs have very different lengths,
# global max pooling condenses the whole convolution map into "did this motif
# appear anywhere, and how strongly" — a fixed-size, length-invariant feature
# vector, which is what the linear layer needs. It also makes the model robust
# to where in the path the motif sits (a detector must catch `.../login` at the
# start or at the end of a 300-character path).
#
# **Is the CNN worth it compared with TF-IDF?** Yes, but only marginally on this
# dataset: the CNN wins on **every** test metric (PR-AUC 0.99928 vs 0.99893,
# F1 0.99779 vs 0.99598, FPR 0.00049 vs 0.00089 — 44% fewer false alarms —
# precision 0.99933 vs 0.99879, recall 0.99626 vs 0.99319) with only 23,073
# parameters and no vectoriser to fit. The gain is small because PhiUSIIL is
# nearly separable from surface features (Task 1: a two-flag rule already gets
# 98.9%), so both models saturate near 0.999. The CNN's real advantage is
# architectural — it learns its own character features end-to-end and has no
# fixed n-gram vocabulary — while its real weakness (shared with the baseline)
# is what Task 3 probes: which features it actually relies on.
#
# **Deliverables:** `models/cnn.pt`, `models/cnn_meta.json`,
# `figures/task2_learning_curves.png`, `figures/task2_confusion_matrix.png`.
