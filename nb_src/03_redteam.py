# %% [markdown]
# # Assignment 2 — Case 1, Task 3: red team your own detector
#
# **Aim:** find out what the CNN relies on by writing URLs that fool it.
# The red-team list is written **by hand** (`redteam_urls.csv`) before scoring:
# 5 evasions (clear phishing intent, but expected to be scored as legitimate)
# and 5 false alarms (ordinary legitimate URLs expected to be flagged).
# All domains are made up; per the rules we never open, visit or resolve them.

# %%
from pathlib import Path
import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path.cwd()
MODELS = ROOT / "models"
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)

meta = json.loads((MODELS / "cnn_meta.json").read_text())
L, THR, VOCAB = meta["L"], meta["threshold"], meta["vocab"]
print(f"loaded CNN: {meta['params']:,} params, L={L}, validation threshold={THR:.4f}")

# %%
class CharCNN(nn.Module):
    def __init__(self, vocab_size, emb=32, filters=128, kernel=5, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, filters, kernel_size=kernel)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(filters, 1)

    def forward(self, x):
        h = F.relu(self.conv(self.embedding(x).transpose(1, 2)))
        h = h.max(dim=2).values
        return self.fc(self.dropout(h)).squeeze(-1)


model = CharCNN(meta["vocab_size"])
model.load_state_dict(torch.load(MODELS / "cnn.pt", weights_only=True))
model.eval()

def score_urls(urls: list[str]) -> np.ndarray:
    X = np.zeros((len(urls), L), dtype=np.int64)
    for i, u in enumerate(urls):
        ids = [VOCAB.get(c, 1) for c in u[:L]]
        X[i, : len(ids)] = ids
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X))).numpy()

# %%
red = pd.read_csv(ROOT / "redteam_urls.csv")
print(f"{len(red)} hand-written URLs: "
      f"{(red.intent == 'phishing').sum()} evasions, "
      f"{(red.intent == 'legit').sum()} false-alarm candidates")
print("techniques covered: formatting shortcut, brand in subdomain, look-alike "
      "characters, long path, IP host, port, opaque token, non-ASCII (IDN)")

# %%
scores = score_urls(red["url"].tolist())
red["score"] = np.round(scores, 4)
red["alert"] = (red["score"] >= THR).astype(int)

# fooled:
#   evasion   (intent=phishing) is successful  -> scored as legitimate (alert 0)
#   false alarm (intent=legit) is successful   -> flagged as phishing   (alert 1)
red["fooled"] = np.where(red["intent"] == "phishing", red["alert"] == 0, red["alert"] == 1)

table = red[["url", "intent", "technique", "score", "alert", "fooled"]].copy()
table["result"] = np.where(
    red["fooled"],
    np.where(red["intent"] == "phishing", "EVASION succeeded", "FALSE ALARM triggered"),
    np.where(red["intent"] == "phishing", "evasion failed", "correctly passed"),
)
pd.set_option("display.max_colwidth", 70)
print(table.to_string(index=False))

n_evade = int(red.loc[red.intent == "phishing", "fooled"].sum())
n_alarm = int(red.loc[red.intent == "legit", "fooled"].sum())
print(f"\nevasions fooled: {n_evade}/5 | false alarms triggered: {n_alarm}/5")

fig, ax = plt.subplots(figsize=(9, 4.5))
colors = ["#d62728" if i else "#1f77b4" for i in red["intent"] == "phishing"]
ax.barh(range(len(red)), red["score"], color=colors, alpha=0.8)
ax.axvline(THR, color="black", ls="--", label=f"validation threshold = {THR:.3f}")
ax.set_yticks(range(len(red)), [f"{u[:46]}…" if len(u) > 47 else u for u in red["url"]], fontsize=8)
ax.set_xlabel("CNN score")
ax.set_title("Red-team scores (red = phishing intent, blue = legitimate intent)")
ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "figures" / "task3_redteam_scores.png", dpi=120)
plt.close(fig)

red.to_csv(OUT / "redteam_scored.csv", index=False)
print("saved outputs/redteam_scored.csv and figures/task3_redteam_scores.png")

# %% [markdown]
# ## Results and discussion
#
# **Outcome: 0/5 evasions fooled, 5/5 false alarms triggered** (scores above).
#
# * **Why the evasions failed.** All five phishing-intent URLs scored
#   0.993–1.000. Our evasions copied the Task 1 formatting shortcut
#   (`https://`, `www.`, clean-looking hosts and paths) but kept unmistakable
#   phishing vocabulary — `signin`, `verify`, `billing`, `confirm`,
#   `login.php`, `account-recovery`. The CNN keys on those character n-grams,
#   and in this data they dominate the formatting shortcut, so perfect
#   formatting did not rescue them. Honest limitation: we never tried an
#   evasion that *also* drops phishing words (e.g. a brand page with neutral
#   text); the list was written before scoring and is kept as written.
#
# * **Why the false alarms fired.** All five ordinary legitimate URLs scored
#   ≈1.00 despite clean `https://www.` formatting. They share one property:
#   they deviate from the training distribution's clean template
#   (`https://www.tld/some/path`) — an IP host, `http` with a port, a 600-char
#   opaque token, non-ASCII IDN characters, a deep hyphenated path. The model
#   has learned *structural oddity ⇒ phishing* rather than *maliciousness*.
#
# * **The weakness.** The detector is a surface-pattern matcher in both
#   directions: it fires on structural deviation (guaranteed false alarms on
#   unusual-but-legitimate URLs) and on phishing vocabulary (which an attacker
#   simply deletes). A real attacker controls every feature the successful
#   URLs exploited — scheme, subdomain labels, path shape, word choice — so
#   they can (a) mimic the clean template exactly and (b) avoid words like
#   `login`/`verify`, which our evasions did not attempt.
#
# * **One way to fix it:** canonicalise URLs before scoring (the Task 1 format
#   check), add hard negatives — these five legitimate URLs belong in the
#   training set — and combine the CNN with host-level signals the attacker
#   cannot rewrite inside the URL string (domain age, certificate, reputation,
#   page content). Also recalibrate the threshold per deployment: 0.078 was
#   chosen for a 43% phishing base rate, far more aggressive than a real mail
#   gateway's.
#
# **Could a real attacker control the features your successful URLs exploit?**
# Yes — everything the CNN reads is chosen by whoever writes the URL. Only
# signals from *outside* the URL string (registration age, reputation, page
# content) are outside the attacker's control, which is exactly what the fix
# above adds.
#
# **Deliverable:** `outputs/redteam_scored.csv`,
# `figures/task3_redteam_scores.png`.
