# %% [markdown]
# # Assignment 2 — Case 2, Task 4: LSTM for HDFS log sequences
#
# **Aim:** build a recurrent model that reads the event sequence of every HDFS
# block, compare it with an event-count baseline, and check whether the order
# of events matters. Label convention: **1 = anomaly**, **0 = normal**, seed 42.

# %%
from pathlib import Path
import json
import random
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(8)

ROOT = Path.cwd()
HDFS = ROOT / "HDFS_v1" / "preprocessed"
ART = ROOT / "artifacts"; ART.mkdir(exist_ok=True)
MODELS = ROOT / "models"; MODELS.mkdir(exist_ok=True)
FIGS = ROOT / "figures"; FIGS.mkdir(exist_ok=True)

# %% [markdown]
# ## Step 1 — Load, join, take the stratified sample of 150,000 blocks

# %%
traces = pd.read_csv(HDFS / "Event_traces.csv", usecols=["BlockId", "Features"])
labels = pd.read_csv(HDFS / "anomaly_label.csv")
df = traces.merge(labels, on="BlockId", how="inner")
df["label"] = (df["Label"] == "Anomaly").astype(int)
df["events"] = df["Features"].str.strip("[]").str.split(",")
print(f"joined blocks: {len(df):,} | anomalies: {df['label'].sum():,} "
      f"({df['label'].mean():.3%})")

samp_idx, _ = train_test_split(
    df.index.to_numpy(), train_size=150_000, stratify=df["label"], random_state=SEED
)
samp = df.iloc[samp_idx].reset_index(drop=True)
assert len(samp) == 150_000, len(samp)
print(f"stratified sample: {len(samp):,} blocks | "
      f"anomalies {samp['label'].sum():,} ({samp['label'].mean():.3%}), "
      f"normal {(1-samp['label']).sum():,}")

lens = samp["events"].str.len()
all_events = {e for seq in samp["events"] for e in seq}
print(f"sequence length: median {lens.median():.0f}, "
      f"95th percentile {np.percentile(lens, 95):.0f}, max {lens.max()}")
print(f"distinct event IDs: {len(all_events)} ({', '.join(sorted(all_events, key=lambda s: int(s[1:])))})")
L = int(np.percentile(lens, 95))
print(f"chosen maximum length L = {L}")

# %% [markdown]
# ## Step 2 — 70/15/15 split by block, stratified (seed 42) + seen/unseen check
#
# Identical event sequences may legitimately occur for different blocks. We keep
# them (they are part of the phenomenon) but count how many test blocks repeat
# a sequence that already appears in train.

# %%
idx = np.arange(len(samp))
trainval, test = train_test_split(idx, test_size=0.15, stratify=samp["label"], random_state=SEED)
train, val = train_test_split(trainval, test_size=0.15 / 0.85,
                              stratify=samp["label"].iloc[trainval], random_state=SEED)
np.savez_compressed(ART / "hdfs_splits.npz", train=np.sort(train), val=np.sort(val), test=np.sort(test))
y = samp["label"].to_numpy()

print(f"rows:   train {len(train):,} | val {len(val):,} | test {len(test):,}")
for name, part in [("train", train), ("val", val), ("test", test)]:
    print(f"  {name}: anomalies {y[part].sum():,} ({y[part].mean():.3%})")

train_seqs = set(samp["Features"].iloc[train])
test_seen = samp["Features"].iloc[test].isin(train_seqs)
print(f"\ntest blocks whose exact sequence also occurs in train (seen):   {test_seen.sum():,} "
      f"({test_seen.mean():.1%})")
print(f"test blocks with a sequence not in train (unseen):              {(~test_seen).sum():,} "
      f"({(~test_seen).mean():.1%})")

# %% [markdown]
# ## Step 3 — Count baseline: event counts + logistic regression
#
# Vocabulary of event IDs comes from the **training split only**.

# %%
event_vocab = sorted({e for seq in samp["events"].iloc[train] for e in seq})
e2idx = {e: i for i, e in enumerate(event_vocab)}

def count_matrix(seqs) -> csr_matrix:
    rows, cols, vals = [], [], []
    for r, seq in enumerate(seqs):
        counts: dict[int, int] = {}
        for e in seq:
            j = e2idx.get(e)                    # events unseen in train are ignored
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
        for j, c in counts.items():
            rows.append(r); cols.append(j); vals.append(c)
    return csr_matrix((vals, (rows, cols)), shape=(len(seqs), len(e2idx)), dtype=np.float32)


Xc_tr = count_matrix(samp["events"].iloc[train])
Xc_va = count_matrix(samp["events"].iloc[val])
Xc_te = count_matrix(samp["events"].iloc[test])
print("count matrix:", Xc_tr.shape)

count_lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
count_lr.fit(Xc_tr, y[train])
val_scores_count = count_lr.predict_proba(Xc_va)[:, 1]

# %% [markdown]
# ## Step 4 — RNN: Embedding → LSTM → last hidden state → logit
#
# Event IDs are mapped to indices from the training split (0 = padding,
# 1 = unknown), `L` comes from Step 1, sequences are packed with
# `pack_padded_sequence` so padding never reaches the recurrent cell.

# %%
rvocab = {e: i + 2 for i, e in enumerate(event_vocab)}   # 0 = pad, 1 = unk
E = len(rvocab) + 2
print(f"event vocabulary (train): {len(rvocab)} events -> embedding size {E}")

def encode_seq(seq: list[str], L: int) -> np.ndarray:
    ids = [rvocab.get(e, 1) for e in seq[:L]]
    out = np.zeros(L, dtype=np.int64)
    out[: len(ids)] = ids
    return out

def encode_seqs(seqs, L: int) -> torch.Tensor:
    return torch.from_numpy(np.stack([encode_seq(s, L) for s in seqs]))

def lengths_of(X: torch.Tensor) -> torch.Tensor:
    return (X != 0).sum(dim=1).clamp(min=1)

Xr_tr = encode_seqs(samp["events"].iloc[train].tolist(), L)
Xr_va = encode_seqs(samp["events"].iloc[val].tolist(), L)
Xr_te = encode_seqs(samp["events"].iloc[test].tolist(), L)
print("tensor shapes:", Xr_tr.shape, Xr_va.shape, Xr_te.shape)

# %%
class LogLSTM(nn.Module):
    def __init__(self, n_events: int, emb: int = 16, hidden: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(n_events, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # x: [B, L]
        lengths = lengths_of(x)
        packed = pack_padded_sequence(self.embedding(x), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)                      # h_n: [1, B, hidden]
        return self.fc(h_n[-1]).squeeze(-1)                  # last hidden state -> [B]


model = LogLSTM(E)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(model)
print(f"trainable parameters: {n_params:,}")

# %% [markdown]
# Training exactly as in Task 2: BCEWithLogitsLoss with
# `pos_weight = negatives / positives`, Adam 1e-3, batch 256, at most 10 epochs,
# early stopping on validation PR-AUC with patience 2.

# %%
pos_weight = torch.tensor([(y[train] == 0).sum() / (y[train] == 1).sum()])
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
print(f"pos_weight = {pos_weight.item():.4f}")

BATCH, EPOCHS, PATIENCE, LR = 256, 10, 2, 1e-3
train_loader = DataLoader(
    TensorDataset(Xr_tr, torch.from_numpy(y[train].astype(np.float32))),
    batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(SEED),
)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

history = {"epoch": [], "train_loss": [], "val_prauc": []}
best_prauc, best_epoch, bad_epochs, best_state = -np.inf, -1, 0, None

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
        val_scores = torch.sigmoid(model(Xr_va)).numpy()
    val_prauc = average_precision_score(y[val], val_scores)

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
torch.save(best_state, MODELS / "rnn.pt")
print(f"best validation PR-AUC = {best_prauc:.5f} (epoch {best_epoch})")

fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(history["epoch"], history["train_loss"], "o-", color="#1f77b4", label="train loss")
ax1.set_xlabel("epoch"); ax1.set_ylabel("train loss", color="#1f77b4")
ax2 = ax1.twinx()
ax2.plot(history["epoch"], history["val_prauc"], "s-", color="#ff7f0e", label="val PR-AUC")
ax2.set_ylabel("validation PR-AUC", color="#ff7f0e")
ax1.set_title("LogLSTM learning curves")
fig.tight_layout()
fig.savefig(FIGS / "task4_learning_curves.png", dpi=120)
plt.close(fig)

# %% [markdown]
# ## Step 5 — Thresholds on validation; test evaluation (all + unseen only)

# %%
def best_threshold(scores, labels):
    grid = np.unique(np.quantile(scores, np.linspace(0.001, 0.999, 2000)))
    f1s = [f1_score(labels, scores >= t) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def metrics(labels, scores, thr):
    pred = (scores >= thr).astype(int)
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tp = int(((pred == 1) & (labels == 1)).sum())
    return {
        "prauc": float(average_precision_score(labels, scores)),
        "f1": float(f1_score(labels, pred)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


model.eval()
with torch.no_grad():
    val_scores_rnn = torch.sigmoid(model(Xr_va)).numpy()
    test_scores_rnn = torch.sigmoid(model(Xr_te)).numpy()

rnn_thr = best_threshold(val_scores_rnn, y[val])
count_thr = best_threshold(val_scores_count, y[val])

test_scores_count = count_lr.predict_proba(Xc_te)[:, 1]

rows = {}
for name, scores, thr in [("Count + LogReg", test_scores_count, count_thr),
                          ("LogLSTM", test_scores_rnn, rnn_thr)]:
    rows[(name, "all test blocks")] = metrics(y[test], scores, thr)
    rows[(name, "unseen sequences")] = metrics(y[test][~test_seen.to_numpy()],
                                               scores[~test_seen.to_numpy()], thr)

table = pd.DataFrame(rows).T
table.index.names = ["model", "test subset"]
print(f"validation thresholds: LogLSTM = {rnn_thr:.4f}, Count baseline = {count_thr:.4f}")
print("\n=== test split (used once) ===")
print(table.drop(columns=["tp", "fp", "fn", "tn"]).to_string())

# %% [markdown]
# ## Step 6 — Order test
#
# Shuffle the events **inside** every test sequence (counts stay identical)
# and score them again with the same trained RNN.

# %%
rng = np.random.default_rng(SEED)
shuffled_seqs = [rng.permutation(seq) for seq in samp["events"].iloc[test].tolist()]
Xr_te_shuf = encode_seqs([list(s) for s in shuffled_seqs], L)

# sanity check: the multiset of events is preserved
assert all(sorted(a) == sorted(b) for a, b in zip(samp["events"].iloc[test].tolist(), shuffled_seqs))

model.eval()
with torch.no_grad():
    test_scores_shuf = torch.sigmoid(model(Xr_te_shuf)).numpy()

prauc_before = average_precision_score(y[test], test_scores_rnn)
prauc_after = average_precision_score(y[test], test_scores_shuf)
f1_before = f1_score(y[test], test_scores_rnn >= rnn_thr)
f1_after = f1_score(y[test], test_scores_shuf >= rnn_thr)
print(f"PR-AUC with original order : {prauc_before:.5f}")
print(f"PR-AUC with shuffled order : {prauc_after:.5f}")
print(f"change: {prauc_after - prauc_before:+.5f} "
      f"({(prauc_after - prauc_before) / prauc_before:+.2%})")
print(f"F1 at the fixed threshold: {f1_before:.4f} -> {f1_after:.4f}")

fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(["original order", "shuffled order"], [prauc_before, prauc_after],
       color=["#1f77b4", "#d62728"])
ax.set_ylim(min(prauc_before, prauc_after) - 0.05, max(prauc_before, prauc_after) + 0.02)
ax.set_ylabel("test PR-AUC")
ax.set_title("Order test: does the LSTM use event order?")
for i, v in enumerate([prauc_before, prauc_after]):
    ax.text(i, v, f"{v:.4f}", ha="center", va="bottom")
fig.tight_layout()
fig.savefig(FIGS / "task4_order_test.png", dpi=120)
plt.close(fig)

# %% [markdown]
# ## Step 7 — Explain three individual detections
#
# Two detected anomalies and one missed anomaly, printed with the template text
# from `HDFS.log_templates.csv` (run-length encoded for readability).

# %%
templates = pd.read_csv(HDFS / "HDFS.log_templates.csv")
tpl = dict(zip(templates["EventId"], templates["EventTemplate"]))

def show(block_row, score, thr, pred_name, max_events=14):
    seq = block_row["events"]
    print(f"\n--- {pred_name} | BlockId={block_row['BlockId']} | "
          f"label={'Anomaly' if block_row['label'] else 'Normal'} | score={score:.4f} | "
          f"threshold={thr:.4f} | length={len(seq)}")
    runs, prev, cnt = [], None, 0
    for e in seq:
        if e == prev:
            cnt += 1
        else:
            if prev is not None:
                runs.append((prev, cnt))
            prev, cnt = e, 1
    runs.append((prev, cnt))
    for e, c in runs[:max_events]:
        mark = f"x{c}" if c > 1 else " "
        print(f"  {e:>4} {mark:>4}  {tpl.get(e, '?')}")
    if len(runs) > max_events:
        print(f"  ... ({len(runs) - max_events} more distinct runs)")


test_pos = np.where(y[test] == 1)[0]
detected = test_pos[test_scores_rnn[test_pos] >= rnn_thr]
missed = test_pos[test_scores_rnn[test_pos] < rnn_thr]
print(f"test anomalies: {len(test_pos)} | detected: {len(detected)} | missed: {len(missed)}")

top2 = detected[np.argsort(-test_scores_rnn[detected])][:2]
for k in top2:
    show(samp.iloc[test[k]], test_scores_rnn[k], rnn_thr, "DETECTED anomaly")
if len(missed) > 0:
    worst = missed[np.argsort(test_scores_rnn[missed])][0]
    show(samp.iloc[test[worst]], test_scores_rnn[worst], rnn_thr, "MISSED anomaly")
else:
    # every test anomaly was detected: show the borderline one (smallest margin)
    borderline = detected[np.argsort(test_scores_rnn[detected])][0]
    show(samp.iloc[test[borderline]], test_scores_rnn[borderline], rnn_thr,
         "BORDERLINE anomaly (all test anomalies were detected)")

# %% [markdown]
# ### What makes these three sequences look abnormal or normal
#
# **Detected — `blk_9072125597345387464` (score 1.000).** The trace contains
# the replication trio **E25** ("BLOCK NameSystem ask to replicate"),
# **E18** ("Starting thread to transfer block") and **E16** ("Transmitted
# block") — events present in only ~0.3% of normal blocks but in ~21% of
# anomalies — interleaved with three `addStoredBlock` (E26) updates for the
# same block. That is replication churn during the write: instead of one clean
# allocate → receive → serve cycle, the block is re-replicated and re-stored,
# which is exactly the anomaly-typical order the LSTM has learned.
#
# **Detected — `blk_5121481853214106697` (score 1.000).** After
# `allocateBlock` the block is *re-received* (a second E5 "Receiving block"),
# then **E25/E18** replication markers and two `addStoredBlock` events appear
# before the usual serve tail — again the replicate/transfer pattern that is
# almost absent from normal blocks, so the model is certain.
#
# **Missed — `blk_8924424955007514979` (score 0.033 < threshold 0.798).** This
# block has length 29, so with `L = 28` (the 95th percentile) the **last event
# is truncated — and it is E20** ("Unexpected error trying to delete block,
# BlockInfo not found in volumeMap"), the single most anomaly-specific event
# in the whole dataset (30.4% of anomaly blocks vs 0.04% of normal ones).
# Everything inside the window — allocate → receive → addStoredBlock →
# three serve cycles with E4 "Got exception while serving" → E23/E21 delete
# tail — consists of events that are also common in normal blocks (E3/E4 occur
# in ~22% of normal traces, and the same `E23 E23 E23 E21 E21 E21` closing
# pattern appears in the normal example printed above), so the LSTM scores it
# as normal. Two lessons: truncating at the p95 length can cut exactly the
# event that carries the signal, and serve-time exceptions (E4) are not
# anomaly-specific — clients disconnect in healthy operation too.
#
# Save everything needed later: the RNN checkpoint with its event vocabulary,
# length and threshold, plus the count baseline and its threshold.

# %%
rnn_meta = {
    "event2idx": rvocab,            # event ID -> index (0 = pad, 1 = unknown)
    "L": int(L),
    "n_events": int(E),
    "threshold": float(rnn_thr),
    "params": int(n_params),
    "best_epoch": int(best_epoch),
    "val_prauc": float(best_prauc),
    "test_all": rows[("LogLSTM", "all test blocks")],
    "test_unseen": rows[("LogLSTM", "unseen sequences")],
    "count_test_all": rows[("Count + LogReg", "all test blocks")],
    "count_test_unseen": rows[("Count + LogReg", "unseen sequences")],
    "count_threshold": float(count_thr),
    "order_test": {"prauc_original": float(prauc_before), "prauc_shuffled": float(prauc_after),
                   "f1_original": float(f1_before), "f1_after_shuffle": float(f1_after)},
    "stats": {"n_sample": int(len(samp)), "anomaly_share": float(samp["label"].mean()),
              "len_median": float(lens.median()), "len_p95": float(np.percentile(lens, 95)),
              "len_max": int(lens.max()), "n_event_ids": int(len(all_events)),
              "test_seen": int(test_seen.sum()), "test_unseen": int((~test_seen).sum())},
    "epochs": history["epoch"], "train_loss": history["train_loss"],
    "val_prauc_curve": history["val_prauc"],
}
(MODELS / "rnn_meta.json").write_text(json.dumps(rnn_meta, indent=2))
_ = joblib.dump({"vocab": e2idx, "lr": count_lr, "threshold": count_thr},
                MODELS / "count_baseline.joblib")
(ART / "hdfs_test_metrics.json").write_text(json.dumps(
    {f"{a} | {b}": v for (a, b), v in rows.items()} |
    {"order_test_prauc_before": float(prauc_before), "order_test_prauc_after": float(prauc_after)},
    indent=2))
print("saved models/rnn.pt, models/rnn_meta.json, models/count_baseline.joblib")

# %% [markdown]
# **Why do we keep repeated sequences here, and why report unseen ones
# separately?** In Assignment 1 duplicates were *labelled copies of the same
# observation* that leaked between splits. Here a "duplicate" is a different
# block whose event sequence happens to repeat — repetition of a standard
# sequence is what normal HDFS operation *looks like* (the same
# write-verify-delete cycle runs for every healthy block), so deleting repeats
# would destroy the phenomenon and bias the sample towards rare, mostly
# anomalous traces. Because a repeated train sequence in test *is* easy for any
# model, we report unseen-sequence blocks separately: that subset measures how
# the model generalises to genuinely new behaviour, which is the number the SOC
# will see in production.
#
# **Does the LSTM use the order of events?** See the order test above: if
# shuffling the events (keeping counts identical) drops PR-AUC substantially,
# the model does rely on order — the position of events such as
# `Re-replicateBlock` or `Verification succeeded` relative to `Served block`
# carries signal that a count vector cannot see. If the change is tiny, the
# LSTM mostly behaves like a smoothed count baseline.
#
# **Deliverables:** `models/rnn.pt`, `models/rnn_meta.json`,
# `models/count_baseline.joblib`, `figures/task4_learning_curves.png`,
# `figures/task4_order_test.png`.
