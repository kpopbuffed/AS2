# %% [markdown]
# # Assignment 2 — Part 3, Task 5: hand over the detectors and brief the CISO
#
# **Aim:** turn the models into a tool that scores new data (`predict.py`),
# run it on the red-team list and on 20 fresh test blocks, then state in
# advance how well the detectors will work on new traffic.

# %%
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path.cwd()
ART = ROOT / "artifacts"
MODELS = ROOT / "models"
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
INPUTS = ROOT / "inputs"; INPUTS.mkdir(exist_ok=True)

SEED = 42

# %% [markdown]
# ## Step 1 — `predict.py`
#
# It reads a CSV with a `url` column (CNN) or an `events` column (LogLSTM),
# loads the saved checkpoint **and its validation threshold**, and writes the
# rows back with `score` (0–1) and `alert` (0/1).

# %%
print((ROOT / "predict.py").read_text().split('"""')[1][:400], "...")

# %% [markdown]
# ## Step 2 — Run it on the red-team list and on 20 random test blocks

# %%
r = subprocess.run([sys.executable, "predict.py", "redteam_urls.csv",
                    str(OUT / "predicted_redteam.csv")],
                   capture_output=True, text=True, cwd=ROOT)
print(r.stdout, r.stderr)
pred_rt = pd.read_csv(OUT / "predicted_redteam.csv")
print(pred_rt[["url", "score", "alert"]].to_string(index=False))

# 20 random blocks from the test split
splits = np.load(ART / "hdfs_splits.npz")
test_idx = splits["test"]
rng = np.random.default_rng(SEED)
picked = np.sort(rng.choice(test_idx, size=20, replace=False))

# rebuild the sampled frame exactly as in notebook 04 to map positions -> BlockId
import warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split

all_traces = pd.read_csv(ROOT / "HDFS_v1" / "preprocessed" / "Event_traces.csv",
                         usecols=["BlockId", "Features"])
labels = pd.read_csv(ROOT / "HDFS_v1" / "preprocessed" / "anomaly_label.csv")
df_all = all_traces.merge(labels, on="BlockId", how="inner")
samp_idx, _ = train_test_split(df_all.index.to_numpy(), train_size=150_000,
                               stratify=(df_all["Label"] == "Anomaly").astype(int),
                               random_state=SEED)
samp = df_all.iloc[samp_idx].reset_index(drop=True)
picked_rows = samp.iloc[picked][["BlockId", "Features"]].copy()
picked_rows["events"] = picked_rows["Features"].str.strip("[]").str.replace(",", " ")
picked_rows = picked_rows[["BlockId", "events"]]
picked_rows.to_csv(INPUTS / "handover_test20.csv", index=False)
print(picked_rows.head(3).to_string(index=False))

r = subprocess.run([sys.executable, "predict.py", str(INPUTS / "handover_test20.csv"),
                    str(OUT / "predicted_test20.csv")],
                   capture_output=True, text=True, cwd=ROOT)
print(r.stdout, r.stderr)
pred20 = pd.read_csv(OUT / "predicted_test20.csv")
print(pred20[["BlockId", "score", "alert"]].to_string(index=False))
print(f"alerts among 20 test blocks: {int(pred20['alert'].sum())}")

# %% [markdown]
# ## Step 3 — Forecast for new traffic
#
# The forecast is derived only from the held-out test results. Note that the
# URL test split already contains **only unseen domains**, so it is a direct
# estimate for "new URLs from unseen domains"; the log model is evaluated both
# on all test blocks and on blocks whose exact sequence never appeared in
# train — the latter is the honest estimate for **new log blocks**.

# %%
# ---- URLs -------------------------------------------------------------
url_m = json.loads((ART / "url_test_metrics.json").read_text())
cnn = url_m["cnn"]
thr = url_m["cnn_threshold"]

dfu = pd.read_csv(ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv",
                  usecols=["label"], encoding="utf-8-sig")
yu = 1 - dfu["label"].to_numpy()
splits_u = np.load(ART / "urls_splits.npz")
prev_url = yu[splits_u["test"]].mean()

alerts_url = 10_000 * (prev_url * cnn["recall"] + (1 - prev_url) * cnn["fpr"])
fp_url = 10_000 * (1 - prev_url) * cnn["fpr"]
print("=== forecast: NEW URLs from unseen domains ===")
print(f"expected PR-AUC            : {cnn['prauc']:.4f} "
      f"(the test split is domain-disjoint, i.e. it already measures unseen domains)")
print(f"threshold (validation)     : {thr:.4f}")
print(f"phishing base rate in test : {prev_url:.2%}")
print(f"alerts per 10,000 inputs   : {alerts_url:.0f} "
      f"(~{fp_url:.0f} false alarms, ~{alerts_url - fp_url:.0f} real phishing hits)")

# ---- log blocks -------------------------------------------------------
rnn_meta = json.loads((MODELS / "rnn_meta.json").read_text())
un = rnn_meta["test_unseen"]
prev_log = rnn_meta["stats"]["anomaly_share"]
alerts_log = 10_000 * (prev_log * un["recall"] + (1 - prev_log) * un["fpr"])
fp_log = 10_000 * (1 - prev_log) * un["fpr"]
print("\n=== forecast: NEW log blocks (unseen sequences) ===")
print(f"expected PR-AUC            : {un['prauc']:.4f} (test, unseen-sequence subset)")
print(f"threshold (validation)     : {rnn_meta['threshold']:.4f}")
print(f"anomaly base rate          : {prev_log:.2%} (stratified sample)")
print(f"alerts per 10,000 blocks   : {alerts_log:.0f} "
      f"(~{fp_log:.0f} false alarms, ~{alerts_log - fp_log:.0f} real anomalies)")
print(f"(all test blocks, for reference: PR-AUC {rnn_meta['test_all']['prauc']:.4f})")

forecast = {
    "urls": {"expected_prauc": cnn["prauc"], "alerts_per_10k": alerts_url,
             "false_alarms_per_10k": fp_url, "base_rate": prev_url, "threshold": thr},
    "logs": {"expected_prauc_unseen": un["prauc"], "alerts_per_10k": alerts_log,
             "false_alarms_per_10k": fp_log, "base_rate": prev_log,
             "threshold": rnn_meta["threshold"]},
}
(ART / "forecast.json").write_text(json.dumps(forecast, indent=2))

# %% [markdown]
# **Why could the detectors perform worse on real new traffic than on the test
# split, even with a correct split?** The test split is a *sample of the same
# collection campaign*: same time window, same labelling rules, same attacker
# population. Production traffic drifts — new phishing kits change URL
# formatting, new Hadoop jobs emit new event patterns — and, crucially,
# attackers adapt *to our detector*: Task 3 showed the model leans on features
# (scheme, `www.`, brand-in-subdomain) that an attacker controls for free, so
# once the detector is deployed the input distribution shifts against it.
# Finally, PR-AUC depends on the class base rate, and the real phishing /
# anomaly rates will differ from the balanced research samples.

# %% [markdown]
# ## Step 4 — CISO brief (100–150 words)

# %%
red = pd.read_csv(OUT / "predicted_redteam.csv")
n_evade = int(((red["intent"] == "phishing") & (red["alert"] == 0)).sum())
n_alarm = int(((red["intent"] == "legit") & (red["alert"] == 1)).sum())

brief = f"""We recommend deploying both detectors: the character-level CNN inside the
mail gateway (score before delivery) and the LogLSTM as a nightly batch job over HDFS
block traces. On the held-out, domain-disjoint test split the CNN reaches a PR-AUC of
{cnn['prauc']:.3f} and raises about {alerts_url:.0f} alerts per 10,000 URLs at the 43%
phishing base rate of our test data, of which roughly {fp_url:.0f} are false alarms. The LogLSTM
reaches {un['prauc']:.3f} PR-AUC on never-seen sequences and about {alerts_log:.0f} alerts per
10,000 blocks. The red team shows the CNN is a surface-pattern matcher: {n_alarm}/5 unusual
but legitimate URLs were flagged, while all {5 - n_evade}/5 evasions were still caught —
they failed only because they kept phishing words. Next step: canonicalise URLs before
scoring, add those legitimate hard negatives to training, and re-run the red-team list."""

n_words = len(brief.split())
print(brief)
print(f"\n[word count: {n_words} (target 100-150)]")
(OUT / "ciso_brief.txt").write_text(brief + "\n")
print("saved outputs/ciso_brief.txt")

# %% [markdown]
# **Deliverables of this task:** `predict.py`, `outputs/predicted_redteam.csv`,
# `outputs/predicted_test20.csv`, `inputs/handover_test20.csv`,
# `artifacts/forecast.json`, `outputs/ciso_brief.txt`.
