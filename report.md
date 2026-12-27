# Assignment 2 — Operation Night Shift: CNN for Phishing URLs and LSTM for Log Anomalies

**Course:** Deep Learning in Cybersecurity, Weeks 3–4 · **Team:** CS2404 — Zhaxylykov Mukhamed · **Seed:** 42 throughout

## 1. Abstract

We built two deep-learning detectors for the night-shift SOC: a character-level
CNN that scores raw URLs for phishing (PhiUSIIL, 235,795 URLs) and a 1-layer
LSTM that scores HDFS block event sequences for anomalies (Loghub HDFS_v1,
150,000 sampled blocks). Both were compared against simple baselines
(TF-IDF + logistic regression; event counts + logistic regression) on
leakage-controlled, domain/block-disjoint splits. On the single use of each
test split the CNN reaches **PR-AUC 0.9993** (baseline 0.9989) and the LSTM
**PR-AUC 0.9870** overall / **0.9575** on never-seen sequences (baseline
0.9544 / 0.9078). An order test shows the LSTM depends on event order
(shuffling drops PR-AUC by 96%). A red-team list of 10 hand-written URLs shows
the CNN is a surface-pattern matcher: it flagged **5/5 unusual but legitimate
URLs** while all 5 evasions were still caught. We hand over `predict.py`, both
checkpoints and validation thresholds, and forecast performance on new traffic.

## 2. Introduction

Two alerts arrived within ten minutes. **Case 1 (the phishing wave):** staff
receive emails with links to fake login pages; the vendor's URL classifier is a
black box, so we train our own from labelled URLs, find what it actually learns,
and try to fool it before an attacker does. **Case 2 (the silent cluster):** the
HDFS research cluster writes millions of log lines per day and some blocks fail
silently; the infrastructure team needs a model that reads each block's event
sequence and alerts on abnormal ones. We set out to measure three things: how
well each detector generalises to inputs it has never seen (unseen domains,
unseen sequences), which shortcuts each model relies on, and how the numbers
translate into expected false alarms in production. Everything below follows the
three standing rules: no test data influences any choice, every threshold comes
from validation, and every reported score is explainable.

## 3. URL detection: data, split, baseline and CNN (Tasks 1–2)

**Data.** PhiUSIIL has 235,795 URLs — 134,850 legitimate (57.19%) and 100,945
phishing (42.81%) — from 220,086 unique domains; the released `label = 1` means
legitimate, so we inverted it (1 = phishing). Class comparison (Fig. A.1):
legitimate URLs are short (median 27, mean 27.2) and **100% start with
`https://` and contain `www.`**; phishing URLs are longer (median 34, mean
46.2) with only 48.7% `https://` and 41.5% `www.`. The single rule *"predict
phishing if the URL lacks `https://` or `www.`"* reaches **98.94% accuracy** —
this is the shortcut: the two datasets are formatted differently, and any model
on raw strings will lean on it.

**Split.** 70/15/15 with `GroupShuffleSplit(groups=Domain, seed=42)` gives
164,139 / 36,434 / 35,222 rows over 154,060 / 33,013 / 33,013 domains with
**zero shared domains in all three pairs** (and zero shared URL strings).
We split by domain, not by URL, because many URLs of one domain share a
template, certificate style and path structure: a random URL split would let the
model memorise domain fingerprints and would measure "seen-domain" performance,
while in production every new phishing domain is unseen.

**Baseline.** Character TF-IDF (n-grams 3–5, 150k features) fitted on train
only + logistic regression with `class_weight="balanced"`. Validation PR-AUC:
C = 0.1 → 0.99831, **C = 1 → 0.99851**, C = 10 → 0.99846; C = 1 chosen.
**Format check:** after canonicalising every URL (lower-case, strip scheme,
leading `www.`, trailing `/`) and retraining once, validation PR-AUC falls to
**0.95293 (−0.0456)** — a sizeable part of the baseline's score was the
formatting difference itself, not URL content.

**CNN.** Character vocabulary from train only (73 chars; 0 = pad, 1 = unknown),
maximum length L = 71 (95th percentile of train lengths). Architecture:
`Embedding(V, 32) → Conv1d(32→128, k=5) → ReLU → global max pool → Dropout(0.3)
→ Linear(128→1)` — **23,073 trainable parameters**. Training: BCE with
`pos_weight = 1.3517`, Adam 1e-3, batch 256, early stopping on validation
PR-AUC (patience 2): best epoch 3, stopped at epoch 5, validation PR-AUC
**0.99911** (Fig. A.2). A width-5 kernel reads 5-character windows — the n-grams
a human sees (`https`, `login`, `.com`, `//ww`) — and global max pooling turns
the variable-length convolution map into "did this motif appear anywhere, and how
strongly", which is length-invariant and position-robust.

**Test (used once).** Thresholds chosen on validation (max F1): CNN 0.0779,
baseline 0.2219.

| Model | PR-AUC | F1 | Precision | Recall | FPR |
|---|---|---|---|---|---|
| TF-IDF + LogReg | 0.998925 | 0.995982 | 0.998791 | 0.993188 | 0.000889 |
| **CharCNN** | **0.999278** | **0.997793** | **0.999330** | **0.996260** | **0.000494** |

CNN confusion matrix: TN 20,238 / FP 10 / FN 56 / TP 14,918 (14,974 phishing,
42.51%). **Is the CNN worth it?** Yes, but marginally: it wins every metric —
44% fewer false alarms than the baseline — with 23k parameters and no vectoriser
to fit, yet the gain is small because PhiUSIIL is nearly separable from surface
features (Task 1's two-flag rule already gets 98.9%). The CNN's real value is
architectural (own learned features, no fixed n-gram vocabulary); its real
weakness is probed next.

## 4. Red team (Task 3)

We wrote `redteam_urls.csv` **before** scoring: 5 evasions (phishing intent,
made-up domains) and 5 false alarms (ordinary legitimate URLs), covering eight
techniques (formatting shortcut, brand-in-subdomain, look-alike Cyrillic
characters, long path, IP host, port, opaque token, non-ASCII IDN). Scored at
the validation threshold (Fig. A.3): **0/5 evasions fooled, 5/5 false alarms
triggered.**

* *Why evasions failed:* all five scored 0.993–1.000. They copied the Task-1
  formatting shortcut (`https://`, `www.`, clean hosts) but kept unmistakable
  phishing vocabulary (`signin`, `verify`, `billing`, `login.php`); the lexical
  n-grams dominate the formatting shortcut in this data. Honest limitation: we
  never tried an evasion that also drops phishing words.
* *Why false alarms fired:* all five scored ≈1.00 despite clean formatting.
  They deviate from the training template `https://www.tld/path` — an IP host,
  `http` with a port, a 600-char token, IDN characters, a deep hyphenated path.
  The model learned **structural oddity ⇒ phishing**, not maliciousness.
* *Weakness and fix:* the detector is a surface-pattern matcher in both
  directions; a real attacker controls every feature these URLs exploited and
  can mimic the clean template while avoiding phishing words. Fix: canonicalise
  URLs before scoring, add these five legitimate URLs as hard negatives, combine
  with host-level signals the attacker cannot rewrite (domain age, certificate,
  reputation), and recalibrate the threshold per channel — 0.078 was tuned for a
  43% phishing base rate, far more aggressive than a real mail gateway's.

## 5. Log detection: split, count baseline, LSTM, order test, examples (Task 4)

**Data.** `Event_traces.csv` joined with `anomaly_label.csv` on BlockId gives
575,061 blocks, 16,838 anomalous (2.928%). A stratified sample of 150,000
blocks (seed 42) keeps 4,392 anomalies (2.928%). Sequence lengths: median 19,
95th percentile 28, maximum 298 (anomalies are longer: p95 37 vs 28 for normal);
29 distinct event IDs. L = 28.

**Split and duplicates.** 70/15/15 stratified by block: 105,000 / 22,500 /
22,500 (3,074 / 659 / 659 anomalies). Of the 22,500 test blocks, **21,663
(96.3%) repeat a sequence that occurs in train (seen); 837 (3.7%) are unseen**.
Unlike Assignment 1, we keep repeated sequences: a repeated trace is a
*different block* running the same standard cycle, and repetition of the normal
write–verify–delete pattern is what healthy HDFS operation looks like — deleting
it would destroy the phenomenon. Because a train-repeated sequence in test is
trivially easy, the unseen subset is reported separately: it is the honest
estimate for genuinely new behaviour.

**Count baseline.** Per-block event-count vector (28-event vocabulary from
train only) + balanced logistic regression; threshold on validation (0.2823).

**LSTM.** Event IDs mapped from train (0 = pad, 1 = unknown), embedding size 30.
`Embedding(E, 16) → LSTM(16→64, 1 layer) → pack_padded_sequence → last hidden
state → Linear(64→1)` — **21,537 parameters**. Training as Task 2
(`pos_weight = 33.1574`, Adam 1e-3, batch 256): 10 epochs, best epoch 8,
validation PR-AUC **0.98445** (Fig. A.4); threshold 0.7976.

**Test (used once).**

| Model | Test subset | PR-AUC | F1 | Precision | Recall | FPR |
|---|---|---|---|---|---|---|
| Count + LogReg | all blocks | 0.954431 | 0.979104 | 0.963289 | 0.995448 | 0.001145 |
| Count + LogReg | unseen only | 0.907776 | 0.941520 | 0.904494 | 0.981707 | 0.025260 |
| **LogLSTM** | all blocks | **0.987034** | **0.980901** | 0.987692 | 0.974203 | **0.000366** |
| **LogLSTM** | unseen only | **0.957523** | 0.940810 | 0.961783 | 0.920732 | **0.008915** |

The LSTM beats counts everywhere and its FPR is 3–7× lower; on unseen sequences
both models degrade, but the LSTM keeps a 0.05 PR-AUC margin and a 3× lower FPR.

**Order test.** Shuffling the events *inside* every test sequence (counts
identical) collapses PR-AUC from **0.98703 to 0.03686 (−96.3%)** and F1 from
0.9809 to 0.0677 at the fixed threshold (Fig. A.5). The LSTM therefore uses the
order heavily: the lifecycle `allocateBlock → receive → serve → delete` is the
signal, and a count vector cannot see it — which is exactly why it beats the
count baseline.

**Three sequences** (printed with template text in notebook 04; full
run-length listings in Appendix A.4):

* *Detected, `blk_9072125597345387464` (score 1.000):* contains **E25**
  ("ask to replicate"), **E18** ("Starting thread to transfer block") and
  **E16** ("Transmitted block") — present in ≤0.3% of normal blocks but ~21% of
  anomalies — plus three `addStoredBlock` updates for the same block:
  replication churn during the write instead of one clean cycle.
* *Detected, `blk_5121481853214106697` (score 1.000):* after `allocateBlock`
  the block is *re-received* (second E5), then E25/E18 transfer markers and two
  `addStoredBlock` events — again the anomaly-typical replicate/transfer pattern.
* *Missed, `blk_8924424955007514979` (score 0.0332):* the block has length 29,
  so with L = 28 its **last event is truncated — and it is E20** ("Unexpected
  error trying to delete block, BlockInfo not found in volumeMap"), the most
  anomaly-specific event in the dataset (30.4% of anomaly blocks vs 0.04% of
  normal). Inside the window everything (serve cycles with E4, the E23/E21
  closing pattern) also occurs in normal traces, so the LSTM scores it normal.
  Two lessons: p95 truncation can cut exactly the event that carries the
  signal, and serve-time exceptions are not anomaly-specific.

Of 659 test anomalies the LSTM detects 642 (17 missed) at the validation
threshold.

## 6. Forecast, case files and CISO brief (Task 5)

`predict.py` reads a CSV with `url` (CNN) or `events` (LogLSTM) column, loads
the saved checkpoint plus its validation threshold, and writes `score` (0–1) and
`alert` (0/1). It was run on `redteam_urls.csv` (10/10 alerts — consistent with
the red team) and on 20 random test blocks (1 alert: `E22 E5 E5 E7`, and E7
"writeBlock received exception" occurs in 19.6% of anomalies and 0% of normal
blocks).

**Forecast** (derived only from test results; `artifacts/forecast.json`):

| New inputs | Expected PR-AUC | Why | Alerts / 10,000 (of which false) |
|---|---|---|---|
| URLs from unseen domains | **0.9993** | the test split is domain-disjoint, i.e. it already measures unseen domains | **4,238** (≈3) at the 42.5% test base rate; ≈5 false alarms at a realistic 5% rate |
| New log blocks (unseen sequences) | **0.9575** | test unseen-sequence subset (0.9870 over all test blocks) | **356** (≈87) at the 2.93% anomaly rate |

Justification: FPR and recall on domain/sequence-unseen test data directly
project to new inputs of the same kind; real traffic is expected to be at or
slightly below these numbers (see the question below), so these are used as
planning values.

**CISO brief (131 words).** *We recommend deploying both detectors: the
character-level CNN inside the mail gateway (score before delivery) and the
LogLSTM as a nightly batch job over HDFS block traces. On the held-out,
domain-disjoint test split the CNN reaches a PR-AUC of 0.999 and raises about
4238 alerts per 10,000 URLs at the 43% phishing base rate of our test data, of
which roughly 3 are false alarms. The LogLSTM reaches 0.958 PR-AUC on
never-seen sequences and about 356 alerts per 10,000 blocks. The red team shows
the CNN is a surface-pattern matcher: 5/5 unusual but legitimate URLs were
flagged, while all 5/5 evasions were still caught — they failed only because
they kept phishing words. Next step: canonicalise URLs before scoring, add those
legitimate hard negatives to training, and re-run the red-team list.*

**Why could performance be worse on real new traffic than on the test split,
even with a correct split?** The test split samples the same collection
campaign: same time window, labelling rules and attacker population, whereas
production drifts — new phishing kits change URL formatting, new Hadoop jobs
emit new event patterns. Crucially, attackers adapt *to the detector*: Task 3
showed the CNN reads features the attacker controls for free, so deployment
shifts the input distribution against us. Finally, PR-AUC depends on the base
rate, and real phishing/anomaly rates differ from the balanced research samples.

## 7. Discussion, limitations and conclusion

The URL task is essentially saturated by both models because PhiUSIIL itself is
nearly separable by surface formatting (a two-flag rule: 98.9%); the honest
signal is therefore not the 0.999 PR-AUC but the red-team behaviour — the CNN
fires on structural oddity (5/5 false alarms on unusual legitimate URLs) and on
phishing vocabulary (all evasions caught only because they kept phishy words).
The log task is more informative: the LSTM clearly beats event counts,
especially FPR (3–7×), and the order test proves it uses sequence order rather
than acting as a smoothed counter. Limitations: one seed (as instructed), no
temporal split (both datasets arrive without timestamps suitable for it), p95
truncation cost one anomaly whose signal sat at position 29, 96.3% of test
sequences are seen so the unseen subset (837 blocks) is small, and thresholds
are tuned to the research base rates. Conclusion: deploy both detectors with
their validation thresholds, canonicalise URLs and add hard negatives first,
and re-run the red-team list after every retrain.

## 8. References

1. Prasad, A. & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website)* [Dataset].
   UCI Machine Learning Repository. https://doi.org/10.1016/j.cose.2023.103545
2. Prasad, A. & Chandra, S. (2024). PhiUSIIL: A diverse security profile
   empowered phishing URL detection framework based on similarity index and
   incremental learning. *Computers & Security*, 141.
3. Zhu, J., He, S., He, P., Lyu, J. (2023). Loghub: A Large Collection of
   System Log Datasets for AI-driven Log Analytics. *arXiv:2008.06448*.
4. Xu, W., Huang, L., Fox, A., Patterson, D., Jordan, M. I. (2009). Detecting
   Large-Scale System Problems by Mining Console Logs. *SOSP '09*.
5. Du, M., Li, F., Zheng, G., Srikumar, V. (2017). DeepLog: Anomaly Detection
   and Prediction from Logs. *DSN '17*.

---

# Appendix A — Screenshots (code cell, output, figure per task)

## A.1 Task 1 — class comparison, zero-overlap check, baseline and format check

<img src="figures/task1_class_comparison.png" style="width:95%"/>

*Figure A.1 — URL length histograms and class-conditional `https://`/`www.`
shares (notebook `01_urls_baseline`, Step 2 cell).*

```
rows: 235,795
class balance: legitimate (0) = 134,850 (57.19%), phishing (1) = 100,945 (42.81%)
unique domains: 220,086
                     n   mean_len  median_len  share_https  share_www
legitimate (0)  134850  27.228610        27.0     1.000000   1.000000
phishing (1)    100945  46.238774        34.0     0.487354   0.414543

rule 'predict phishing when the URL lacks https:// or www.': accuracy = 0.9894

rows:   train 164,139 (69.6%) | val 36,434 (15.5%) | test 35,222 (14.9%)
domains: train 154,060 | val 33,013 | test 33,013
shared domains train <-> val: 0
shared domains train <-> test: 0
shared domains val <-> test: 0
shared URL strings train <-> test: 0
=> the three splits share 0 domains.

C =  0.1: validation PR-AUC = 0.99831
C =  1.0: validation PR-AUC = 0.99851
C = 10.0: validation PR-AUC = 0.99846
chosen C = 1.0 (validation PR-AUC 0.99851)

baseline (raw URLs)   validation PR-AUC = 0.99851
format check (normalised) validation PR-AUC = 0.95293
change = -0.04559
```

## A.2 Task 2 — model class, parameter count, training loop, curves, test table

```
CharCNN(
  (embedding): Embedding(73, 32, padding_idx=0)
  (conv): Conv1d(32, 128, kernel_size=(5,), stride=(1,))
  (dropout): Dropout(p=0.3, inplace=False)
  (fc): Linear(in_features=128, out_features=1, bias=True)
)
trainable parameters: 23,073
pos_weight = 1.3517
epoch 1: train loss 0.0549 | val PR-AUC 0.99907
epoch 2: train loss 0.0173 | val PR-AUC 0.99910
epoch 3: train loss 0.0157 | val PR-AUC 0.99911
epoch 4: train loss 0.0149 | val PR-AUC 0.99908
epoch 5: train loss 0.0141 | val PR-AUC 0.99910
early stopping at epoch 5 (best epoch 3)
best validation PR-AUC = 0.99911 (epoch 3)

validation thresholds: CNN = 0.0779, TF-IDF = 0.2219

=== test split (used once) ===
                    prauc        f1  precision    recall       fpr  threshold
TF-IDF + LogReg  0.998925  0.995982   0.998791  0.993188  0.000889   0.221898
CharCNN          0.999278  0.997793   0.999330  0.996260  0.000494   0.077869
confusion matrix:
 [[20238    10]
 [   56 14918]]
```

<img src="figures/task2_learning_curves.png" style="width:70%"/>
<img src="figures/task2_confusion_matrix.png" style="width:45%"/>

*Figure A.2 — learning curves and test confusion matrix (notebook `02_char_cnn`).*

## A.3 Task 3 — red-team scored table

```
url                                                             intent      technique                                  score   alert fooled   result
https://www.account-secure-center.com/user/signin?ref=mail      phishing    shortcut: https + www formatting           0.9988  1      False   evasion failed
https://www.paypal.login-secure-update.com/signin               phishing    brand name in a subdomain                  0.9976  1      False   evasion failed
https://www.pаypal-billing.com/confirm                          phishing    look-alike characters (Cyrillic 'а')      0.9961  1      False   evasion failed
https://www.docs-library.example/guides/2026/01/account-...     phishing    long path mimicking documentation         1.0000  1      False   evasion failed
https://www.google.com.account-verify.net/login.php             phishing    brand in subdomain + shortcut             0.9937  1      False   evasion failed
https://10.0.0.15/monitoring/grafana/d/abc123/system-metrics    legit       IP-address host of an internal tool       1.0000  1      True    FALSE ALARM triggered
https://www.example.org/auth/callback?code=a1b2c3d4e5f6&...     legit       long opaque token in the query string     0.9986  1      True    FALSE ALARM triggered
https://www.münchen.example/straße/wohnungen/mieten             legit       non-ASCII (IDN / umlaut) characters       0.9983  1      True    FALSE ALARM triggered
http://localhost:8080/actuator/health                           legit       http scheme with a port                   1.0000  1      True    FALSE ALARM triggered
https://docs.example.org/api/v2/reference/configuration/...     legit       long hyphenated documentation path        1.0000  1      True    FALSE ALARM triggered

evasions fooled: 0/5 | false alarms triggered: 5/5
```

<img src="figures/task3_redteam_scores.png" style="width:90%"/>

*Figure A.3 — red-team scores vs the validation threshold (notebook `03_redteam`).*

## A.4 Task 4 — statistics, seen/unseen counts, model, curves, test table, order test, sequences

```
joined blocks: 575,061 | anomalies: 16,838 (2.928%)
stratified sample: 150,000 blocks | anomalies 4,392 (2.928%), normal 145,608
sequence length: median 19, 95th percentile 28, max 298
distinct event IDs: 29 (E1 ... E29)
rows:   train 105,000 | val 22,500 | test 22,500
test blocks whose exact sequence also occurs in train (seen):   21,663 (96.3%)
test blocks with a sequence not in train (unseen):              837 (3.7%)

LogLSTM(
  (embedding): Embedding(30, 16, padding_idx=0)
  (lstm): LSTM(16, 64, batch_first=True)
  (fc): Linear(in_features=64, out_features=1, bias=True)
)
trainable parameters: 21,537
pos_weight = 33.1574
... epoch 8: train loss 0.0574 | val PR-AUC 0.98445   (best; stopped at epoch 10)
validation thresholds: LogLSTM = 0.7976, Count baseline = 0.2823

=== test split (used once) ===
                                    prauc        f1  precision    recall       fpr
Count + LogReg  all test blocks   0.954431  0.979104   0.963289  0.995448  0.001145
                unseen sequences  0.907776  0.941520   0.904494  0.981707  0.025260
LogLSTM         all test blocks   0.987034  0.980901   0.987692  0.974203  0.000366
                unseen sequences  0.957523  0.940810   0.961783  0.920732  0.008915

PR-AUC with original order : 0.98703
PR-AUC with shuffled order : 0.03686
change: -0.95017 (-96.27%)
F1 at the fixed threshold: 0.9809 -> 0.0677

test anomalies: 659 | detected: 642 | missed: 17
```

```
--- DETECTED anomaly | blk_9072125597345387464 | score=1.0000 | length=28
    E5   x3  [*]Receiving block[*]src:[*]dest:[*]
   E22       [*]BLOCK* NameSystem[*]allocateBlock:[*]
   E25       [*]BLOCK* ask[*]to replicate[*]to[*]        <- anomaly-only (~21% vs 0.3%)
    E11/E9   ... PacketResponder terminating / Received block cycles ...
   E26   x3  [*]addStoredBlock: blockMap updated:[*]
   E18       [*]Starting thread to transfer block[*]to[*] <- anomaly-only
    E16      [*]:Transmitted block[*]to[*]               <- anomaly-only

--- MISSED anomaly | blk_8924424955007514979 | score=0.0332 | length=29
   E22, E5 x3, E26 x3, (E11 E9) x3, E3/E4 serve cycles, E23 x3, E21 x3, E20
   ... last event E20 ("Unexpected error trying to delete block ...") is cut
       off by L = 28 truncation — it is the most anomaly-specific event
       (30.4% of anomaly blocks vs 0.04% of normal).
```

<img src="figures/task4_learning_curves.png" style="width:70%"/>
<img src="figures/task4_order_test.png" style="width:55%"/>

*Figure A.4 — LSTM learning curves and the order test (notebook `04_hdfs_rnn`).*

## A.5 Task 5 — predict.py running on both files, first rows of each output

```
$ python predict.py redteam_urls.csv outputs/predicted_redteam.csv
model: url (CharCNN) | threshold (validation, max F1): 0.0779
rows: 10 | alerts: 10 (100.0%)

$ python predict.py inputs/handover_test20.csv outputs/predicted_test20.csv
model: events (LogLSTM) | threshold (validation, max F1): 0.7976
rows: 20 | alerts: 1 (5.0%)

                 BlockId                                   score  alert
blk_-4171792163841096560                                0.000242      0
blk_2992543418547802056                                0.999759      1   <- E22 E5 E5 E7 (E7: writeBlock received exception)
blk_-8447133454743784781                               0.000711      0
...
alerts among 20 test blocks: 1

=== forecast: NEW URLs from unseen domains === expected PR-AUC: 0.9993 | alerts per 10,000: 4238 (~3 false)
=== forecast: NEW log blocks (unseen sequences) === expected PR-AUC: 0.9575 | alerts per 10,000: 356 (~87 false)
[word count: 131 (target 100-150)]
```

---

# Appendix B — Contributions and AI disclosure

**Team:** CS2404 — Zhaxylykov Mukhamed (single-member team).

**Contributions.** All parts were performed by the single team member:
Task 1 (data loading, class comparison, domain split, TF-IDF baseline, format
check), Task 2 (character CNN, training loop, thresholding, test evaluation),
Task 3 (hand-written red-team list and its analysis), Task 4 (HDFS sampling,
split, count baseline, LSTM, order test, sequence analysis) and Task 5
(`predict.py`, handover runs, forecast, CISO brief), plus this report.

**Commit hashes** (repository created for this submission):

* code, notebooks, models, red-team list, baselines —
  `8047918d37250b1563cfb531a567d514f4270223`
* report source (`report.md`, `report.css`) —
  `b02af39ff92bddda769ce173deffe448487597df`

**AI disclosure (Appendix B).** Generative AI was used for this assignment: all
code, notebook text and this report were drafted with the assistance of an
LLM-based coding agent (OpenCode), which also executed and debugged the
experiments; the results tables contain only measured values from the runs
performed in this repository. The team member reviewed every line and is
prepared to explain and modify any part of it at the defence, as required. No
URL from the dataset or the red-team list was opened, visited or resolved, and
no domain was registered.
