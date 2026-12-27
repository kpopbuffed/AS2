# Assignment 2 — Operation Night Shift

Two deep-learning detectors for a SOC: a **character-level CNN** that flags
phishing URLs (PhiUSIIL) and an **LSTM** that flags anomalous HDFS block
sequences (Loghub HDFS_v1), plus TF-IDF / event-count baselines, a red-team
test of the CNN, and a `predict.py` hand-over tool.

Label convention everywhere: **1 = phishing / anomaly, 0 = legitimate /
normal**. All seeds = **42**.

## Where to put the datasets

```
AS2/
├── data/
│   └── PhiUSIIL_Phishing_URL_Dataset.csv   # from UCI ucimlrepo id=967 (54 MB)
├── HDFS_v1/
│   └── preprocessed/                       # from Loghub HDFS_v1.zip
│       ├── Event_traces.csv
│       ├── anomaly_label.csv
│       └── HDFS.log_templates.csv
```

Datasets are **not** part of the submission zip.

## Run order

```bash
pip install -r requirements.txt            # + the torch CPU line above

python tools/build_notebooks.py            # nb_src/*.py -> *.ipynb
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 \
    01_urls_baseline.ipynb 02_char_cnn.ipynb 03_redteam.ipynb \
    04_hdfs_rnn.ipynb 05_handover.ipynb

python predict.py redteam_urls.csv outputs/predicted_redteam.csv
python predict.py inputs/handover_test20.csv outputs/predicted_test20.csv
```

Notebooks must be executed from this directory (they use `Path.cwd()`).

## Run order of the parts

| # | Notebook | What it produces |
|---|----------|------------------|
| 1 | `01_urls_baseline` | domain-disjoint 70/15/15 split, class comparison, TF-IDF baseline (C chosen on val PR-AUC), format check |
| 2 | `02_char_cnn` | `models/cnn.pt` + `models/cnn_meta.json`, learning curves, one test evaluation vs the baseline |
| 3 | `03_redteam` | `outputs/redteam_scored.csv` — hand-written URLs scored at the validation threshold |
| 4 | `04_hdfs_rnn` | `models/rnn.pt` + `models/rnn_meta.json`, `models/count_baseline.joblib`, order test, explained examples |
| 5 | `05_handover` | `predict.py` runs, forecast for new traffic, CISO brief |

Notebook sources live in `nb_src/` (jupytext-style percent format);
`tools/build_notebooks.py` converts them to `.ipynb`.

## Artifacts

* `models/` — CNN and LSTM checkpoints (.pt), both baselines (joblib) and
  their thresholds (inside `*_meta.json`), all chosen on the validation split.
* `artifacts/` — split indices and metric JSONs (audit trail).
* `figures/` — all plots referenced by the report.
* `outputs/` — red-team and hand-over scored CSVs.

## Report

`DLC_A2_CS2404_report.pdf` is built from `report.md`:

```bash
pandoc report.md -o report.html --standalone --css=report.css \
    --metadata title="DLC Assignment 2 - Operation Night Shift"
weasyprint report.html DLC_A2_CS2404_report.pdf
```

## Rules honoured in this repository

* URLs are treated as strings only — nothing is opened, visited, resolved or
  registered; all red-team domains are made up.
* Every setting/threshold/epoch is chosen on validation; each test split is
  used exactly once (notebooks 02 and 04).
* Datasets are not included in the submission zip.
