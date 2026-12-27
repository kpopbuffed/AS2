#!/usr/bin/env python3
"""Score new inputs with the Assignment 2 detectors.

Usage:
    python predict.py INPUT.csv OUTPUT.csv

INPUT.csv must contain either
    * a `url`    column  -> scored with the character-level CNN (Case 1), or
    * an `events` column -> scored with the LogLSTM (Case 2).
    Event sequences may be written as "E5 E22 E5" or "[E5,E22,E5]".
OUTPUT.csv is the same table with two extra columns:
    score  - model probability in [0, 1]
    alert  - 1 when score >= the validation threshold, else 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
torch.set_num_threads(8)


# --------------------------------------------------------------------------- #
# models (must match notebooks 02 and 04)
# --------------------------------------------------------------------------- #
class CharCNN(nn.Module):
    def __init__(self, vocab_size: int, emb: int = 32, filters: int = 128,
                 kernel: int = 5, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, filters, kernel_size=kernel)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(filters, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv(self.embedding(x).transpose(1, 2)))
        h = h.max(dim=2).values
        return self.fc(self.dropout(h)).squeeze(-1)


class LogLSTM(nn.Module):
    def __init__(self, n_events: int, emb: int = 16, hidden: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(n_events, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lengths = (x != 0).sum(dim=1).clamp(min=1)
        packed = pack_padded_sequence(self.embedding(x), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        return self.fc(h_n[-1]).squeeze(-1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def score_urls(urls: pd.Series, batch: int = 1024) -> tuple[np.ndarray, float]:
    meta = json.loads((MODELS / "cnn_meta.json").read_text())
    model = CharCNN(meta["vocab_size"])
    model.load_state_dict(torch.load(MODELS / "cnn.pt", weights_only=True))
    model.eval()
    vocab, L = meta["vocab"], meta["L"]

    out = np.empty(len(urls), dtype=np.float64)
    for start in range(0, len(urls), batch):
        chunk = urls.iloc[start : start + batch]
        X = np.zeros((len(chunk), L), dtype=np.int64)
        for i, u in enumerate(chunk):
            ids = [vocab.get(c, 1) for c in str(u)[:L]]
            X[i, : len(ids)] = ids
        with torch.no_grad():
            out[start : start + len(chunk)] = _sigmoid(model(torch.from_numpy(X)).numpy())
    return out, meta["threshold"]


def _split_events(raw: str) -> list[str]:
    s = str(raw).strip().strip("[]")
    return [t for t in (s.replace(",", " ").split()) if t]


def score_events(events: pd.Series, batch: int = 1024) -> tuple[np.ndarray, float]:
    meta = json.loads((MODELS / "rnn_meta.json").read_text())
    model = LogLSTM(meta["n_events"])
    model.load_state_dict(torch.load(MODELS / "rnn.pt", weights_only=True))
    model.eval()
    e2idx, L = meta["event2idx"], meta["L"]

    out = np.empty(len(events), dtype=np.float64)
    for start in range(0, len(events), batch):
        chunk = events.iloc[start : start + batch]
        X = np.zeros((len(chunk), L), dtype=np.int64)
        for i, seq in enumerate(chunk):
            ids = [e2idx.get(e, 1) for e in _split_events(seq)[:L]]
            X[i, : len(ids)] = ids
        with torch.no_grad():
            out[start : start + len(chunk)] = _sigmoid(model(torch.from_numpy(X)).numpy())
    return out, meta["threshold"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="CSV with a `url` or `events` column")
    ap.add_argument("output", type=Path, help="CSV to write (input + score + alert)")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    if "url" in df.columns:
        scores, thr = score_urls(df["url"])
        task = "url (CharCNN)"
    elif "events" in df.columns:
        scores, thr = score_events(df["events"])
        task = "events (LogLSTM)"
    else:
        print(f"error: {args.input} must contain a 'url' or 'events' column",
              file=sys.stderr)
        return 2

    df["score"] = np.round(scores, 6)
    df["alert"] = (df["score"] >= thr).astype(int)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    print(f"model: {task} | threshold (validation, max F1): {thr:.4f}")
    print(f"rows: {len(df):,} | alerts: {int(df['alert'].sum()):,} "
          f"({df['alert'].mean():.1%})")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
