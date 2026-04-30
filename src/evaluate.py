from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from .data import Vocab, SmsDataset, load_clean_tsv
from .model import LSTMSpamClassifier
from .utils import load_json


def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"accuracy": float(acc), "precision": float(prec), "recall": float(rec), "f1": float(f1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sms_spam.tsv")
    ap.add_argument("--max-len", type=int, default=None)
    args = ap.parse_args()

    cfg = load_json("artifacts/config.json")
    max_len = args.max_len if args.max_len is not None else int(cfg["max_len"])

    df = load_clean_tsv(args.data)
    y = (df["label"] == "spam").astype(int).values
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=int(cfg["seed"]), stratify=y)
    y_temp = (temp_df["label"] == "spam").astype(int).values
    _, test_df = train_test_split(temp_df, test_size=0.5, random_state=int(cfg["seed"]), stratify=y_temp)

    vocab_json = load_json("artifacts/vocab.json")
    itos = vocab_json["itos"]
    vocab = Vocab(stoi={tok: i for i, tok in enumerate(itos)}, itos=itos, pad_id=0, unk_id=1)

    test_ds = SmsDataset(test_df, vocab, max_len=max_len)
    test_loader = DataLoader(test_ds, batch_size=int(cfg["batch_size"]), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMSpamClassifier(
        vocab_size=len(vocab.itos),
        embed_dim=int(cfg["embed_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        dropout=float(cfg["dropout"]),
    ).to(device)

    ckpt = torch.load("artifacts/model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for x, lengths, yb in test_loader:
            x, lengths = x.to(device), lengths.to(device)
            logits = model(x, lengths)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            y_pred.extend(preds.tolist())
            y_true.extend(yb.numpy().astype(int).tolist())

    metrics = compute_metrics(np.array(y_true), np.array(y_pred))
    cm = confusion_matrix(y_true, y_pred)

    Path("artifacts").mkdir(exist_ok=True)
    pd.DataFrame(cm, index=["true_ham", "true_spam"], columns=["pred_ham", "pred_spam"]).to_csv("artifacts/confusion_matrix.csv")
    print("Test metrics:", metrics)
    print("Confusion matrix saved -> artifacts/confusion_matrix.csv")


if __name__ == "__main__":
    main()
