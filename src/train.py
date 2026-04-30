from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import Vocab, SmsDataset, load_clean_tsv
from .model import LSTMSpamClassifier
from .utils import set_seed, save_json


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"accuracy": float(acc), "precision": float(prec), "recall": float(rec), "f1": float(f1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sms_spam.tsv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--min-freq", type=int, default=2)
    ap.add_argument("--max-vocab", type=int, default=20000)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=3)
    args = ap.parse_args()

    set_seed(args.seed)
    df = load_clean_tsv(args.data)

    # Split: 80/10/10 stratified
    y = (df["label"] == "spam").astype(int).values
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=args.seed, stratify=y)
    y_temp = (temp_df["label"] == "spam").astype(int).values
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=args.seed, stratify=y_temp)

    # Build vocab on train only (avoid leakage)
    vocab = Vocab.build(train_df["text"].tolist(), min_freq=args.min_freq, max_size=args.max_vocab)

    train_ds = SmsDataset(train_df, vocab, args.max_len)
    val_ds = SmsDataset(val_df, vocab, args.max_len)
    test_ds = SmsDataset(test_df, vocab, args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMSpamClassifier(
        vocab_size=len(vocab.itos),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.BCEWithLogitsLoss()

    best_val_f1 = -1.0
    best_path = Path("artifacts/model.pt")
    best_path.parent.mkdir(exist_ok=True)
    patience_left = args.patience

    history = {"train_loss": [], "val_loss": [], "val_f1": []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for x, lengths, yb in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]"):
            x, lengths, yb = x.to(device), lengths.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(x, lengths)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        y_true, y_prob = [], []
        with torch.no_grad():
            for x, lengths, yb in val_loader:
                x, lengths, yb = x.to(device), lengths.to(device), yb.to(device)
                logits = model(x, lengths)
                loss = criterion(logits, yb)
                val_losses.append(loss.item())
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                y_prob.extend(probs.tolist())
                y_true.extend(yb.detach().cpu().numpy().tolist())

        metrics = compute_metrics(np.array(y_true), np.array(y_prob))
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(metrics["f1"])

        print(f"Epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_metrics={metrics}")

        # Early stopping on val F1
        if metrics["f1"] > best_val_f1 + 1e-6:
            best_val_f1 = metrics["f1"]
            patience_left = args.patience
            torch.save({"model_state": model.state_dict()}, best_path)
            save_json("artifacts/vocab.json", {"itos": vocab.itos})
            save_json("artifacts/config.json", vars(args))
            save_json("artifacts/history.json", history)
            print(f"Saved new best model -> {best_path} (val_f1={best_val_f1:.4f})")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("Early stopping triggered.")
                break

    # Final test evaluation using best model
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    y_true, y_prob = [], []
    with torch.no_grad():
        for x, lengths, yb in test_loader:
            x, lengths, yb = x.to(device), lengths.to(device), yb.to(device)
            logits = model(x, lengths)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            y_prob.extend(probs.tolist())
            y_true.extend(yb.detach().cpu().numpy().tolist())

    test_metrics = compute_metrics(np.array(y_true), np.array(y_prob))
    save_json("artifacts/metrics.json", {"val_best_f1": best_val_f1, "test": test_metrics})
    print(f"Test metrics: {test_metrics}")
    print("Done.")


if __name__ == "__main__":
    main()
