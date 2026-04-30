"""
Download and prepare the UCI SMS Spam Collection dataset.

Creates:
- data/SMSSpamCollection (raw)
- data/sms_spam.tsv (clean 2-column tsv: label<TAB>text)
"""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import requests
import pandas as pd


UCI_ZIP_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"


def main() -> None:
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    zip_path = data_dir / "smsspamcollection.zip"
    raw_path = data_dir / "SMSSpamCollection"
    out_path = data_dir / "sms_spam.tsv"

    if not raw_path.exists():
        print(f"Downloading dataset from UCI -> {zip_path}")
        r = requests.get(UCI_ZIP_URL, timeout=60)
        r.raise_for_status()
        zip_path.write_bytes(r.content)

        print("Extracting...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)

    # Parse: each line = "label<TAB>message"
    # There are no headers.
    df = pd.read_csv(raw_path, sep="\t", header=None, names=["label", "text"], encoding="utf-8", quoting=3)

    # Basic cleaning
    df["label"] = df["label"].str.strip().str.lower()
    df["text"] = df["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

    # Keep only expected labels
    df = df[df["label"].isin(["ham", "spam"])].reset_index(drop=True)

    df.to_csv(out_path, sep="\t", index=False)
    print(f"Saved cleaned dataset -> {out_path} (rows={len(df)})")


if __name__ == "__main__":
    main()
