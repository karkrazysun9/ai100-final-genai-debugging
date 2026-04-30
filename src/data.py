from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset


_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def simple_tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class Vocab:
    stoi: dict
    itos: list
    pad_id: int
    unk_id: int

    @staticmethod
    def build(texts: List[str], min_freq: int = 2, max_size: int = 20000) -> "Vocab":
        from collections import Counter

        counter = Counter()
        for t in texts:
            counter.update(simple_tokenize(t))

        # Reserve 0=PAD, 1=UNK
        itos = ["<PAD>", "<UNK>"]
        for token, freq in counter.most_common():
            if freq < min_freq:
                continue
            if token in itos:
                continue
            itos.append(token)
            if len(itos) >= max_size:
                break

        stoi = {tok: i for i, tok in enumerate(itos)}
        return Vocab(stoi=stoi, itos=itos, pad_id=0, unk_id=1)

    def encode(self, text: str, max_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        toks = simple_tokenize(text)

        # Prevent zero-length sequences (pack_padded_sequence requires lengths > 0)
        if len(toks) == 0:
            ids = [self.unk_id]
        else:
            ids = [self.stoi.get(tok, self.unk_id) for tok in toks]

        ids = ids[:max_len]
        length = len(ids)

        if length < max_len:
            ids = ids + [self.pad_id] * (max_len - length)

        return torch.tensor(ids, dtype=torch.long), torch.tensor(length, dtype=torch.long)


class SmsDataset(Dataset):
    def __init__(self, df: pd.DataFrame, vocab: Vocab, max_len: int):
        self.df = df.reset_index(drop=True)
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        x, length = self.vocab.encode(row["text"], self.max_len)
        y = 1.0 if row["label"] == "spam" else 0.0
        return x, length, torch.tensor(y, dtype=torch.float32)


def load_clean_tsv(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Missing dataset file: {p}. Run: python -m src.download_data"
        )
    df = pd.read_csv(p, sep="\t")
    if set(df.columns) != {"label", "text"}:
        raise ValueError("Expected columns: label, text")
    return df
