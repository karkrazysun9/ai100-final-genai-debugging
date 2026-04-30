from __future__ import annotations

import torch
import torch.nn as nn


class LSTMSpamClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128, num_layers: int = 1, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, 1)  # bidirectional

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # x: (B, T), lengths: (B,)
        emb = self.embedding(x)  # (B, T, E)

        # Pack for efficiency (optional but good practice)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, (h_n, c_n) = self.lstm(packed)
        # h_n: (num_layers*2, B, H). Use last layer's forward+backward hidden states.
        # last forward = h_n[-2], last backward = h_n[-1]
        h_last = torch.cat([h_n[-2], h_n[-1]], dim=1)  # (B, 2H)
        h_last = self.dropout(h_last)
        logits = self.fc(h_last).squeeze(1)  # (B,)
        return logits
