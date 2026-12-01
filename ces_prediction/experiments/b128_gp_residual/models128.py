"""B128 GP-anchored residual LSTM: seeded B116 LSTM core, zero-initialized head, causal GP anchor on the output only.

Normalized output = anchor_norm + delta(h_t). The anchor never enters the recurrent input: the GP array exists only on
D1 rows, so its value or presence as an input would leak whether the target row is valid. Importing performs no fit.
"""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'b116_temporal'))
import models116 as B

HEAD = ('readout.3.weight', 'readout.3.bias')


class GPResidualLSTM(B.LSTM):
    def __init__(self, dropout=0.0):
        super().__init__()
        dropout = float(dropout)
        assert 0.0 <= dropout < 1.0
        self.dropout_p = dropout
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.readout[3].weight)
        nn.init.zeros_(self.readout[3].bias)

    def delta(self, x):
        h, _ = self.recurrent(x)
        return self.readout(self.dropout(h)).squeeze(-1)

    def forward(self, x, anchor, lengths=None):
        assert anchor.shape == x.shape[:-1], 'Anchor must match (batch, time)'
        return anchor + self.delta(x)

    def forward_step(self, x, anchor, state=None):
        if x.ndim == 2:
            x = x[:, None, :]
        assert x.shape[1:] == (1, B.WIDTH)
        anchor = anchor.reshape(len(x))
        h, state = self.recurrent(x, state)
        return anchor + self.readout(self.dropout(h[:, 0])).squeeze(-1), state


def make_model(seed, dropout=0.0):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    return GPResidualLSTM(dropout)
