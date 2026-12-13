"""PyTorch sequence encoders (GRU, LSTM, TCN) with a two-headed output (high-risk logit, regression delta).

Padding is never seen by the encoders:

* GRU / LSTM consume packed sequences, so the state is taken at each event's last valid step.
* The TCN uses causal (left-padded) dilated convolutions on right-padded inputs and reads the output at position
  ``length - 1``, which only depends on steps ``<= length - 1``.

``tests/test_sequence_models.py`` checks both properties by perturbing the padded positions.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class RNNEncoder(nn.Module):
    def __init__(self, n_in: int, hidden: int, layers: int = 1, dropout: float = 0.0, cell: str = "gru"):
        super().__init__()
        if cell not in ("gru", "lstm"):
            raise ValueError(f"unknown cell {cell!r}")
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.cell = cell
        self.rnn = rnn(n_in, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.out_dim = hidden

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)  # h_n is returned in the original batch order
        if self.cell == "lstm":
            h = h[0]
        return h[-1]


class CausalConv1d(nn.Conv1d):
    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int):
        super().__init__(c_in, c_out, kernel_size, dilation=dilation)
        self.left_pad = (kernel_size - 1) * dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, C, T]
        return super().forward(nn.functional.pad(x, (self.left_pad, 0)))


class TemporalBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(c_in, c_out, kernel_size, dilation), nn.ReLU(), nn.Dropout(dropout),
            CausalConv1d(c_out, c_out, kernel_size, dilation), nn.ReLU(), nn.Dropout(dropout))
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.net(x) + self.skip(x))


class TCNEncoder(nn.Module):
    def __init__(self, n_in: int, channels: int = 64, levels: int = 3, kernel_size: int = 3, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(*[TemporalBlock(n_in if i == 0 else channels, channels, kernel_size, 2 ** i, dropout)
                                   for i in range(levels)])
        self.out_dim = channels
        self.receptive_field = 1 + 2 * (kernel_size - 1) * (2 ** levels - 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        y = self.net(x.transpose(1, 2))  # [B, C, T]; output t depends on inputs <= t only
        idx = (lengths - 1).clamp(min=0).view(-1, 1, 1).expand(-1, y.shape[1], 1)
        return y.gather(2, idx).squeeze(2)


class MultiTaskNet(nn.Module):
    """Encoder -> shared representation -> (high-risk logit, regression delta)."""

    def __init__(self, encoder: nn.Module, dropout: float = 0.0):
        super().__init__()
        self.encoder = encoder
        self.drop = nn.Dropout(dropout)
        self.cls = nn.Linear(encoder.out_dim, 1)
        self.reg = nn.Linear(encoder.out_dim, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.drop(self.encoder(x, lengths))
        return self.cls(h).squeeze(1), self.reg(h).squeeze(1)


def build_network(arch: str, n_in: int, params: dict) -> MultiTaskNet:
    dropout = float(params.get("dropout", 0.0))
    if arch in ("gru", "lstm"):
        enc = RNNEncoder(n_in, int(params["hidden"]), int(params.get("layers", 1)), dropout, arch)
    elif arch == "tcn":
        enc = TCNEncoder(n_in, int(params["channels"]), int(params["levels"]), int(params["kernel_size"]), dropout)
    else:
        raise ValueError(f"unknown architecture {arch!r}")
    return MultiTaskNet(enc, dropout)
