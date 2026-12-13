"""Protocol adapter for the multi-task sequence networks.

:class:`SequenceScore` has the same API as the Phase 3 models (``fit(X, y)``, ``score(X)``, ``predict(X)``), so the
shared protocol (``ml/evaluation/protocol.py``) calibrates and thresholds it exactly like LightGBM. ``X`` is any
DataFrame indexed by ``event_key``: only the index is used, to look up each event's input sequence in a
:class:`~ml.deep_learning.sequences.SequenceStore`.

Leakage: ``fit`` sees the sequences, labels and regression targets of the events in ``X`` only. Standardisation
statistics are computed from the valid steps of those training events.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from ml.deep_learning.networks import build_network
from ml.deep_learning.sequences import SequenceStore


class SequenceScore:
    def __init__(self, store: SequenceStore, y_reg: pd.Series, arch: str, arch_params: dict, train_cfg: dict,
                 seed: int):
        self.store, self.y_reg, self.arch, self.arch_params = store, y_reg, arch, arch_params
        self.cfg, self.seed = train_cfg, seed
        self.net = None

    # ------------------------------------------------------------------ preprocessing (fitted on training steps)
    @staticmethod
    def _valid(lengths: np.ndarray, T: int) -> np.ndarray:
        return np.arange(T)[None, :] < lengths[:, None]

    def _fit_scaler(self, x: np.ndarray, lengths: np.ndarray) -> None:
        steps = x[self._valid(lengths, x.shape[1])]  # [n_valid_steps, F]
        with np.errstate(all="ignore"):
            center = np.nanmean(steps, axis=0)
            scale = np.nanstd(steps, axis=0)
        self.center_ = np.where(np.isfinite(center), center, 0.0).astype(np.float32)
        self.scale_ = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0).astype(np.float32)

    def _transform(self, x: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        clip = float(self.cfg.get("input_clip", 8.0))
        z = np.clip((x - self.center_) / self.scale_, -clip, clip)
        z = np.nan_to_num(z, nan=0.0)  # missing -> training-fold mean
        z[~self._valid(lengths, x.shape[1])] = 0.0
        return z.astype(np.float32)

    # ------------------------------------------------------------------ protocol API
    def fit(self, X: pd.DataFrame, y) -> "SequenceScore":
        keys = X.index
        x, lengths, latest = self.store.take(keys)
        y = np.asarray(y, dtype=np.float32)
        y_reg = self.y_reg.reindex(keys).to_numpy(float)
        if np.isnan(y_reg).any():
            raise ValueError("regression targets missing for some training events")
        clip = float(self.cfg["regression_clip"])
        delta = (np.maximum(y_reg, clip) - np.maximum(latest, clip)).astype(np.float32)

        self._fit_scaler(x, lengths)
        xs = torch.from_numpy(self._transform(x, lengths))
        lt = torch.from_numpy(lengths)
        yt, dt = torch.from_numpy(y), torch.from_numpy(delta)

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = build_network(self.arch, xs.shape[2], self.arch_params)
        opt = torch.optim.AdamW(self.net.parameters(), lr=float(self.cfg["learning_rate"]),
                                weight_decay=float(self.cfg["weight_decay"]))
        pos = max(float(y.sum()), 1.0)
        pos_weight = min((len(y) - pos) / pos, float(self.cfg["pos_weight_cap"]))
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32))
        huber = nn.HuberLoss(delta=float(self.cfg["huber_delta"]))
        w_reg, bs = float(self.cfg["regression_weight"]), int(self.cfg["batch_size"])

        self.history_ = []
        for _ in range(int(self.cfg["epochs"])):
            self.net.train()
            perm = rng.permutation(len(y))
            total = 0.0
            for b in range(0, len(perm), bs):
                idx = torch.from_numpy(perm[b:b + bs])
                logit, dhat = self.net(xs[idx], lt[idx])
                loss = bce(logit, yt[idx]) + w_reg * huber(dhat, dt[idx])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), float(self.cfg["grad_clip_norm"]))
                opt.step()
                total += loss.detach().item() * len(idx)
            self.history_.append(total / len(perm))
        self.net.eval()
        return self

    def _forward(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.net is None:
            raise RuntimeError("model is not fitted")
        x, lengths, latest = self.store.take(X.index)
        xs, lt = torch.from_numpy(self._transform(x, lengths)), torch.from_numpy(lengths)
        logits, deltas = [], []
        with torch.no_grad():
            for b in range(0, len(lt), 2048):
                lo, dh = self.net(xs[b:b + 2048], lt[b:b + 2048])
                logits.append(lo.numpy())
                deltas.append(dh.numpy())
        return np.concatenate(logits).astype(float), np.concatenate(deltas).astype(float), latest

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Raw high-risk logit (higher = riskier); calibrated by the protocol."""
        return self._forward(X)[0]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predicted final log10 Pc on the clipped scale: max(latest, clip) + predicted delta."""
        _, delta, latest = self._forward(X)
        clip = float(self.cfg["regression_clip"])
        return np.maximum(latest, clip) + delta
