"""PyTorch dilated causal TCN with a guaranteed non-crossing multi-quantile head.

* Causality: every convolution left-pads by ``(kernel-1)*dilation`` and never sees the right
  side, so the representation at position ``t`` depends on inputs ``<= t`` only.
* Non-crossing: the head emits the median plus raw increments; outer quantiles are built from
  cumulative ``softplus`` increments, so ``q_{k1} <= q_{k2}`` holds algebraically.
* No look-ahead in scaling: feature mean/std are estimated on rows dated ``<=`` the last
  training date only.
"""

from __future__ import annotations

import copy
import logging
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from agri_hedge.config import COMMODITIES, QUANTILES, get_settings

logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 -- seeds any legacy global-RNG consumers
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def monotone_quantiles(raw: torch.Tensor, median_idx: int) -> torch.Tensor:
    """Map raw head outputs (..., K) to non-decreasing quantiles.

    raw[..., median_idx] is the median; every other entry is an unconstrained increment.
    """
    k = raw.shape[-1]
    med = raw[..., median_idx : median_idx + 1]
    inc = F.softplus(raw)
    upper = med + torch.cumsum(inc[..., median_idx + 1 :], dim=-1)
    lower_inc = torch.flip(inc[..., :median_idx], dims=[-1])  # nearest-to-median first
    lower = torch.flip(med - torch.cumsum(lower_inc, dim=-1), dims=[-1])
    out = torch.cat([lower, med, upper], dim=-1)
    assert out.shape[-1] == k
    return out


def pinball_loss(pred: torch.Tensor, y: torch.Tensor, quantiles: torch.Tensor) -> torch.Tensor:
    """Mean over samples and quantiles of max(q*e, (q-1)*e), e = y - q_hat."""
    err = y.unsqueeze(-1) - pred
    return torch.maximum(quantiles * err, (quantiles - 1.0) * err).mean()


class CausalConv1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, T)
        return self.conv(F.pad(x, (self.pad, 0)))


class TemporalBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = CausalConv1d(c_in, c_out, kernel, dilation)
        self.conv2 = CausalConv1d(c_out, c_out, kernel, dilation)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.conv1(x)))
        h = self.drop(F.gelu(self.conv2(h)))
        return F.gelu(h + self.res(x))


class TCNQuantileNet(nn.Module):
    def __init__(self, n_features: int, n_quantiles: int, median_idx: int, channels: int = 32,
                 kernel: int = 3, dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
                 dropout: float = 0.1):
        super().__init__()
        blocks = []
        c_in = n_features
        for d in dilations:
            blocks.append(TemporalBlock(c_in, channels, kernel, d, dropout))
            c_in = channels
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Linear(channels, n_quantiles)
        self.median_idx = median_idx
        self.receptive_field = 1 + 2 * (kernel - 1) * sum(dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, F)
        h = self.tcn(x.transpose(1, 2))  # (B, C, T)
        return monotone_quantiles(self.head(h[:, :, -1]), self.median_idx)


@dataclass
class _Scaler:
    mean: np.ndarray
    std: np.ndarray


class TCNQuantileModel:
    """Pooled (all commodities) sequence model over a trailing ``window`` of daily features."""

    def __init__(self, quantiles: tuple[float, ...] = QUANTILES, window: int | None = None,
                 channels: int | None = None, epochs: int | None = None,
                 patience: int | None = None, lr: float = 2e-3, batch_size: int = 256,
                 val_frac: float = 0.15, purge: int = 14, seed: int | None = None,
                 commodities: tuple[str, ...] = COMMODITIES, device: str | None = None):
        s = get_settings()
        self.quantiles = tuple(quantiles)
        self.median_idx = self.quantiles.index(0.5)
        self.window = window or s.tcn_window
        self.channels = channels or s.tcn_channels
        self.epochs = epochs or s.tcn_epochs
        self.patience = patience or s.tcn_patience
        self.lr, self.batch_size, self.val_frac, self.purge = lr, batch_size, val_frac, purge
        self.seed = s.seed if seed is None else seed
        self.commodities = tuple(commodities)
        self.device = torch.device(device) if device else get_device()
        self.net: TCNQuantileNet | None = None
        self.scaler: _Scaler | None = None
        self.y_scale = 1.0
        self.feature_names: list[str] = []
        self.history: list[dict] = []

    # ---------------------------------------------------------------- data plumbing
    def _arrays(self, panel: pd.DataFrame, only: set[str] | None = None
                ) -> dict[str, tuple[pd.DatetimeIndex, np.ndarray]]:
        assert self.scaler is not None
        out = {}
        for code, c in enumerate(self.commodities):
            if only is not None and c not in only:
                continue
            sub = panel.xs(c, level="commodity")[self.feature_names]
            x = (sub.to_numpy("float64") - self.scaler.mean) / self.scaler.std
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            onehot = np.zeros((len(x), len(self.commodities)))
            onehot[:, code] = 1.0
            out[c] = (sub.index, np.concatenate([x, onehot], axis=1).astype("float32"))
        return out

    def _windows(self, panel: pd.DataFrame, keys: pd.MultiIndex) -> np.ndarray:
        arrays = self._arrays(panel, only=set(keys.get_level_values("commodity")))
        w = self.window
        out = np.zeros((len(keys), w, next(iter(arrays.values()))[1].shape[1]), dtype="float32")
        for c, (dates, x) in arrays.items():
            sel = np.flatnonzero(keys.get_level_values("commodity") == c)
            if not len(sel):
                continue
            pos = dates.get_indexer(keys.get_level_values("date")[sel])
            if (pos < 0).any():
                raise KeyError("requested keys missing from feature panel")
            padded = np.concatenate([np.zeros((w - 1, x.shape[1]), dtype="float32"), x])
            idx = pos[:, None] + np.arange(w)[None, :]  # rows pos-w+1 .. pos (in padded coords)
            out[sel] = padded[idx]
        return out

    # ---------------------------------------------------------------- fit / predict
    def fit(self, panel: pd.DataFrame, y: pd.Series, feature_names: list[str]) -> TCNQuantileModel:
        """panel: (date, commodity) features; y: labels indexed by training keys."""
        set_seed(self.seed)
        y = y.dropna()
        self.feature_names = list(feature_names)
        fit_end = y.index.get_level_values("date").max()
        hist = panel.loc[panel.index.get_level_values("date") <= fit_end, self.feature_names]
        vals = hist.to_numpy("float64")
        mean = np.nanmean(vals, axis=0)
        std = np.nanstd(vals, axis=0)
        self.scaler = _Scaler(np.nan_to_num(mean), np.where(np.nan_to_num(std) > 1e-8, std, 1.0))
        self.y_scale = float(np.std(y.to_numpy())) or 1.0

        dates = y.index.get_level_values("date")
        uniq = np.sort(dates.unique())
        split = uniq[int(len(uniq) * (1 - self.val_frac))]
        tr_mask = dates < (split - np.timedelta64(self.purge, "D"))
        va_mask = dates >= split
        X = torch.from_numpy(self._windows(panel, y.index))
        Y = torch.from_numpy((y.to_numpy() / self.y_scale).astype("float32"))
        Xtr, Ytr, Xva, Yva = X[tr_mask], Y[tr_mask], X[va_mask], Y[va_mask]

        net = TCNQuantileNet(X.shape[-1], len(self.quantiles), self.median_idx, self.channels)
        net.to(self.device)
        qs = torch.tensor(self.quantiles, dtype=torch.float32, device=self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        gen = torch.Generator().manual_seed(self.seed)
        best, best_state, bad = np.inf, copy.deepcopy(net.state_dict()), 0
        self.history = []
        for epoch in range(self.epochs):
            net.train()
            perm = torch.randperm(len(Xtr), generator=gen)
            tr_loss = 0.0
            for i in range(0, len(perm), self.batch_size):
                b = perm[i : i + self.batch_size]
                xb, yb = Xtr[b].to(self.device), Ytr[b].to(self.device)
                loss = pinball_loss(net(xb), yb, qs)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                tr_loss += loss.item() * len(b)
            net.eval()
            with torch.no_grad():
                va_loss = pinball_loss(net(Xva.to(self.device)), Yva.to(self.device), qs).item()
            self.history.append({"epoch": epoch, "train": tr_loss / max(len(Xtr), 1), "val": va_loss})
            if va_loss < best - 1e-5:
                best, best_state, bad = va_loss, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        self.net = net
        logger.info("TCN fit: %d train / %d val samples, best val pinball %.4f after %d epochs",
                    len(Xtr), len(Xva), best, len(self.history))
        return self

    @torch.no_grad()
    def predict(self, panel: pd.DataFrame, keys: pd.MultiIndex) -> np.ndarray:
        assert self.net is not None, "fit() first"
        X = torch.from_numpy(self._windows(panel, keys))
        outs = [self.net(X[i : i + 2048].to(self.device)).cpu().numpy()
                for i in range(0, len(X), 2048)]
        return np.concatenate(outs).astype("float64") * self.y_scale

    # ---------------------------------------------------------------- persistence
    def state(self) -> dict:
        assert self.net is not None
        return {
            "quantiles": self.quantiles, "window": self.window, "channels": self.channels,
            "seed": self.seed, "commodities": self.commodities, "y_scale": self.y_scale,
            "feature_names": self.feature_names, "scaler": (self.scaler.mean, self.scaler.std),
            "n_inputs": self.net.tcn[0].conv1.conv.in_channels,
            "state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()},
        }

    @classmethod
    def from_state(cls, st: dict) -> TCNQuantileModel:
        m = cls(quantiles=st["quantiles"], window=st["window"], channels=st["channels"],
                seed=st["seed"], commodities=st["commodities"], device="cpu")
        m.y_scale, m.feature_names = st["y_scale"], st["feature_names"]
        m.scaler = _Scaler(*st["scaler"])
        m.net = TCNQuantileNet(st["n_inputs"], len(m.quantiles), m.median_idx, m.channels)
        m.net.load_state_dict(st["state_dict"])
        m.net.eval()
        return m
