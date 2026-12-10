"""Forecasting dataset on the 4 km daily cube.

Task: from the last LOOKBACK days of soil moisture, predict the field
1, 3 and 7 days ahead. All models predict the change from the issue-day
state, scaled per horizon; persistence is therefore the zero prediction.

Leakage controls
  * temporal split on target dates (train <= Aug 31, val Sep to Oct, test Nov to Dec)
  * every statistic used for normalisation or as a static feature is fitted
    on the training months only
  * 20 percent of 256 km blocks are held out entirely ("unseen"); a 52 km
    buffer around them is excluded from training and from evaluation
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from . import config as C

STATIC_NAMES = ["clim_mean", "clim_std", "clim_wilt_freq", "ar1_phi", "y_coord", "x_coord"]


def _ffill_time(a):
    out = a.copy()
    for t in range(1, out.shape[0]):
        m = np.isnan(out[t])
        if m.any():
            out[t][m] = out[t - 1][m]
    return out


def _day_index(days, T):
    """int n -> first n days; boolean mask -> those days."""
    if isinstance(days, (int, np.integer)):
        return np.arange(int(days))
    return np.nonzero(np.asarray(days, bool))[0][:T] if len(days) else np.arange(0)


def fit_ar1(ssm, days, chunk=64):
    """Per-cell mean and lag-1 autocorrelation of anomalies over the given days
    (first n days, or a boolean day mask). Only consecutive selected days form pairs."""
    T, H, W = ssm.shape
    idx = _day_index(days, T)
    consec = np.diff(idx) == 1
    mu = np.full((H, W), np.nan, np.float32)
    phi = np.full((H, W), np.nan, np.float32)
    for r0 in range(0, H, chunk):
        blk = ssm[idx, r0:r0 + chunk].astype(np.float64)
        v = np.isfinite(blk)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(v, blk, 0).sum(0) / v.sum(0)
            a = np.where(v, blk - m, np.nan)
            pair = consec[:, None, None] & np.isfinite(a[1:]) & np.isfinite(a[:-1])
            p = np.where(pair, a[1:] * a[:-1], 0).sum(0) / np.where(pair, a[:-1] ** 2, 0).sum(0)
        mu[r0:r0 + chunk] = m
        phi[r0:r0 + chunk] = p
    return mu, np.clip(np.nan_to_num(phi, nan=0.9), 0.0, 0.999).astype(np.float32)


class SSMDataset:
    def __init__(self, cube_dir=None, lookback=C.LOOKBACK, horizons=C.HORIZONS,
                 seed=C.SEED, verbose=True):
        d = Path(cube_dir or C.CUBE_DIR)
        self.cube_dir = d
        self.meta = json.loads((d / "grid.json").read_text())
        self.dates = pd.to_datetime(self.meta["dates"])
        self.ssm = np.load(d / "ssm_4km_daily.npy").astype(np.float32)   # targets, NaN = missing
        self.land = np.load(d / "land_mask_4km.npy").astype(bool)
        self.ssm[:, ~self.land] = np.nan
        self.T, self.H, self.W = self.ssm.shape
        self.L = int(lookback)
        self.horizons = tuple(int(h) for h in horizons)
        self.maxh = max(self.horizons)
        self.seed = seed

        self.trainval_mask = np.asarray(self.dates <= pd.Timestamp(C.VAL_END))
        self.refit_statistics(np.asarray(self.dates <= pd.Timestamp(C.TRAIN_END)))
        self._make_temporal_split()
        self._make_spatial_split()
        self._fit_delta_scale()
        if verbose:
            print(self.summary_text())

    # ------------------------------------------------------------ statistics
    def refit_statistics(self, day_mask):
        """Fit normalisation and static per-cell features on the given days only,
        then rebuild the gap-filled inputs. Call _fit_delta_scale() afterwards if the
        training issue days changed."""
        self.fit_mask = np.asarray(day_mask, bool)
        self._fit_stats(self.fit_mask)
        self.x = None                    # free the old inputs before building new ones
        x = _ffill_time(self.ssm)       # inputs: forward filled; leading gaps get the climatology
        gap = np.isnan(x) & self.land[None]
        if gap.any():
            x[gap] = np.broadcast_to(self.mu, x.shape)[gap]
        self.x = x
        if hasattr(self, "_base_static"):
            del self._base_static        # cached static stack in train.py

    def _fit_stats(self, day_mask):
        idx = np.nonzero(day_mask)[0]
        consec = np.diff(idx) == 1
        self.n_train_days = len(idx)
        H, W = self.H, self.W
        mu = np.full((H, W), np.nan, np.float32)
        sd = np.full((H, W), np.nan, np.float32)
        wf = np.full((H, W), np.nan, np.float32)
        phi = np.full((H, W), np.nan, np.float32)
        s1 = s2 = cnt = 0.0
        for r0 in range(0, H, 64):
            blk = self.ssm[idx, r0:r0 + 64].astype(np.float64)
            v = np.isfinite(blk)
            n = v.sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                m = np.where(v, blk, 0).sum(0) / n
                var = np.where(v, (blk - m) ** 2, 0).sum(0) / n
                w = np.where(v, blk < C.WILT_LO, False).sum(0) / n
                a = np.where(v, blk - m, np.nan)
                pair = consec[:, None, None] & np.isfinite(a[1:]) & np.isfinite(a[:-1])
                num = np.where(pair, a[1:] * a[:-1], 0).sum(0)
                den = np.where(pair, a[:-1] ** 2, 0).sum(0)
                p = num / den
            mu[r0:r0 + 64] = m
            sd[r0:r0 + 64] = np.sqrt(var)
            wf[r0:r0 + 64] = w
            phi[r0:r0 + 64] = p
            s1 += np.where(v, blk, 0).sum()
            s2 += np.where(v, blk ** 2, 0).sum()
            cnt += v.sum()
        self.gmean = float(s1 / cnt)
        self.gstd = float(np.sqrt(s2 / cnt - self.gmean ** 2))
        land = self.land
        for arr, fill in ((mu, self.gmean), (sd, 0.0), (wf, 0.0), (phi, 0.9)):
            arr[land & ~np.isfinite(arr)] = fill
        self.mu, self.sd, self.wf = mu, sd, wf
        self.phi = np.clip(phi, 0.0, 0.999).astype(np.float32)

        yy, xx = np.meshgrid(np.linspace(1, -1, self.H), np.linspace(-1, 1, self.W), indexing="ij")
        st = np.stack([(mu - self.gmean) / self.gstd, sd / self.gstd, wf, self.phi,
                       yy.astype(np.float32), xx.astype(np.float32)]).astype(np.float32)
        st[:, ~land] = 0.0
        self.static = np.nan_to_num(st)

    def _make_temporal_split(self):
        t = np.arange(self.T)
        ok = (t >= self.L - 1) & (t + self.maxh < self.T)
        d0 = self.dates.values
        dend = np.array([d0[min(i + self.maxh, self.T - 1)] for i in t])
        tr = ok & (dend <= np.datetime64(C.TRAIN_END))
        va = ok & (d0 >= np.datetime64(C.VAL_START)) & (dend <= np.datetime64(C.VAL_END))
        tv = ok & (dend <= np.datetime64(C.VAL_END))
        te = ok & (d0 >= np.datetime64(C.TEST_START)) & (dend <= np.datetime64(C.TEST_END))
        self.t_train, self.t_val, self.t_test = t[tr], t[va], t[te]
        self.t_trainval = t[tv]     # used only for the final refit after model selection

    def _make_spatial_split(self):
        B = C.SPATIAL_BLOCK
        rng = np.random.default_rng(self.seed)
        nbr, nbc = -(-self.H // B), -(-self.W // B)
        bid = (np.arange(self.H)[:, None] // B) * nbc + (np.arange(self.W)[None] // B)
        landfrac = np.bincount(bid.ravel(), weights=self.land.ravel(), minlength=nbr * nbc) / (B * B)
        eligible = np.nonzero(landfrac >= C.MIN_BLOCK_LAND)[0]
        k = int(round(C.HOLDOUT_FRAC * len(eligible)))
        hold = rng.choice(eligible, size=k, replace=False)
        unseen = np.isin(bid, hold) & self.land
        dist = distance_transform_edt(~unseen)
        buffer = self.land & ~unseen & (dist <= C.BUFFER)
        seen = self.land & ~unseen & ~buffer
        self.block_id = bid
        self.holdout_blocks = np.sort(hold)
        self.regions = {"seen": seen, "unseen": unseen, "buffer": buffer, "all": self.land}

    def _fit_delta_scale(self, n=400_000):
        """Std of the h-day change over training days and the training region."""
        rng = np.random.default_rng(self.seed + 1)
        rr, cc = np.nonzero(self.regions["seen"])
        t = rng.choice(self.t_train, n)
        k = rng.integers(0, len(rr), n)
        r, c = rr[k], cc[k]
        x0 = self.x[t, r, c]
        out = []
        for h in self.horizons:
            d = self.ssm[t + h, r, c] - x0
            out.append(float(np.nanstd(d)))
        self.dscale = np.array(out, np.float32)

    # ------------------------------------------------------------ helpers
    def zn(self, a):
        z = (a - self.gmean) / self.gstd
        return np.nan_to_num(z, nan=0.0).astype(np.float32)

    def doy(self, t):
        d = self.dates[np.asarray(t)].dayofyear.values
        ang = 2 * np.pi * (d - 1) / 365.0
        return np.sin(ang).astype(np.float32), np.cos(ang).astype(np.float32)

    def truth(self, t_list):
        """Observed fields at issue + h: (n, n_h, H, W), and issue state (n, H, W)."""
        t_list = np.asarray(t_list)
        y = np.stack([self.ssm[t_list + h] for h in self.horizons], axis=1)
        return y, self.x[t_list]

    def split_dates(self, name):
        t = {"train": self.t_train, "val": self.t_val, "test": self.t_test}[name]
        return self.dates[t]

    def summary(self):
        reg = {k: int(v.sum()) for k, v in self.regions.items()}
        rng = lambda t: f"{self.dates[t[0]].date()} to {self.dates[t[-1]].date()}"
        return {
            "grid": [self.T, self.H, self.W], "land_cells": int(self.land.sum()),
            "lookback_days": self.L, "horizons_days": list(self.horizons),
            "issue_days": {"train": len(self.t_train), "val": len(self.t_val), "test": len(self.t_test)},
            "issue_ranges": {"train": rng(self.t_train), "val": rng(self.t_val), "test": rng(self.t_test)},
            "region_cells": reg,
            "holdout_blocks": int(len(self.holdout_blocks)),
            "train_mean_ssm": round(self.gmean, 4), "train_std_ssm": round(self.gstd, 4),
            "delta_std_by_horizon": dict(zip(map(str, self.horizons), np.round(self.dscale, 4).tolist())),
        }

    def summary_text(self):
        s = self.summary()
        lines = [f"Cube {s['grid']} | land cells {s['land_cells']:,} | lookback {self.L} d | horizons {self.horizons}"]
        for k in ("train", "val", "test"):
            lines.append(f"  {k:<5} issue days {s['issue_days'][k]:>3}  ({s['issue_ranges'][k]})")
        r = s["region_cells"]
        lines.append(f"  regions: seen {r['seen']:,} | unseen {r['unseen']:,} | buffer {r['buffer']:,}")
        lines.append(f"  change std (m3/m3) by horizon: {s['delta_std_by_horizon']}")
        return "\n".join(lines)
