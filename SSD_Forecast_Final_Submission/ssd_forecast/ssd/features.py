"""Pixel-level samples and engineered features (gradient boosting and LSTM)."""
import numpy as np

from . import config as C

TAB_NAMES = (
    [f"lag{k}" for k in range(7)]
    + ["mean3", "mean7", "mean14", f"mean{C.LOOKBACK}", "std7", "min7", "max7",
       "chg1", "chg3", "chg7", "days_since_wetting", "max_rise7"]
    + ["clim_mean", "clim_std", "clim_wilt_freq", "ar1_phi", "anomaly", "y_coord", "x_coord"]
)


def sample_pixels(ds, t_pool, region, n, rng):
    """Random (issue day, row, col) triples with complete targets inside `region`."""
    rr, cc = np.nonzero(region)
    m = int(n * 1.15) + 1000
    t = rng.choice(t_pool, m)
    k = rng.integers(0, len(rr), m)
    r, c = rr[k], cc[k]
    ok = np.ones(m, bool)
    for h in ds.horizons:
        ok &= np.isfinite(ds.ssm[t + h, r, c])
    t, r, c = t[ok][:n], r[ok][:n], c[ok][:n]
    return t, r, c


def history(ds, t, r, c):
    """Raw input history (n, L) in m3/m3, oldest first."""
    idx = t[:, None] + np.arange(-ds.L + 1, 1)[None, :]
    return ds.x[idx, r[:, None], c[:, None]]


def targets(ds, t, r, c, scaled=True):
    """Change from the issue state for each horizon: (n, n_h)."""
    x0 = ds.x[t, r, c]
    y = np.stack([ds.ssm[t + h, r, c] - x0 for h in ds.horizons], axis=1)
    return (y / ds.dscale[None]).astype(np.float32) if scaled else y.astype(np.float32)


def tabular(ds, hist, t, r, c):
    """Engineered features (n, len(TAB_NAMES)) from raw history."""
    x0 = hist[:, -1]
    L = hist.shape[1]
    f = [hist[:, -1 - k] for k in range(7)]
    f += [hist[:, -3:].mean(1), hist[:, -7:].mean(1), hist[:, -14:].mean(1), hist.mean(1),
          hist[:, -7:].std(1), hist[:, -7:].min(1), hist[:, -7:].max(1),
          x0 - hist[:, -2], x0 - hist[:, -4], x0 - hist[:, -8]]
    rise = np.diff(hist, axis=1)
    wet = rise > 0.01
    rev = wet[:, ::-1]
    dsw = np.where(rev.any(1), rev.argmax(1), L).astype(np.float32)
    f += [dsw, rise[:, -7:].max(1)]
    # Day of year is deliberately not a feature: training months (Jan to Oct)
    # never contain Nov to Dec dates, so it would force extrapolation.
    mu = ds.mu[r, c]
    f += [mu, ds.sd[r, c], ds.wf[r, c], ds.phi[r, c], x0 - mu,
          ds.static[4, r, c], ds.static[5, r, c]]
    return np.stack(f, axis=1).astype(np.float32)


def lstm_inputs(ds, hist, t, r, c):
    """Sequence (n, L, 2): normalised level and daily change; static (n, 6)."""
    z = ds.zn(hist)
    dz = np.concatenate([np.zeros_like(z[:, :1]), np.diff(z, axis=1)], axis=1)
    seq = np.stack([z, dz], axis=-1).astype(np.float32)
    stat = ds.static[:, r, c].T.astype(np.float32)
    return seq, stat


def land_pixels(ds):
    return np.nonzero(ds.land)
