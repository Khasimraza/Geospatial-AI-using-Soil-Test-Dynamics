"""Common scoring for every forecast on the same issue days, horizons and regions.

Continuous: RMSE, unbiased RMSE, bias, R2, MSE skill score against persistence,
            correlation of predicted and observed change.
Stress:     wilting (SSM < 0.10) F1 / precision / recall / ROC-AUC on all cells,
            plus the two transition subsets that persistence cannot predict:
            onset    (not wilting at issue, wilting at t+h)
            recovery (wilting at issue, not wilting at t+h)
Uncertainty: block bootstrap over issue days for RMSE, skill and paired differences.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C


def _prf(y, p):
    tp = np.sum(y & p)
    fp = np.sum(~y & p)
    fn = np.sum(y & ~p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, prec, rec


def _auc(y, score, rng, nmax=2_000_000):
    if y.all() or not y.any():
        return np.nan
    if len(y) > nmax:
        k = rng.choice(len(y), nmax, replace=False)
        y, score = y[k], score[k]
    return float(roc_auc_score(y, score))


def to_level(delta, x0, j):
    """Forecast level for horizon index j from a stored change array."""
    return x0 + delta[:, j].astype(np.float32)


def score(name, pred, truth, x0, regions, horizons, seed=C.SEED):
    """One row per (horizon, region). pred = forecast change (n, n_h, H, W);
    truth (n, n_h, H, W); x0 issue state (n, H, W)."""
    rng = np.random.default_rng(seed)
    rows = []
    for j, h in enumerate(horizons):
        p = to_level(pred, x0, j)
        y = truth[:, j]
        for rname, mask in regions.items():
            v = mask[None] & np.isfinite(y) & np.isfinite(p) & np.isfinite(x0)
            pv, yv, xv = p[v], y[v], x0[v]
            e = pv - yv
            mse = float(np.mean(e ** 2))
            bias = float(np.mean(e))
            mse_p = float(np.mean((xv - yv) ** 2))
            dp, dy = pv - xv, yv - xv
            r_chg = float(np.corrcoef(dp, dy)[0, 1]) if dp.std() > 0 else np.nan
            row = {"model": name, "horizon": h, "region": rname, "n": int(v.sum()),
                   "rmse": np.sqrt(mse), "ubrmse": np.sqrt(max(mse - bias ** 2, 0.0)), "bias": bias,
                   "r2": 1 - np.sum(e ** 2) / np.sum((yv - yv.mean()) ** 2),
                   "skill_vs_persistence": 1 - mse / mse_p if mse_p > 0 else np.nan,
                   "change_corr": r_chg}
            yw, pw = yv < C.WILT_LO, pv < C.WILT_LO
            f1, pr, rc = _prf(yw, pw)
            row.update(wilt_f1=f1, wilt_precision=pr, wilt_recall=rc, wilt_auc=_auc(yw, -pv, rng))
            on = xv >= C.WILT_LO
            f1, pr, rc = _prf(yw[on], pw[on])
            row.update(onset_events=int(yw[on].sum()), onset_f1=f1, onset_precision=pr,
                       onset_recall=rc, onset_auc=_auc(yw[on], -pv[on], rng))
            off = ~on
            yr, prr = ~yw[off], ~pw[off]
            f1, pr, rc = _prf(yr, prr)
            row.update(recovery_events=int(yr.sum()), recovery_f1=f1, recovery_precision=pr,
                       recovery_recall=rc, recovery_auc=_auc(yr, pv[off], rng))
            rows.append(row)
    return pd.DataFrame(rows)


def daily_errors(name, pred, truth, x0, regions, horizons):
    """Per issue day sums for bootstrap and time-series plots."""
    rows = []
    for j, h in enumerate(horizons):
        p = to_level(pred, x0, j)
        y = truth[:, j]
        for rname, mask in regions.items():
            v = mask[None] & np.isfinite(y) & np.isfinite(p)
            e2 = np.where(v, (p - y) ** 2, 0).sum((1, 2))
            ep = np.where(v, (x0 - y) ** 2, 0).sum((1, 2))
            n = v.sum((1, 2))
            for i in range(len(n)):
                rows.append({"model": name, "horizon": h, "region": rname, "day": i,
                             "sse": e2[i], "sse_persistence": ep[i], "n": n[i]})
    return pd.DataFrame(rows)


def bootstrap(daily, reference="persistence", n_boot=2000, block=5, seed=C.SEED):
    """Moving-block bootstrap over issue days (blocks of `block` days keep
    autocorrelation). Returns RMSE and skill with 95 percent intervals, and the
    paired RMSE difference to `reference`."""
    rng = np.random.default_rng(seed)
    days = np.sort(daily["day"].unique())
    nd = len(days)
    nb = -(-nd // block)
    starts = rng.integers(0, nd - block + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None]).reshape(n_boot, -1)[:, :nd]
    out = []
    for (h, rg), g in daily.groupby(["horizon", "region"]):
        ref = g[g.model == reference].set_index("day").reindex(days)
        for m, gm in g.groupby("model"):
            d = gm.set_index("day").reindex(days)
            sse, n, ssp = d["sse"].values, d["n"].values, d["sse_persistence"].values
            rmse_b = np.sqrt(sse[idx].sum(1) / n[idx].sum(1))
            skill_b = 1 - sse[idx].sum(1) / ssp[idx].sum(1)
            ref_b = np.sqrt(ref["sse"].values[idx].sum(1) / ref["n"].values[idx].sum(1))
            diff_b = rmse_b - ref_b
            out.append({"model": m, "horizon": h, "region": rg,
                        "rmse": np.sqrt(sse.sum() / n.sum()),
                        "rmse_lo": np.percentile(rmse_b, 2.5), "rmse_hi": np.percentile(rmse_b, 97.5),
                        "skill": 1 - sse.sum() / ssp.sum(),
                        "skill_lo": np.percentile(skill_b, 2.5), "skill_hi": np.percentile(skill_b, 97.5),
                        f"rmse_minus_{reference}": np.sqrt(sse.sum() / n.sum()) - np.sqrt(ref["sse"].sum() / ref["n"].sum()),
                        "diff_lo": np.percentile(diff_b, 2.5), "diff_hi": np.percentile(diff_b, 97.5),
                        "p_not_better": float(np.mean(diff_b >= 0))})
    return pd.DataFrame(out)


def pixel_skill(pred, truth, x0, j):
    """Per-pixel RMSE and MSE skill over the test issue days for horizon index j."""
    p = to_level(pred, x0, j)
    y = truth[:, j]
    v = np.isfinite(p) & np.isfinite(y)
    n = v.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mse = np.where(v, (p - y) ** 2, 0).sum(0) / n
        mse_p = np.where(v, (x0 - y) ** 2, 0).sum(0) / n
        skill = 1 - mse / mse_p
    return np.sqrt(mse), skill


def load_predictions(run_dir, names):
    run_dir = Path(run_dir)
    preds = {}
    for n in names:
        fp = run_dir / n / "pred_test.npy"
        if fp.exists():
            preds[n] = np.load(fp, mmap_mode="r")
        else:
            print(f"[missing] {fp}")
    return preds
