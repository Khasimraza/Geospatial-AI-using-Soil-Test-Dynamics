"""Robustness experiments on top of the main pipeline.

1. Spatial block k-fold: the 256 km blocks are divided into k groups. Each group
   is held out once (with the 52 km buffer) while the models train on the rest.
   The temporal split stays the same. Fold 0 is the main held-out set.
2. Season-balanced temporal split: one test month per season (Feb, May, Aug, Nov),
   validation in Apr and Oct, training on the remaining months, with a 7-day gap
   between training/validation targets and test targets. All statistics are refit
   on training months only.

Both answer different questions from the main split; scores are not directly
comparable across splits (see the notebooks).
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from . import baselines as B
from . import config as C
from . import evaluate as E
from . import train as T

SEASONAL = {"train": [1, 3, 6, 7, 9, 12], "val": [4, 10], "test": [2, 5, 8, 11]}
SEASON_NAME = {2: "Feb (winter)", 5: "May (spring)", 8: "Aug (summer)", 11: "Nov (autumn)"}


# ------------------------------------------------------------------ shared
def fit_and_predict(ds, name, run_dir, overrides=None):
    """Train one model on ds's current split and return its test-day forecasts (change)."""
    ov = dict(overrides or {})
    t = ds.t_test
    if name == "persistence":
        return B.predict_persistence(ds, t)
    if name == "damped_persistence":
        return B.predict_damped(ds, t)
    if name == "gradient_boosting":
        init = {k: ov.pop(k) for k in list(ov) if k in ("max_iter", "step")}
        gb = B.GBForecaster(**init).fit(ds, **ov)
        gb.save(run_dir)
        return gb.predict_grid(ds, t, verbose=False)
    if name == "lstm":
        m, _ = T.train_lstm(ds, run_dir, **ov)
        return T.predict_grid_lstm(m, ds, t, verbose=False)
    m, _ = T.train_gridded(name, ds, run_dir, **ov)
    return T.predict_grid_gridded(m, ds, t, verbose=False)


# ------------------------------------------------------------------ spatial k-fold
def set_holdout(ds, blocks):
    unseen = np.isin(ds.block_id, blocks) & ds.land
    dist = distance_transform_edt(~unseen)
    buffer = ds.land & ~unseen & (dist <= C.BUFFER)
    seen = ds.land & ~unseen & ~buffer
    ds.holdout_blocks = np.sort(np.asarray(blocks))
    ds.regions = {"seen": seen, "unseen": unseen, "buffer": buffer, "all": ds.land}
    ds._fit_delta_scale()


def spatial_folds(ds, k=5, seed=C.SEED):
    """k groups of eligible blocks; group 0 is the main held-out set."""
    nb = C.SPATIAL_BLOCK
    nbr, nbc = -(-ds.H // nb), -(-ds.W // nb)
    landfrac = np.bincount(ds.block_id.ravel(), weights=ds.land.ravel(),
                           minlength=nbr * nbc) / (nb * nb)
    eligible = np.nonzero(landfrac >= C.MIN_BLOCK_LAND)[0]
    first = np.sort(np.asarray(ds.holdout_blocks))
    rest = np.random.default_rng(seed).permutation(np.setdiff1d(eligible, first))
    return [first] + [np.sort(a) for a in np.array_split(rest, k - 1)]


def fold_map(ds, folds):
    m = np.full(ds.land.shape, np.nan)
    for f, blocks in enumerate(folds):
        m[np.isin(ds.block_id, blocks) & ds.land] = f
    return m


def run_spatial_cv(ds, models, out_dir, k=5, overrides=None):
    """Resumable per fold and model: a model already scored in a fold is reused,
    so adding models later only trains the new ones."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = spatial_folds(ds, k)
    original = ds.holdout_blocks.copy()
    rows = []
    try:
        for f, blocks in enumerate(folds):
            fp = out_dir / f"fold{f}_metrics.csv"
            done = pd.read_csv(fp) if fp.exists() else pd.DataFrame(columns=["model"])
            todo = [n for n in models if n not in set(done.model)]
            if not todo:
                print(f"[skip] fold {f}: all models done")
                rows.append(done[done.model.isin(models)])
                continue
            set_holdout(ds, blocks)
            print(f"\n=== fold {f + 1} of {k}: {len(blocks)} held-out blocks, "
                  f"{ds.regions['unseen'].sum():,} held-out cells; training {todo} ===", flush=True)
            truth, x0 = ds.truth(ds.t_test)
            regs = {"unseen": ds.regions["unseen"], "seen": ds.regions["seen"]}
            for n in todo:
                t0 = time.time()
                p = fit_and_predict(ds, n, out_dir / f"fold{f}" / n, (overrides or {}).get(n))
                r = E.score(n, p, truth, x0, regs, ds.horizons)
                r["fold"] = f
                del p
                done = pd.concat([done, r], ignore_index=True) if len(done) else r
                done.to_csv(fp, index=False)       # saved after every model
                print(f"  fold {f}: {n} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
            rows.append(done[done.model.isin(models)])
            del truth, x0
    finally:
        set_holdout(ds, original)
    return pd.concat(rows, ignore_index=True), folds


def summarise_cv(res, region="unseen"):
    r = res[res.region == region]
    g = r.groupby(["model", "horizon"])
    out = pd.DataFrame({
        "skill_mean": g.skill_vs_persistence.mean(), "skill_std": g.skill_vs_persistence.std(),
        "skill_min": g.skill_vs_persistence.min(), "skill_max": g.skill_vs_persistence.max(),
        "rmse_mean": g.rmse.mean(), "rmse_std": g.rmse.std(),
        "onset_f1_mean": g.onset_f1.mean(), "onset_f1_std": g.onset_f1.std(),
        "folds_beating_persistence": g.skill_vs_persistence.apply(lambda s: int((s > 0).sum())),
        "n_folds": g.size()}).reset_index()
    return out


# ------------------------------------------------------------------ seasonal split
def apply_seasonal_split(ds, months=SEASONAL, gap=7):
    """Re-define issue days and refit all statistics on training months only."""
    mon = ds.dates.month.values
    lab = np.full(ds.T, "", dtype=object)
    for k, mm in months.items():
        lab[np.isin(mon, mm)] = k

    def near(t, k):
        lo, hi = max(t + 1 - gap, 0), min(t + ds.maxh + gap, ds.T - 1)
        return bool((lab[lo:hi + 1] == k).any())

    sets = {"train": [], "val": [], "test": [], "trainval": []}
    for t in range(ds.L - 1, ds.T - ds.maxh):
        tgt = lab[t + 1:t + ds.maxh + 1]
        if (tgt == "test").all():
            sets["test"].append(t)
        if (tgt == "train").all() and not near(t, "test") and not near(t, "val"):
            sets["train"].append(t)
        if (tgt == "val").all() and not near(t, "test"):
            sets["val"].append(t)
        if np.isin(tgt, ["train", "val"]).all() and not near(t, "test"):
            sets["trainval"].append(t)

    ds.refit_statistics(lab == "train")
    ds.trainval_mask = np.isin(lab, ["train", "val"])
    ds.t_train, ds.t_val = np.array(sets["train"]), np.array(sets["val"])
    ds.t_test, ds.t_trainval = np.array(sets["test"]), np.array(sets["trainval"])
    ds._fit_delta_scale()
    ds.day_label = lab
    summary = {k: len(v) for k, v in sets.items()}
    summary["months"] = {k: [pd.Timestamp(2019, m, 1).strftime("%b") for m in v] for k, v in months.items()}
    return summary


def run_seasonal(ds, models, out_dir, overrides=None):
    """Train on the season-balanced split (apply_seasonal_split first). Resumable per model."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    truth, x0 = ds.truth(ds.t_test)
    regs = {k: ds.regions[k] for k in ("seen", "unseen", "all")}
    issue_month = ds.dates[ds.t_test + 1].month.values   # season of the forecast target, not the issue day
    tabs, seas, days = [], [], []
    for n in models:
        fp = out_dir / f"{n}_metrics.csv"
        if fp.exists():
            print(f"[skip] {n}: results exist")
            tabs.append(pd.read_csv(fp))
            seas.append(pd.read_csv(out_dir / f"{n}_by_season.csv"))
            days.append(pd.read_csv(out_dir / f"{n}_daily.csv"))
            continue
        t0 = time.time()
        print(f"\n=== {n} ===", flush=True)
        p = fit_and_predict(ds, n, out_dir / n, (overrides or {}).get(n))
        r = E.score(n, p, truth, x0, regs, ds.horizons)
        s = []
        for m in sorted(set(issue_month)):
            i = issue_month == m
            q = E.score(n, p[i], truth[i], x0[i], {"all": ds.land}, ds.horizons)
            q["season"] = SEASON_NAME.get(m, str(m))
            s.append(q)
        s = pd.concat(s, ignore_index=True)
        d = E.daily_errors(n, p, truth, x0, {"all": ds.land, "unseen": ds.regions["unseen"]}, ds.horizons)
        r.to_csv(fp, index=False)
        s.to_csv(out_dir / f"{n}_by_season.csv", index=False)
        d.to_csv(out_dir / f"{n}_daily.csv", index=False)
        tabs.append(r)
        seas.append(s)
        days.append(d)
        del p
        print(f"  {n} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    daily = pd.concat(days, ignore_index=True)
    ci = E.bootstrap(daily) if "persistence" in models else None
    return pd.concat(tabs, ignore_index=True), season_skill(ds, daily), ci, daily


def season_skill(ds, daily, region="all"):
    """MSE skill vs persistence per test season, from per-day errors. Each test issue
    day is assigned to the season of its forecast target (issue day + 1)."""
    tm = ds.dates[ds.t_test + 1].month.values
    d = daily[daily.region == region].copy()
    d["season"] = [SEASON_NAME.get(tm[i], str(tm[i])) for i in d.day]
    g = d.groupby(["model", "horizon", "season"])
    out = (1 - g.sse.sum() / g.sse_persistence.sum()).rename("skill_vs_persistence").reset_index()
    out["rmse"] = np.sqrt(g.sse.sum() / g.n.sum()).values
    return out
