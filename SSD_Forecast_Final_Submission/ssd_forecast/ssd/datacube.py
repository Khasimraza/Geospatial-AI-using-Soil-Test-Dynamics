"""Single-pass builder for the analysis-ready soil moisture cube.

One read of every 3-hourly GeoTIFF produces, per month:
  * daily mean SSM aggregated to 4 km          (model cube, parts/daily4km_<m>.npy)
  * CONUS daily stress statistics at 1 km     (daily_stress_<m>2019.csv)
  * per-pixel wilting / saturation frequency  (<m>2019_freqmaps.npz)
  * per-timestep CONUS means                  (parts/timesteps_<m>.csv, for the diurnal cycle)

Months are processed independently and written atomically, so an interrupted
run resumes where it stopped. `assemble()` then stitches the months into
ssm_4km_daily.npy (365, 713, 1152) plus a land mask and grid metadata.

The cache file names and columns match what analysis_v2_12months.ipynb reads,
so the exploratory figures can be regenerated from the corrected cache.
"""
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

_RE = re.compile(r"VIP_1km_(\d{8})T(\d{4})\.tif$", re.IGNORECASE)


# ------------------------------------------------------------------ io
def parse_ts(path):
    m = _RE.search(Path(path).name)
    if not m:
        return None
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M")


def inventory(raw_dir=None):
    """All 2019 GeoTIFFs under raw_dir as a DataFrame sorted by time."""
    raw_dir = Path(raw_dir or C.RAW_DIR)
    rows = []
    for fp in raw_dir.rglob("*.tif"):
        ts = parse_ts(fp)
        if ts is not None and ts.year == C.YEAR:
            rows.append((ts, str(fp)))
    rows.sort()
    df = pd.DataFrame(rows, columns=["timestamp", "path"])
    df["month"] = [C.MONTHS[t.month - 1] for t in df["timestamp"]]
    return df


def read_ssm(fp):
    """One GeoTIFF as float32 with every non-observation set to NaN."""
    import rasterio
    with rasterio.open(fp) as src:
        a = src.read(1, out_dtype="float32")
    bad = ~np.isfinite(a) | (a <= C.VALID_MIN) | (a > C.VALID_MAX)
    a[bad] = np.nan
    return a


def block_mean(a, k=C.BLOCK, min_frac=C.MIN_BLOCK_FRAC):
    """NaN-aware k x k block average; cells with too few valid pixels -> NaN."""
    H, W = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    a = a[:H, :W]
    v = np.isfinite(a)
    s = np.where(v, a, 0.0).reshape(H // k, k, W // k, k).sum(axis=(1, 3))
    n = v.reshape(H // k, k, W // k, k).sum(axis=(1, 3))
    out = np.full(s.shape, np.nan, dtype=np.float32)
    ok = n >= min_frac * k * k
    out[ok] = (s[ok] / n[ok]).astype(np.float32)
    return out


def _atomic(path, writer):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        writer(f)
    os.replace(tmp, path)


def _outputs(out_dir, month):
    out_dir = Path(out_dir)
    parts = out_dir / "parts"
    return {
        "cube": parts / f"daily4km_{month}.npy",
        "dates": parts / f"dates_{month}.json",
        "steps": parts / f"timesteps_{month}.csv",
        "daily": out_dir / f"daily_stress_{month}{C.YEAR}.csv",
        "freq": out_dir / f"{month}{C.YEAR}_freqmaps.npz",
    }


# ------------------------------------------------------------------ month
def build_month(month, files, out_dir=None, block=C.BLOCK, verbose=True):
    """Process one month. `files` is a list of (timestamp, path) sorted by time."""
    out_dir = Path(out_dir or C.CUBE_DIR)
    (out_dir / "parts").mkdir(parents=True, exist_ok=True)
    outs = _outputs(out_dir, month)
    if all(p.exists() for p in outs.values()):
        return {"month": month, "status": "skip"}

    t0 = time.time()
    files = sorted(files)
    first = read_ssm(files[0][1])
    H, W = first.shape

    n_valid = np.zeros((H, W), np.int32)
    n_wilt = np.zeros((H, W), np.int32)
    n_sat = np.zeros((H, W), np.int32)
    m_sum = np.zeros((H, W), np.float32)
    d_sum = np.zeros((H, W), np.float32)
    d_cnt = np.zeros((H, W), np.uint8)

    steps, daily_rows, cubes, dates = [], [], [], []
    done = 0
    for day, grp in groupby(files, key=lambda x: x[0].date()):
        grp = list(grp)
        d_sum[:] = 0.0
        d_cnt[:] = 0
        for ts, fp in grp:
            if first is not None:
                a, first = first, None
            else:
                a = read_ssm(fp)
            v = np.isfinite(a)
            a0 = np.where(v, a, 0.0).astype(np.float32)
            n_valid += v
            n_wilt += a < C.WILT_LO          # NaN compares False
            n_sat += a > C.SAT_HI
            m_sum += a0
            d_sum += a0
            d_cnt += v
            nv = int(v.sum())
            steps.append({"timestamp": ts.isoformat(), "utc_hour": ts.hour,
                          "mean_ssm": float(a0.sum(dtype=np.float64) / nv) if nv else np.nan,
                          "n_valid": nv})
            del a, a0, v
            done += 1
            if verbose and done % 40 == 0:
                rate = done / (time.time() - t0)
                print(f"    {month}: {done}/{len(files)} files ({rate:.2f} files/s)", flush=True)

        dm = np.full((H, W), np.nan, np.float32)
        ok = d_cnt > 0
        dm[ok] = d_sum[ok] / d_cnt[ok]
        vals = dm[ok]
        n = vals.size
        daily_rows.append({
            "date": day.isoformat(),
            "mean_ssm": float(vals.mean()) if n else np.nan,
            "spatial_std": float(vals.std()) if n else np.nan,
            "wilt_frac": float((vals < C.WILT_LO).mean()) if n else np.nan,
            "subdry_frac": float(((vals >= C.WILT_LO) & (vals < C.OPT_LO)).mean()) if n else np.nan,
            "opt_frac": float(((vals >= C.OPT_LO) & (vals <= C.OPT_HI)).mean()) if n else np.nan,
            "subwet_frac": float(((vals > C.OPT_HI) & (vals <= C.SAT_HI)).mean()) if n else np.nan,
            "sat_frac": float((vals > C.SAT_HI).mean()) if n else np.nan,
            "n_valid": int(n),
            "n_timesteps": len(grp),
        })
        cubes.append(block_mean(dm, block))
        dates.append(day.isoformat())
        del dm, vals

    denom = n_valid.astype(np.float32)
    denom[denom == 0] = np.nan
    wilt_freq = (n_wilt / denom).astype(np.float32)
    sat_freq = (n_sat / denom).astype(np.float32)
    ssm_mean = (m_sum / denom).astype(np.float32)

    import rasterio
    with rasterio.open(files[0][1]) as src:
        b = src.bounds

    cube = np.stack(cubes).astype(np.float32)
    _atomic(outs["cube"], lambda f: np.save(f, cube))
    _atomic(outs["dates"], lambda f: f.write(json.dumps(dates).encode()))
    _atomic(outs["steps"], lambda f: f.write(pd.DataFrame(steps).to_csv(index=False).encode()))
    _atomic(outs["freq"], lambda f: np.savez_compressed(
        f, wilt_freq=wilt_freq, sat_freq=sat_freq, ssm_mean=ssm_mean,
        n_valid=n_valid.astype(np.int16),
        bounds_left=b.left, bounds_right=b.right, bounds_bottom=b.bottom, bounds_top=b.top))
    # the daily CSV is written last: its presence marks the month as complete
    _atomic(outs["daily"], lambda f: f.write(pd.DataFrame(daily_rows).to_csv(index=False).encode()))

    return {"month": month, "status": "built", "files": len(files),
            "days": len(dates), "minutes": round((time.time() - t0) / 60, 1)}


def build_all(raw_dir=None, out_dir=None, n_workers=2, months=None):
    """Build every month (resumable). n_workers > 1 runs months in parallel."""
    out_dir = Path(out_dir or C.CUBE_DIR)
    inv = inventory(raw_dir)
    if inv.empty:
        raise FileNotFoundError(f"No VIP_1km_*.tif files under {raw_dir or C.RAW_DIR}")
    todo = []
    for m in (months or C.MONTHS):
        sub = inv[inv["month"] == m]
        if sub.empty:
            print(f"[MISSING] {m}: no files")
            continue
        todo.append((m, list(zip(sub["timestamp"], sub["path"]))))
    print(f"{len(inv)} files across {len(todo)} months -> {out_dir}")

    results = []
    t0 = time.time()
    if n_workers <= 1:
        for m, files in todo:
            r = build_month(m, files, out_dir)
            print(f"[{r['status'].upper():5}] {m} {r}", flush=True)
            results.append(r)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(build_month, m, files, out_dir, C.BLOCK, False): m for m, files in todo}
            for fut in as_completed(futs):
                r = fut.result()
                el = (time.time() - t0) / 60
                print(f"[{r['status'].upper():5}] {r['month']:<10} {r}  (elapsed {el:.1f} min)", flush=True)
                results.append(r)
    return pd.DataFrame(results)


# ------------------------------------------------------------------ assemble
def assemble(raw_dir=None, out_dir=None):
    """Stitch monthly parts into the full-year cube and write grid metadata.
    rasterio is only needed for the map projection; if it cannot be loaded, the
    projection already stored in grid.json is kept."""
    out_dir = Path(out_dir or C.CUBE_DIR)
    cubes, dates, steps = [], [], []
    for m in C.MONTHS:
        o = _outputs(out_dir, m)
        if not o["daily"].exists():
            raise FileNotFoundError(f"Month {m} is not built yet ({o['daily']})")
        cubes.append(np.load(o["cube"]))
        dates += json.loads(o["dates"].read_text())
        steps.append(pd.read_csv(o["steps"]))

    full = pd.date_range(f"{C.YEAR}-01-01", f"{C.YEAR}-12-31", freq="D")
    have = pd.to_datetime(dates)
    cube = np.concatenate(cubes).astype(np.float32)
    h, w = cube.shape[1:]
    out = np.full((len(full), h, w), np.nan, np.float32)
    pos = full.get_indexer(have)
    out[pos] = cube
    missing = [str(d.date()) for d in full.difference(have)]

    land = np.isfinite(out).mean(axis=0) >= 0.5
    out[:, ~land] = np.nan

    _atomic(out_dir / "ssm_4km_daily.npy", lambda f: np.save(f, out))
    _atomic(out_dir / "land_mask_4km.npy", lambda f: np.save(f, land))

    st = pd.concat(steps, ignore_index=True)
    diurnal = (st.groupby("utc_hour")["mean_ssm"]
                 .agg(mean_ssm="mean", std_ssm="std", n_days="count").reset_index())
    diurnal.to_csv(out_dir / f"diurnal_stress_{C.YEAR}.csv", index=False)
    st.to_csv(out_dir / "timestep_inventory.csv", index=False)

    meta = {"year": C.YEAR, "block_km": C.BLOCK, "shape": [len(full), h, w],
            "dates": [str(d.date()) for d in full], "missing_days": missing,
            "n_land_cells": int(land.sum()), "n_timesteps": int(len(st))}
    old_fp = out_dir / "grid.json"
    if old_fp.exists():
        old = json.loads(old_fp.read_text())
        meta.update({k: old[k] for k in ("crs_wkt", "transform_4km", "transform_1km", "shape_1km") if k in old})
    try:
        import rasterio
        inv = inventory(raw_dir)
        first = inv["path"].iloc[0] if len(inv) else None
    except Exception as err:          # e.g. DLL blocked by a Windows application-control policy
        print(f"rasterio unavailable ({type(err).__name__}); keeping the stored projection")
        first = None
    if first is not None:
        with rasterio.open(first) as src:
            t = src.transform
            meta["crs_wkt"] = src.crs.to_wkt()
            meta["transform_4km"] = [t.a * C.BLOCK, t.b, t.c, t.d, t.e * C.BLOCK, t.f]
            meta["transform_1km"] = [t.a, t.b, t.c, t.d, t.e, t.f]
            meta["shape_1km"] = [src.height, src.width]
    (out_dir / "grid.json").write_text(json.dumps(meta, indent=1))
    return meta


def qa_report(out_dir=None):
    """Quick quality summary of the assembled cube."""
    out_dir = Path(out_dir or C.CUBE_DIR)
    cube = np.load(out_dir / "ssm_4km_daily.npy", mmap_mode="r")
    land = np.load(out_dir / "land_mask_4km.npy")
    meta = json.loads((out_dir / "grid.json").read_text())
    dates = pd.to_datetime(meta["dates"])
    rows = []
    for t, d in enumerate(dates):
        v = cube[t][land]
        fin = np.isfinite(v)
        rows.append({"date": d, "coverage": fin.mean(), "mean": np.nanmean(v) if fin.any() else np.nan,
                     "wilt_frac": np.mean(v[fin] < C.WILT_LO) if fin.any() else np.nan})
    df = pd.DataFrame(rows)
    monthly = df.groupby(df["date"].dt.month).agg(coverage=("coverage", "mean"),
                                                   mean_ssm=("mean", "mean"),
                                                   wilt_frac=("wilt_frac", "mean"))
    print(f"cube {cube.shape}, land cells {land.sum():,} of {land.size:,} "
          f"({land.mean():.1%}), missing days: {meta['missing_days'] or 'none'}")
    print(f"timesteps read: {meta['n_timesteps']}")
    return df, monthly
