"""Training loops and full-grid inference for the neural forecasters."""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

from . import config as C
from . import features as F
from .models import build, n_params

# Selection phase: train on Jan to Aug, early stopping on Sep to Oct.
# Refit phase (refit=True): retrain from scratch on Jan to Oct for the selected
# number of epochs, replaying the learning-rate trajectory of the selection run.
DEFAULTS = {
    "lstm": dict(n_train=300_000, n_val=60_000, batch=1024, lr=1e-3, weight_decay=1e-4,
                 max_epochs=25, patience=5, refit=True),
    # Gridded models (v2): learn a correction to damped persistence ("damped"
    # target), four times more crops per epoch and a larger fixed validation set.
    # These choices were made from validation-month behaviour of v1.
    "cnn": dict(patch=64, samples_per_epoch=12000, n_val=2000, batch=16, lr=3e-4,
                weight_decay=1e-4, max_epochs=30, patience=6, refit=True, target="damped"),
    "convlstm": dict(patch=64, samples_per_epoch=6000, n_val=1200, batch=8, lr=2e-4,
                     weight_decay=1e-4, max_epochs=25, patience=6, refit=True, target="damped"),
}


def _damped_change(ds, x0, sl, h):
    """Damped-persistence change for horizon h on a window (training-month mu, phi)."""
    mu = ds.mu[sl]
    return (ds.phi[sl] ** h - 1.0) * (x0 - mu)


def set_seed(seed=C.SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_threads():
    n = max(1, (os.cpu_count() or 2) - 1)
    torch.set_num_threads(n)
    return n


def get_device():
    """CUDA GPU when available, otherwise CPU. Override with SSD_DEVICE=cpu."""
    want = os.environ.get("SSD_DEVICE", "").lower()
    if want == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    torch.backends.cudnn.benchmark = True
    return torch.device("cuda")


def device_info():
    d = get_device()
    return f"{d} ({torch.cuda.get_device_name(0)})" if d.type == "cuda" else "cpu"


def masked_mse(pred, target, mask):
    m = mask.float()
    return ((pred - target) ** 2 * m).sum() / m.sum().clamp_min(1.0)


# ================================================================== pixel LSTM
def _lstm_tensors(ds, t, r, c):
    hist = F.history(ds, t, r, c)
    seq, stat = F.lstm_inputs(ds, hist, t, r, c)
    y = F.targets(ds, t, r, c, scaled=True)
    return torch.from_numpy(seq), torch.from_numpy(stat), torch.from_numpy(y)


def _lstm_epoch(model, opt, S, Z, Y, batch):
    model.train()
    dev = next(model.parameters()).device
    perm = torch.randperm(len(Y))
    tl = 0.0
    for i in range(0, len(Y), batch):
        b = perm[i:i + batch]
        loss = Fn.mse_loss(model(S[b].to(dev), Z[b].to(dev)), Y[b].to(dev))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tl += loss.item() * len(b)
    return tl / len(Y)


def train_lstm(ds, run_dir, **overrides):
    cfg = {**DEFAULTS["lstm"], **overrides}
    set_seed()
    threads = setup_threads()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED)
    S, Z, Y = _lstm_tensors(ds, *F.sample_pixels(ds, ds.t_train, ds.regions["seen"], cfg["n_train"], rng))
    Sv, Zv, Yv = _lstm_tensors(ds, *F.sample_pixels(ds, ds.t_val, ds.regions["seen"], cfg["n_val"], rng))
    dev = get_device()
    model = build("lstm", ds.L, len(ds.horizons)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    print(f"LSTM: {n_params(model):,} parameters | train {len(Y):,} | val {len(Yv):,} | device {device_info()}")

    best, wait, hist = np.inf, 0, []
    for ep in range(1, cfg["max_epochs"] + 1):
        t0 = time.time()
        lr = opt.param_groups[0]["lr"]
        tl = _lstm_epoch(model, opt, S, Z, Y, cfg["batch"])
        vl = _eval_lstm(model, Sv, Zv, Yv)
        sched.step(vl["loss"])
        row = {"epoch": ep, "train_loss": tl, "val_loss": vl["loss"],
               **{f"val_skill_h{h}": s for h, s in zip(ds.horizons, vl["skill"])},
               "lr": lr, "seconds": time.time() - t0}
        hist.append(row)
        flag = ""
        if vl["loss"] < best - 1e-5:
            best, wait, flag = vl["loss"], 0, "  *"
            torch.save(model.state_dict(), run_dir / "model_selection.pt")
        else:
            wait += 1
        _print_epoch(ep, tl, vl, ds.horizons, row["seconds"], flag)
        if wait >= cfg["patience"]:
            print(f"  early stop at epoch {ep}")
            break
    hist = pd.DataFrame(hist)
    hist.to_csv(run_dir / "history.csv", index=False)
    best_ep = int(hist.loc[hist.val_loss.idxmin(), "epoch"])
    model.load_state_dict(torch.load(run_dir / "model_selection.pt", map_location=dev))

    if cfg["refit"]:
        print(f"Refit on Jan to Oct for {best_ep} epochs")
        set_seed()
        S, Z, Y = _lstm_tensors(ds, *F.sample_pixels(ds, ds.t_trainval, ds.regions["seen"], cfg["n_train"], rng))
        model = build("lstm", ds.L, len(ds.horizons)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        for ep, lr in enumerate(hist.lr.values[:best_ep], 1):
            for g in opt.param_groups:
                g["lr"] = lr
            t0 = time.time()
            tl = _lstm_epoch(model, opt, S, Z, Y, cfg["batch"])
            print(f"  refit epoch {ep:2d}/{best_ep} train {tl:.4f} ({time.time() - t0:.0f}s)", flush=True)
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "config.json").write_text(json.dumps({"model": "lstm", **cfg, "best_epoch": best_ep,
                                                     "params": n_params(model)}, indent=1))
    model.eval()
    return model, hist


def _print_epoch(ep, tl, vl, horizons, sec, flag):
    print(f"  epoch {ep:2d} train {tl:.4f} val {vl['loss']:.4f} skill "
          + " ".join(f"h{h}:{s:+.3f}" for h, s in zip(horizons, vl["skill"]))
          + f" ({sec:.0f}s){flag}", flush=True)


@torch.no_grad()
def _eval_lstm(model, S, Z, Y, bs=8192):
    model.eval()
    dev = next(model.parameters()).device
    P = torch.cat([model(S[i:i + bs].to(dev), Z[i:i + bs].to(dev)).cpu() for i in range(0, len(Y), bs)])
    mse = ((P - Y) ** 2).mean(0)
    mse_p = (Y ** 2).mean(0)
    return {"loss": float(mse.mean()), "skill": (1 - mse / mse_p).tolist()}


@torch.no_grad()
def predict_grid_lstm(model, ds, t_list, bs=32768, verbose=True):
    model.eval()
    r, c = F.land_pixels(ds)
    out = np.full((len(t_list), len(ds.horizons), ds.H, ds.W), np.nan, np.float16)
    t0 = time.time()
    for i, t in enumerate(t_list):
        tt = np.full(len(r), t)
        hist = F.history(ds, tt, r, c)
        seq, stat = F.lstm_inputs(ds, hist, tt, r, c)
        seq, stat = torch.from_numpy(seq), torch.from_numpy(stat)
        dev = next(model.parameters()).device
        d = torch.cat([model(seq[j:j + bs].to(dev), stat[j:j + bs].to(dev)).cpu()
                       for j in range(0, len(r), bs)]).numpy()
        out[i][:, r, c] = (d * ds.dscale[None]).T.astype(np.float16)
        if verbose and (i + 1) % 10 == 0:
            print(f"    predicted {i + 1}/{len(t_list)} days ({time.time() - t0:.0f}s)", flush=True)
    return out


# ================================================================== gridded models
def _base_static(ds):
    if not hasattr(ds, "_base_static"):
        ds._base_static = np.concatenate([ds.static, ds.land[None].astype(np.float32)], 0)
    return ds._base_static


def _static_stack(ds, t, sl=(slice(None), slice(None))):
    """Static channels + land mask. Day of year is deliberately excluded
    (Nov to Dec never occurs in the training months)."""
    return _base_static(ds)[:, sl[0], sl[1]]


def _patch(ds, t, r0, c0, P, region, target="persistence"):
    """One crop. y = scaled target (change minus the reference change);
    yp = scaled observed change (persistence error), used for skill."""
    sl = (slice(r0, r0 + P), slice(c0, c0 + P))
    hist = ds.zn(ds.x[t - ds.L + 1:t + 1, sl[0], sl[1]])
    st = _static_stack(ds, t, sl)
    x0 = ds.x[t, sl[0], sl[1]]
    yp = np.stack([(ds.ssm[t + h, sl[0], sl[1]] - x0) / s for h, s in zip(ds.horizons, ds.dscale)])
    if target == "damped":
        ref = np.stack([_damped_change(ds, x0, sl, h) / s for h, s in zip(ds.horizons, ds.dscale)])
        y = yp - ref
    else:
        y = yp
    m = np.isfinite(yp).all(0) & region[sl]
    return hist, st, np.nan_to_num(y).astype(np.float32), m, np.nan_to_num(yp).astype(np.float32)


def _origins(ds, region, P, stride=16, min_frac=0.25):
    out = []
    for r0 in range(0, ds.H - P + 1, stride):
        for c0 in range(0, ds.W - P + 1, stride):
            if region[r0:r0 + P, c0:c0 + P].mean() >= min_frac:
                out.append((r0, c0))
    return np.array(out)


def _batch(ds, items, P, region, target="persistence", with_yp=False):
    hs, ss, ys, ms, yps = zip(*[_patch(ds, t, r0, c0, P, region, target) for t, r0, c0 in items])
    out = (torch.from_numpy(np.stack(hs)), torch.from_numpy(np.stack(ss)),
           torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(ms))[:, None])
    return out + (torch.from_numpy(np.stack(yps)),) if with_yp else out


def _gridded_epoch(model, opt, ds, items, P, region, batch, target="persistence"):
    model.train()
    dev = next(model.parameters()).device
    tl, nb = 0.0, 0
    for i in range(0, len(items), batch):
        hx, st, y, m = (a.to(dev) for a in _batch(ds, items[i:i + batch], P, region, target))
        loss = masked_mse(model(hx, st), y, m.expand_as(y))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tl += loss.item()
        nb += 1
    return tl / max(nb, 1)


def train_gridded(kind, ds, run_dir, **overrides):
    cfg = {**DEFAULTS[kind], **overrides}
    set_seed()
    threads = setup_threads()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    P = cfg["patch"]
    region = ds.regions["seen"]
    org = _origins(ds, region, P)
    rng = np.random.default_rng(C.SEED)

    def draw(t_pool, n):
        k = rng.integers(0, len(org), n)
        jit = rng.integers(-8, 9, size=(n, 2))
        rc = np.clip(org[k] + jit, 0, [ds.H - P, ds.W - P])
        return list(zip(rng.choice(t_pool, n), rc[:, 0], rc[:, 1]))

    val_items = draw(ds.t_val, cfg["n_val"])
    dev = get_device()
    model = build(kind, ds.L, len(ds.horizons)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    print(f"{kind}: {n_params(model):,} parameters | {len(org)} crop origins | "
          f"{cfg['samples_per_epoch']} crops/epoch | device {device_info()}")

    best, wait, hist = np.inf, 0, []
    for ep in range(1, cfg["max_epochs"] + 1):
        t0 = time.time()
        lr = opt.param_groups[0]["lr"]
        tl = _gridded_epoch(model, opt, ds, draw(ds.t_train, cfg["samples_per_epoch"]), P, region,
                            cfg["batch"], cfg["target"])
        vl = _eval_gridded(model, ds, val_items, P, region, cfg["batch"], cfg["target"])
        sched.step(vl["loss"])
        row = {"epoch": ep, "train_loss": tl, "val_loss": vl["loss"],
               **{f"val_skill_h{h}": s for h, s in zip(ds.horizons, vl["skill"])},
               "lr": lr, "seconds": time.time() - t0}
        hist.append(row)
        flag = ""
        if vl["loss"] < best - 1e-5:
            best, wait, flag = vl["loss"], 0, "  *"
            torch.save(model.state_dict(), run_dir / "model_selection.pt")
        else:
            wait += 1
        _print_epoch(ep, tl, vl, ds.horizons, row["seconds"], flag)
        if wait >= cfg["patience"]:
            print(f"  early stop at epoch {ep}")
            break
    hist = pd.DataFrame(hist)
    hist.to_csv(run_dir / "history.csv", index=False)
    best_ep = int(hist.loc[hist.val_loss.idxmin(), "epoch"])
    model.load_state_dict(torch.load(run_dir / "model_selection.pt", map_location=dev))

    if cfg["refit"]:
        print(f"Refit on Jan to Oct for {best_ep} epochs")
        set_seed()
        model = build(kind, ds.L, len(ds.horizons)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        for ep, lr in enumerate(hist.lr.values[:best_ep], 1):
            for g in opt.param_groups:
                g["lr"] = lr
            t0 = time.time()
            tl = _gridded_epoch(model, opt, ds, draw(ds.t_trainval, cfg["samples_per_epoch"]), P, region,
                                cfg["batch"], cfg["target"])
            print(f"  refit epoch {ep:2d}/{best_ep} train {tl:.4f} ({time.time() - t0:.0f}s)", flush=True)
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "config.json").write_text(json.dumps({"model": kind, **cfg, "best_epoch": best_ep,
                                                     "params": n_params(model)}, indent=1))
    model.ssd_target = cfg["target"]
    model.eval()
    return model, hist


@torch.no_grad()
def _eval_gridded(model, ds, items, P, region, bs, target="persistence"):
    """Loss in target units; skill always measured against persistence."""
    model.eval()
    dev = next(model.parameters()).device
    se = np.zeros(len(ds.horizons))
    sp = np.zeros(len(ds.horizons))
    n = 0.0
    for i in range(0, len(items), bs):
        hx, st, y, m, yp = _batch(ds, items[i:i + bs], P, region, target, with_yp=True)
        p = model(hx.to(dev), st.to(dev)).cpu()
        mm = m.float()
        se += (((p - y) ** 2) * mm).sum((0, 2, 3)).numpy()
        sp += ((yp ** 2) * mm).sum((0, 2, 3)).numpy()
        n += float(mm.sum())
    mse = se / max(n, 1)
    return {"loss": float(mse.mean()), "skill": (1 - se / np.maximum(sp, 1e-12)).tolist()}


@torch.no_grad()
def predict_grid_gridded(model, ds, t_list, verbose=True, target=None):
    """Fully convolutional inference on the whole CONUS grid, one issue day at a time.
    Returns the forecast change (n, n_h, H, W) float16."""
    model.eval()
    if target is None:
        target = getattr(model, "ssd_target", "persistence")
    H, W = ds.H, ds.W
    ph, pw = (-H) % 8, (-W) % 8
    out = np.full((len(t_list), len(ds.horizons), H, W), np.nan, np.float16)
    t0 = time.time()
    for i, t in enumerate(t_list):
        hx = torch.from_numpy(ds.zn(ds.x[t - ds.L + 1:t + 1]))[None]
        st = torch.from_numpy(_static_stack(ds, t))[None]
        hx = Fn.pad(hx, (0, pw, 0, ph))
        st = Fn.pad(st, (0, pw, 0, ph))
        dev = next(model.parameters()).device
        try:
            d = model(hx.to(dev), st.to(dev))[0, :, :H, :W].cpu().numpy()
        except torch.cuda.OutOfMemoryError:      # whole-grid pass too large for the GPU
            torch.cuda.empty_cache()
            d = model.cpu()(hx, st)[0, :, :H, :W].numpy()
            model.to(dev)
        delta = d * ds.dscale[:, None, None]
        if target == "damped":
            full = (slice(None), slice(None))
            delta = delta + np.stack([_damped_change(ds, ds.x[t], full, h) for h in ds.horizons])
        delta[:, ~ds.land] = np.nan
        out[i] = delta.astype(np.float16)
        if verbose and (i + 1) % 10 == 0:
            print(f"    predicted {i + 1}/{len(t_list)} days ({time.time() - t0:.0f}s)", flush=True)
    return out


def example_inputs(kind, ds, patch=64):
    """Small dummy batch with the exact input shapes each model expects."""
    import torch as _t
    if kind == "lstm":
        return [_t.zeros(2, ds.L, 2), _t.zeros(2, ds.static.shape[0])]
    return [_t.zeros(1, ds.L, patch, patch), _t.zeros(1, ds.static.shape[0] + 1, patch, patch)]


def describe(kind, model, ds):
    from .models import summary
    titles = {"lstm": "PixelLSTM: one 4 km cell, 21 daily steps of (level, change), plus 6 static features",
              "cnn": "UNetCNN: 21 daily maps as channels plus 7 static maps (example 64 x 64 crop)",
              "convlstm": "ConvLSTMNet: sequence of 21 daily maps, 7 static maps (example 64 x 64 crop)"}
    return summary(model, example_inputs(kind, ds), titles[kind])


def load_model(kind, ds, run_dir):
    dev = get_device()
    m = build(kind, ds.L, len(ds.horizons))
    m.load_state_dict(torch.load(Path(run_dir) / "model.pt", map_location="cpu"))
    cfg_fp = Path(run_dir) / "config.json"
    m.ssd_target = json.loads(cfg_fp.read_text()).get("target", "persistence") if cfg_fp.exists() else "persistence"
    m.to(dev).eval()
    return m
