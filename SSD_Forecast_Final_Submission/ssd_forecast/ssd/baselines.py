"""Reference forecasts.

persistence         x(t+h) = x(t)
damped persistence  x(t+h) = mu + phi^h (x(t) - mu), phi and mu per pixel from training months
gradient boosting   HistGradientBoostingRegressor on engineered pixel features (one model per horizon)
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from . import config as C
from . import features as F
from .data import fit_ar1


# Every predict_* function returns the forecast CHANGE from the issue state,
# shape (n_issue_days, n_horizons, H, W), float16, NaN off land. Storing the
# change keeps float16 rounding away from the 0.10 wilting threshold;
# evaluate.to_level() adds the issue state back in float32.

def predict_persistence(ds, t_list):
    out = np.zeros((len(t_list), len(ds.horizons), ds.H, ds.W), np.float16)
    out[:, :, ~ds.land] = np.nan
    return out


def predict_damped(ds, t_list):
    """mu and phi fitted on the same days the final learned models are refit on
    (ds.trainval_mask: Jan to Oct for the main split)."""
    mu, phi = fit_ar1(ds.ssm, ds.trainval_mask)
    mu = np.where(np.isfinite(mu), mu, ds.mu)
    x0 = ds.x[np.asarray(t_list)]
    out = np.stack([(phi ** h - 1.0) * (x0 - mu) for h in ds.horizons], axis=1)
    out[:, :, ~ds.land] = np.nan
    return out.astype(np.float16)


class GBForecaster:
    """One HistGradientBoostingRegressor per lead time.

    The number of trees is chosen on the validation months (Sep to Oct) by
    growing the ensemble in steps; the final model is then refit with that
    number of trees on Jan to Oct. The test months are never seen."""

    def __init__(self, max_iter=800, step=25, learning_rate=0.05, max_leaf_nodes=31,
                 min_samples_leaf=500, l2_regularization=1.0, seed=C.SEED):
        self.base = dict(learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
                         min_samples_leaf=min_samples_leaf, l2_regularization=l2_regularization,
                         early_stopping=False, random_state=seed)
        self.max_iter, self.step, self.seed = max_iter, step, seed
        self.params = {**self.base, "max_iter": max_iter, "step": step}
        self.models = []

    def _data(self, ds, t_pool, n, rng):
        t, r, c = F.sample_pixels(ds, t_pool, ds.regions["seen"], n, rng)
        return F.tabular(ds, F.history(ds, t, r, c), t, r, c), F.targets(ds, t, r, c, scaled=False)

    def fit(self, ds, n_train=400_000, n_val=80_000, refit=True, verbose=True):
        rng = np.random.default_rng(self.seed)
        X, Y = self._data(ds, ds.t_train, n_train, rng)
        Xv, Yv = self._data(ds, ds.t_val, n_val, rng)
        if refit:
            Xf, Yf = self._data(ds, ds.t_trainval, n_train, rng)
        self.horizons = tuple(ds.horizons)
        self.models, self.log = [], []
        for j, h in enumerate(ds.horizons):
            t0 = time.time()
            m = HistGradientBoostingRegressor(max_iter=self.step, warm_start=True, **self.base)
            rmse_p = float(np.sqrt(np.mean(Yv[:, j] ** 2)))
            best, best_it, wait, curve = np.inf, self.step, 0, []
            for it in range(self.step, self.max_iter + 1, self.step):
                m.set_params(max_iter=it)
                m.fit(X, Y[:, j])
                rmse = float(np.sqrt(np.mean((m.predict(Xv) - Yv[:, j]) ** 2)))
                curve.append((it, rmse))
                if rmse < best - 1e-6:
                    best, best_it, wait = rmse, it, 0
                else:
                    wait += 1
                    if wait >= 4:
                        break
            if refit:
                m = HistGradientBoostingRegressor(max_iter=best_it, **self.base).fit(Xf, Yf[:, j])
            self.models.append(m)
            self.log.append({"horizon": h, "trees": best_it, "val_rmse": best,
                             "val_rmse_persistence": rmse_p, "val_skill": 1 - best ** 2 / rmse_p ** 2,
                             "refit_on_jan_to_oct": refit, "curve": curve,
                             "seconds": round(time.time() - t0, 1)})
            if verbose:
                print(f"  h={h}: {best_it} trees, val RMSE {best:.4f} vs persistence {rmse_p:.4f} "
                      f"(skill {1 - best ** 2 / rmse_p ** 2:+.3f}, {time.time() - t0:.0f}s)", flush=True)
        self._val = (Xv, Yv)
        return self

    def importance(self, n=30_000, repeats=3):
        Xv, Yv = self._val
        Xs, Ys = Xv[:n], Yv[:n]
        rows = []
        for j, m in enumerate(self.models):
            pi = permutation_importance(m, Xs, Ys[:, j], n_repeats=repeats,
                                        random_state=self.seed, scoring="neg_root_mean_squared_error")
            for name, mean, std in zip(F.TAB_NAMES, pi.importances_mean, pi.importances_std):
                rows.append({"horizon": self.horizons[j], "feature": name,
                             "importance": mean, "std": std})
        return pd.DataFrame(rows)

    def predict_grid(self, ds, t_list, verbose=True):
        r, c = F.land_pixels(ds)
        out = np.full((len(t_list), len(ds.horizons), ds.H, ds.W), np.nan, np.float16)
        t0 = time.time()
        for i, t in enumerate(t_list):
            tt = np.full(len(r), t)
            hist = F.history(ds, tt, r, c)
            X = F.tabular(ds, hist, tt, r, c)
            for j, m in enumerate(self.models):
                out[i, j, r, c] = m.predict(X).astype(np.float16)
            if verbose and (i + 1) % 10 == 0:
                print(f"    predicted {i + 1}/{len(t_list)} days ({time.time() - t0:.0f}s)", flush=True)
        return out

    @classmethod
    def load(cls, path):
        path = Path(path)
        cfgd = json.loads((path / "config.json").read_text())
        obj = cls()
        obj.models = joblib.load(path / "gb_models.joblib")
        obj.log = cfgd.get("log", [])
        obj.params = cfgd.get("params", obj.params)
        obj.horizons = tuple(g["horizon"] for g in obj.log) or C.HORIZONS
        return obj

    def summary(self):
        lines = ["Gradient boosting (scikit-learn HistGradientBoostingRegressor), one model per lead time",
                 "-" * 78,
                 f"{'Lead':<6}{'Trees':>7}{'Leaves':>9}{'Max leaves/tree':>17}{'Learning rate':>15}{'Min leaf':>10}  Val skill",
                 "-" * 78]
        for h, m, g in zip(self.horizons, self.models, self.log or [{}] * len(self.models)):
            try:
                leaves = int(sum(p[0].nodes["is_leaf"].sum() for p in m._predictors))
            except Exception:
                leaves = -1
            sk = g.get("val_skill")
            lines.append(f"{str(h) + ' d':<6}{m.n_iter_:>7}{leaves:>9,}{m.max_leaf_nodes:>17}{m.learning_rate:>15}"
                         f"{m.min_samples_leaf:>10}  {'' if sk is None else f'{sk:+.3f}'}")
        lines += ["-" * 78, f"Inputs: {len(F.TAB_NAMES)} engineered features per cell:"]
        for k in range(0, len(F.TAB_NAMES), 7):
            lines.append("  " + ", ".join(F.TAB_NAMES[k:k + 7]))
        lines.append("Output: change in SSM (m3/m3) from the issue day")
        return "\n".join(lines)

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models, Path(path) / "gb_models.joblib")
        (Path(path) / "config.json").write_text(json.dumps({"params": self.params, "log": self.log}, indent=1))
