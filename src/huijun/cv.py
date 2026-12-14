"""Repeated stratified CV + permutation test comparing prior / arrest / kill / axes / mut / axes+mut.

Scaling and quantile label cutoffs are fitted inside training folds only; no class weights are used,
so Brier scores stay meaningful.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline


class AxisZ(BaseEstimator, TransformerMixin):
    """z-scores the raw axes using TRAINING-fold statistics only; adds arrest*kill interaction; passes mutation flags."""

    def __init__(self, axes=(), interaction=False, mut=()):
        self.axes, self.interaction, self.mut = axes, interaction, mut

    def fit(self, X, y=None):
        if self.axes:
            sub = X[list(self.axes)].astype(float)
            sd = sub.std(ddof=1).to_numpy()
            self.mu_ = sub.mean().to_numpy()
            self.sd_ = np.where(sd > 1e-8, sd, 1.0)
        return self

    def transform(self, X):
        parts = []
        if self.axes:
            z = (X[list(self.axes)].astype(float).to_numpy() - self.mu_) / self.sd_
            parts.append(z)
            if self.interaction and z.shape[1] == 2:
                parts.append((z[:, 0] * z[:, 1])[:, None])
        if self.mut:
            parts.append(X[list(self.mut)].astype(float).to_numpy())
        return np.hstack(parts)


def make_specs(mut_cols: list[str]) -> dict[str, dict | None]:
    specs: dict[str, dict | None] = {
        "prior": None,
        "arrest": dict(axes=("raw_arrest",)),
        "kill": dict(axes=("raw_kill",)),
        "axes": dict(axes=("raw_arrest", "raw_kill"), interaction=True),
    }
    if mut_cols:
        specs["mut"] = dict(mut=tuple(mut_cols))
        specs["axes+mut"] = dict(axes=("raw_arrest", "raw_kill"), interaction=True, mut=tuple(mut_cols))
    return specs


def build_model(spec: dict | None):
    if spec is None:
        return DummyClassifier(strategy="prior")
    # No class_weight: probabilities stay calibrated, so Brier is meaningful.
    return Pipeline([("f", AxisZ(**spec)), ("lr", LogisticRegression(alpha=1/1.0, max_iter=1000))])


def label_cutoff(gr_train: np.ndarray, mode: str, cutoff: float, q: float) -> float:
    """'abs': fixed exogenous cutoff. 'quantile': cutoff taken from the TRAINING fold only."""
    return cutoff if mode == "abs" else float(np.quantile(gr_train, q))


def choose_mode(gr: np.ndarray, mode: str, cutoff: float, min_class: int = 5) -> str:
    if mode != "auto":
        return mode
    n_pos = int((gr <= cutoff).sum())
    return "abs" if min(n_pos, len(gr) - n_pos) >= min_class else "quantile"


def cv_scores(X: pd.DataFrame, gr: np.ndarray, specs: dict, mode: str, cutoff: float, q: float,
              n_splits: int, repeats: int, seed: int) -> dict[str, dict[str, float]]:
    """Repeated stratified CV. Per repeat, out-of-fold predictions are pooled; metrics are averaged over repeats.
    The fold split is stratified on the global label (assignment only); the label cutoff used for
    training/testing is always computed from the training fold.
    NOTE: pooled out-of-fold AUC is biased BELOW 0.5 for null models (the training-fold prevalence moves against
    the held-out fold); the permutation null carries the same bias, so judge models by perm_p / perm_q."""
    y_glob = gr <= label_cutoff(gr, mode, cutoff, q)
    aucs = {m: [] for m in specs}
    briers = {m: [] for m in specs}
    for rep in range(repeats):
        ys: list[np.ndarray] = []
        ps = {m: [] for m in specs}
        for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed + rep).split(X, y_glob):
            thr = label_cutoff(gr[tr], mode, cutoff, q)
            ytr, yte = gr[tr] <= thr, gr[te] <= thr
            ys.append(yte)
            for name, spec in specs.items():
                if ytr.all() or (~ytr).all():  # degenerate training fold: fall back to prevalence
                    ps[name].append(np.full(len(te), ytr.mean()))
                    continue
                mdl = build_model(spec).fit(X.iloc[tr], ytr)
                ps[name].append(mdl.predict_proba(X.iloc[te])[:, 1])
        y = np.concatenate(ys)
        for name in specs:
            p = np.concatenate(ps[name])
            aucs[name].append(roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan)
            briers[name].append(brier_score_loss(y, p))
    return {m: {"auc": float(np.nanmean(aucs[m])), "auc_sd_repeats": float(np.nanstd(aucs[m])),
                "brier": float(np.mean(briers[m]))} for m in specs}


def bh_adjust(p) -> np.ndarray:
    """Benjamini-Hochberg q-values; NaNs are ignored and stay NaN."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    if pv.size == 0:
        return out
    order = np.argsort(pv)
    q = np.minimum.accumulate((pv[order] * pv.size / np.arange(1, pv.size + 1))[::-1])[::-1]
    res = np.empty(pv.size)
    res[order] = np.minimum(q, 1.0)
    out[ok] = res
    return out


def best_baseline_auc(res: dict) -> float:
    return max(res[m]["auc"] for m in ("arrest", "kill", "mut") if m in res)


def evaluate_drug(X: pd.DataFrame, gr: np.ndarray, specs: dict, mode: str, cutoff: float, q: float,
                  n_splits_max: int, repeats: int, n_perm: int, seed: int) -> tuple[pd.DataFrame, dict]:
    mode = choose_mode(gr, mode, cutoff)
    y_glob = gr <= label_cutoff(gr, mode, cutoff, q)
    n_pos, n_neg = int(y_glob.sum()), int((~y_glob).sum())
    n_splits = min(n_splits_max, n_pos, n_neg)
    info = {"label_mode": mode, "n": len(gr), "n_pos": n_pos, "n_splits": n_splits}
    if n_splits < 3:
        info["status"] = f"insufficient: {n_pos} positive / {n_neg} negative (need >= 3 each)"
        return pd.DataFrame(), info

    obs = cv_scores(X, gr, specs, mode, cutoff, q, n_splits, repeats, seed)
    rng = np.random.default_rng(seed)
    null = {m: [] for m in specs}
    null_delta = []
    for _ in range(n_perm):
        perm = cv_scores(X, rng.permutation(gr), specs, mode, cutoff, q, n_splits, repeats, seed)
        for m in specs:
            null[m].append(perm[m]["auc"])
        if "axes+mut" in specs:
            null_delta.append(perm["axes+mut"]["auc"] - best_baseline_auc(perm))
    rows = []
    for m in specs:
        v = np.array(null[m]) if n_perm else np.array([np.nan])
        p = (1 + np.sum(v >= obs[m]["auc"])) / (len(v) + 1) if n_perm and m != "prior" else np.nan
        rows.append({"model": m, **obs[m], "null_auc_mean": float(v.mean()) if n_perm else np.nan, "perm_p": p})
    if "axes+mut" in specs:
        d_obs = obs["axes+mut"]["auc"] - best_baseline_auc(obs)
        d_p = (1 + np.sum(np.array(null_delta) >= d_obs)) / (len(null_delta) + 1) if n_perm else np.nan
        info["delta_auc_axesmut_vs_best_baseline"] = float(d_obs)
        info["delta_perm_p"] = float(d_p)
    info["status"] = "ok"
    return pd.DataFrame(rows), info
