"""Method X: frozen 2-D (arrest x kill) logistic scorecard.

Scaler, model and thresholds are all fitted on the calibration split only, then frozen. The kill label is the
exogenous absolute rule GRmax <= kill_cutoff.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from .data import canon


class InsufficientDataError(ValueError):
    """Calibration data too small/degenerate to fit a defensible scorecard."""


@dataclass(frozen=True)
class AxisScaler:
    """Mean/std of the raw axes, taken from the CALIBRATION split only."""
    arrest_mean: float
    arrest_std: float
    kill_mean: float
    kill_std: float

    @classmethod
    def fit(cls, cal: pd.DataFrame) -> "AxisScaler":
        def ms(c):
            x = cal[c].to_numpy(float)
            sd = float(np.std(x, ddof=1))
            return float(x.mean()), (sd if sd > 1e-8 else 1.0)
        (am, asd), (km, ksd) = ms("raw_arrest"), ms("raw_kill")
        return cls(am, asd, km, ksd)

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return ((df["raw_arrest"].to_numpy(float) - self.arrest_mean) / self.arrest_std,
                (df["raw_kill"].to_numpy(float) - self.kill_mean) / self.kill_std)


@dataclass(frozen=True)
class FrozenScorecard:
    """Method X: 2-D (arrest x kill) logistic scorecard. Scaler, model and thresholds are all fitted on the
    calibration split and never touched again."""
    model: LogisticRegression
    scaler: AxisScaler
    kill_cutoff: float
    prob_threshold: float
    naive_threshold: float
    provenance: dict = field(default_factory=dict)

    def _features(self, df: pd.DataFrame) -> np.ndarray:
        za, zk = self.scaler.transform(df)
        return np.column_stack([za, zk, za * zk])

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["z_arrest"], out["z_kill"] = self.scaler.transform(out)
        out["naive_hit"] = out["naive_global_shift"].to_numpy(float) >= self.naive_threshold
        out["implied_kill_prob"] = self.model.predict_proba(self._features(out))[:, 1]
        out["scorecard_kill_hit"] = out["implied_kill_prob"] >= self.prob_threshold
        out["naive_unconfirmed"] = out["naive_hit"] & ~out["scorecard_kill_hit"]
        return out

    def evaluate(self, df: pd.DataFrame, gr_col: str = "GRmax") -> tuple[pd.DataFrame, dict[str, float]]:
        sc = self.predict(df)
        y = (sc[gr_col].to_numpy(float) <= self.kill_cutoff).astype(int)
        p = sc["implied_kill_prob"].to_numpy(float)
        neg, pos = y == 0, y == 1
        sc["true_kill"] = y.astype(bool)
        # "naive says hit, scorecard does not confirm" splits into a corrected false positive and a missed kill
        sc["rescued_false_positive"] = sc["naive_unconfirmed"] & neg
        sc["missed_kill"] = sc["naive_unconfirmed"] & pos

        def rate(col, mask):
            return float(sc.loc[mask, col].mean()) if mask.any() else float("nan")

        prior = float(self.provenance.get("cal_prevalence", np.nan))
        b = float(brier_score_loss(y, p))
        b0 = float(brier_score_loss(y, np.full(len(y), prior))) if np.isfinite(prior) else float("nan")
        return sc, {
            "n_test": float(len(sc)), "n_test_kill": float(pos.sum()),
            "roc_auc": float(roc_auc_score(y, p)) if 0 < pos.sum() < len(y) else float("nan"),
            "brier": b, "brier_prior": b0, "brier_skill": (1 - b / b0) if b0 and np.isfinite(b0) else float("nan"),
            "naive_fpr": rate("naive_hit", neg), "scorecard_fpr": rate("scorecard_kill_hit", neg),
            "naive_tpr": rate("naive_hit", pos), "scorecard_tpr": rate("scorecard_kill_hit", pos),
            "rescued_false_positives": float(sc["rescued_false_positive"].sum()),
            "missed_kills_vs_naive": float(sc["missed_kill"].sum()),
        }


def fit_method_x(cal: pd.DataFrame, gr_col: str = "GRmax", kill_cutoff: float = -0.10, prob_threshold: float = 0.65,
                 naive_quantile: float = 0.75, c_value: float = 1.0, min_rows: int = 12, min_per_class: int = 4,
                 allow_small: bool = False) -> FrozenScorecard:
    """Fit ONLY on calibration rows. The kill label is the exogenous absolute rule GRmax <= kill_cutoff.
    naive_threshold = `naive_quantile` of calibration naive_global_shift (no hand-set scale)."""
    need = {"raw_arrest", "raw_kill", "naive_global_shift", gr_col}
    if need - set(cal.columns):
        raise ValueError(f"cal is missing columns: {sorted(need - set(cal.columns))}")
    cal = cal.dropna(subset=list(need))
    y = (cal[gr_col].to_numpy(float) <= kill_cutoff).astype(int)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if min(n_pos, n_neg) == 0:
        raise InsufficientDataError(f"Calibration has a single class (kill={n_pos}, non-kill={n_neg}) at cutoff {kill_cutoff}.")
    if not allow_small and (len(cal) < min_rows or min(n_pos, n_neg) < min_per_class):
        raise InsufficientDataError(f"Calibration too small: {len(cal)} rows, kill={n_pos}/non-kill={n_neg} "
                                    f"(need >= {min_rows} rows and >= {min_per_class} per class).")
    scaler = AxisScaler.fit(cal)
    za, zk = scaler.transform(cal)
    clf = LogisticRegression(alpha=1/c_value, max_iter=1000, random_state=42).fit(np.column_stack([za, zk, za * zk]), y)
    naive_thr = float(np.quantile(cal["naive_global_shift"].to_numpy(float), naive_quantile))
    return FrozenScorecard(clf, scaler, kill_cutoff, prob_threshold, naive_thr, {
        "n_cal": int(len(cal)), "n_cal_kill": n_pos, "cal_prevalence": n_pos / len(cal),
        "kill_cutoff": kill_cutoff, "prob_threshold": prob_threshold, "prob_threshold_source": "user_chosen",
        "naive_threshold_source": f"cal_quantile_{naive_quantile}", "allow_small": allow_small})


def split_cal_test(df: pd.DataFrame, gr_col: str, kill_cutoff: float, cal_fraction: float, seed: int):
    """One row per cell line per drug, so a row split is a cell-line split. Stratified on the label (assignment only)."""
    y = (df[gr_col].to_numpy(float) <= kill_cutoff).astype(int)
    strat = y if min(y.sum(), len(y) - y.sum()) >= 2 else None
    return train_test_split(df, train_size=cal_fraction, stratify=strat, random_state=seed)


def run_method_x(df: pd.DataFrame, drug: str, kill_cutoff: float, prob_threshold: float, naive_quantile: float,
                 cal_fraction: float, seed: int, repeats: int, out_dir: Path, gr_col: str = "GRmax") -> dict | None:
    """Method X on one drug: a primary seeded cal/test run (per-line table) + a repeated-split stability summary."""
    df = df.dropna(subset=["raw_arrest", "raw_kill", "naive_global_shift", gr_col]).reset_index(drop=True)
    print(f"\n=== Method X: {drug} | {len(df)} lines | kill = {gr_col} <= {kill_cutoff} "
          f"({int((df[gr_col] <= kill_cutoff).sum())} kill) ===")
    try:
        cal, test = split_cal_test(df, gr_col, kill_cutoff, cal_fraction, seed)
        card = fit_method_x(cal, gr_col, kill_cutoff, prob_threshold, naive_quantile)
    except InsufficientDataError as exc:
        print(f"  [SKIP] {exc}\n  Method X needs an absolute kill label; for cytostatic drugs use the CV analysis (relative labels).")
        return None
    scored, m = card.evaluate(test, gr_col)
    scored["data_source"], scored["gr_source"] = "ccle_baseline_expression", "HMS_LINCS_GRmax"
    scored.insert(0, "drug", drug)
    show = ["line_key", gr_col, "z_arrest", "z_kill", "implied_kill_prob", "naive_hit", "scorecard_kill_hit", "true_kill"]
    print(f"  frozen on {card.provenance['n_cal']} cal lines ({card.provenance['n_cal_kill']} kill); "
          f"naive_threshold={card.naive_threshold:.3f}, prob_threshold={card.prob_threshold}")
    print(scored.sort_values("implied_kill_prob", ascending=False)[show].round(3).to_string(index=False))
    print("  test metrics: " + ", ".join(f"{k}={v:.3f}" for k, v in m.items() if np.isfinite(v)))
    out_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out_dir / f"method_x_test_{canon(drug)}.csv", index=False)

    reps = []
    for r in range(repeats):
        try:
            c, t = split_cal_test(df, gr_col, kill_cutoff, cal_fraction, seed + 1000 + r)
            reps.append(fit_method_x(c, gr_col, kill_cutoff, prob_threshold, naive_quantile).evaluate(t, gr_col)[1])
        except InsufficientDataError:
            continue
    summary = {"drug": drug, "n_repeats_used": len(reps), "primary": m}
    if reps:
        R = pd.DataFrame(reps)
        keep = ["roc_auc", "brier", "brier_skill", "naive_fpr", "scorecard_fpr", "naive_tpr", "scorecard_tpr"]
        q = R[keep].quantile([0.25, 0.5, 0.75]).T
        q.columns = ["q25", "median", "q75"]
        print(f"  repeated random cal/test splits (n={len(reps)}; split-to-split spread, NOT a generalisation CI):")
        print(q.round(3).to_string())
        summary["repeated"] = q.round(4).to_dict()
        q.reset_index(names="metric").assign(drug=drug).to_csv(out_dir / f"method_x_repeats_{canon(drug)}.csv", index=False)
    return summary
