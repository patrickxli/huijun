"""Method X: frozen 2-D (arrest x kill) logistic scorecard.

Scaler, model and thresholds are all fitted on the calibration split only, then frozen. The kill label is the
exogenous absolute rule GRmax <= kill_cutoff.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from .data import canon


def calibration_diagnostics(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Descriptive calibration diagnostics; small-n caveats apply.

    ece is the bin-weighted mean |mean(y) - mean(p)|; n_bins_used counts non-empty bins.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.size == 0:
        return {"ece": float("nan"), "n_bins_used": 0.0}
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    used = 0
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        used += 1
        ece += abs(y_true[mask].mean() - y_prob[mask].mean()) * mask.mean()
    return {"ece": float(ece), "n_bins_used": float(used)}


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


def _freeze(obj: Any) -> Any:
    """Recursively convert dict/list into read-only mapping/tuple."""
    if isinstance(obj, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    return obj


@dataclass(frozen=True)
class FrozenScorecard:
    """Method X: 2-D (arrest x kill) logistic scorecard. Scaler, model and thresholds are all fitted on the
    calibration split and never touched again. `provenance` is deep-frozen to a read-only mapping."""
    model: LogisticRegression
    scaler: AxisScaler
    kill_cutoff: float
    prob_threshold: float
    naive_threshold: float
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "provenance", _freeze(self.provenance))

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

    def evaluate(self, df: pd.DataFrame, gr_col: str = "GRmax") -> tuple[
        pd.DataFrame, dict[str, float]]:
        """
        Score `df` with the frozen card.

          Calibration quality is summarised by Brier skill and bin-weighted ECE (`ece`,
          `ece_bins_used`); no reliability curve or calibration slope is reported. Small-n caveats
          apply to ECE. Do not treat `brier_skill` or `ece` alone as a full calibration assessment.

          Empty input, missing required columns, or NaN/NA in required columns are rejected rather than
          silently scored as non-kill.
        """
        need = ["raw_arrest", "raw_kill", "naive_global_shift", gr_col]
        if set(need) - set(df.columns):
            raise ValueError(f"df is missing columns: "
                             f"{sorted(set(need) - set(df.columns))}")
        if len(df) == 0:
            raise ValueError(
                "df is empty; cannot evaluate a frozen scorecard on zero rows.")
        if df[need].isna().any().any():
            raise ValueError(
                "df contains NaN/NA in required columns; resolve before evaluate().")

        sc = self.predict(df)
        y = (sc[gr_col].to_numpy(float) <= self.kill_cutoff).astype(int)
        p = sc["implied_kill_prob"].to_numpy(float)
        neg, pos = y == 0, y == 1
        sc["true_kill"] = y.astype(bool)
        sc["rescued_false_positive"] = sc["naive_unconfirmed"].to_numpy() & neg
        sc["missed_kill"] = sc["naive_unconfirmed"].to_numpy() & pos

        def rate(col, mask):
            return float(sc[col].to_numpy()[mask].mean()) if mask.any() else float(
                "nan")

        prior_raw = self.provenance.get("cal_prevalence", np.nan)
        prior = float(prior_raw) if prior_raw is not None else float("nan")
        b = float(brier_score_loss(y, p))
        b0 = float(brier_score_loss(y, np.full(len(y), prior))) if np.isfinite(
            prior) else float("nan")

        diag = calibration_diagnostics(y, p)

        return sc, {
            "n_test": float(len(sc)),
            "n_test_kill": float(pos.sum()),
            "roc_auc": float(roc_auc_score(y, p)) if 0 < pos.sum() < len(y) else float(
                "nan"),
            "brier": b,
            "brier_prior": b0,
            "brier_skill": (1.0 - b / b0) if b0 and np.isfinite(b0) else float("nan"),
            "ece": diag["ece"],
            "ece_bins_used": diag["n_bins_used"],
            "naive_fpr": rate("naive_hit", neg),
            "scorecard_fpr": rate("scorecard_kill_hit", neg),
            "naive_tpr": rate("naive_hit", pos),
            "scorecard_tpr": rate("scorecard_kill_hit", pos),
            "rescued_false_positives": float(sc["rescued_false_positive"].sum()),
            "missed_kills_vs_naive": float(sc["missed_kill"].sum()),
        }

def fit_method_x(cal: pd.DataFrame, gr_col: str = "GRmax", kill_cutoff: float = -0.10, prob_threshold: float = 0.65,
                 naive_quantile: float = 0.75, c_value: float = 1.0, min_rows: int = 12, min_per_class: int = 4,
                 allow_small: bool = False) -> FrozenScorecard:
    """Fit ONLY on calibration rows. The kill label is the exogenous absolute rule GRmax <= kill_cutoff.
    naive_threshold = `naive_quantile` of calibration naive_global_shift (no hand-set scale)."""
    need = ["raw_arrest", "raw_kill", "naive_global_shift", gr_col]
    if set(need) - set(cal.columns):
        raise ValueError(f"cal is missing columns: "
                         f"{sorted(set(need) - set(cal.columns))}")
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
    """Split by line_key so no cell line appears in both cal and test.

    One row per cell line per drug is the expected shape; if line_key repeats,
    the split is performed on unique line_key values and mapped back to rows.
    """
    y = (df[gr_col].to_numpy(float) <= kill_cutoff).astype(int)
    lines = df["line_key"].to_numpy()
    unique_lines = pd.unique(lines)
    if len(unique_lines) < 2:
        raise InsufficientDataError(
            f"Need >= 2 distinct line_key values to split without leakage; got {len(unique_lines)}."
        )

    # per-line label for stratification: any-kill within the line
    line_label = pd.Series(y, index=lines).groupby(level=0).max()
    strat = line_label.to_numpy() if min(line_label.sum(), len(line_label) - line_label.sum()) >= 2 else None

    try:
        cal_lines, test_lines = train_test_split(
            unique_lines, train_size=cal_fraction, stratify=strat, random_state=seed
        )
    except ValueError:
        cal_lines, test_lines = train_test_split(
            unique_lines, train_size=cal_fraction, random_state=seed
        )

    cal_mask = df["line_key"].isin(cal_lines).to_numpy()
    return df.loc[cal_mask].copy(), df.loc[~cal_mask].copy()


def run_method_x(df, drug, kill_cutoff, prob_threshold, naive_quantile,
                 cal_fraction, seed, repeats, out_dir,
                 gr_col: str = "GRmax",
                 data_source: str = "ccle_baseline_expression",
                 gr_source: str = "HMS_LINCS_GRmax") -> dict | None:
    """Method X on one drug: a primary seeded cal/test run (per-line table) + a repeated-split stability summary."""

    need = ["line_key", "raw_arrest", "raw_kill", "naive_global_shift", gr_col]
    if set(need) - set(df.columns):
        raise ValueError(f"df is missing columns: "
                         f"{sorted(set(need) - set(df.columns))}")
    df = df.dropna(subset=list(need)).reset_index(drop=True)

    print(f"\n=== Method X: {drug} | {len(df)} lines | kill = {gr_col} <= {kill_cutoff} "
          f"({int((df[gr_col] <= kill_cutoff).sum())} kill) ===")
    try:
        cal, test = split_cal_test(df, gr_col, kill_cutoff, cal_fraction, seed)
        card = fit_method_x(cal, gr_col, kill_cutoff, prob_threshold, naive_quantile)
    except InsufficientDataError as exc:
        print(f"  [SKIP] {exc}\n  Method X needs an absolute kill label; for cytostatic drugs use the CV analysis (relative labels).")
        return None
    scored, m = card.evaluate(test, gr_col)
    scored["data_source"], scored["gr_source"] = data_source, gr_source

    if "drug" in scored.columns:
        scored = scored.drop(columns=["drug"])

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
