"""Method Y: inclusion-exclusion coverage of single-agent hits (descriptive)."""

from __future__ import annotations

from itertools import combinations
import pandas as pd
from .data import canon


def coverage_inclusion_exclusion(hits: pd.DataFrame) -> dict[str, float]:
    if hits.isna().any().any():
        raise ValueError("hits contains NaN/NA; resolve missing values before coverage.")
    arr = hits.to_numpy(dtype=bool)
    n, k = arr.shape
    if n == 0 or k < 2:
        raise ValueError("Need >= 1 line and >= 2 drugs.")
    ie = sum((1.0 if r % 2 else -1.0) * float(arr[:, list(idx)].all(axis=1).mean())
             for r in range(1, k + 1) for idx in combinations(range(k), r))
    direct = float(arr.any(axis=1).mean())
    singles = arr.mean(axis=0)
    overlaps = [float(arr[:, [i, j]].all(axis=1).mean() / min(singles[i], singles[j]))
                if min(singles[i], singles[j]) > 0 else 0.0 for i, j in combinations(range(k), 2)]
    return {"n_lines": n, "union_ie": ie, "union_direct": direct, "best_single": float(singles.max()),
            "lift_over_best_single": ie - float(singles.max()), "max_pairwise_overlap": max(overlaps)}


def run_method_y(gr_df: pd.DataFrame, drugs: list[str], cutoff: float) -> dict | None:
    """DESCRIPTIVE coverage over measured single-agent GRmax hits (IE equals the direct union by identity;
    single-agent GR is not combination efficacy)."""
    avail: dict[str, str] = {}
    for d in gr_df["Drug Name"].unique():
        c = canon(d)
        if c in avail and avail[c] != d:
            raise ValueError(
                f"Drug name collision after canon(): {avail[c]!r} and {d!r} both map to {c!r}."
            )
        avail[c] = d

    present = list(dict.fromkeys(avail[canon(d)] for d in drugs if canon(d) in avail))

    missing = [d for d in drugs if canon(d) not in avail]
    if missing:
        print(f"[WARN] Method Y: drugs not found in data: {missing}")
    if len(present) < 2:
        print("[Method Y] fewer than 2 drugs available; skipped.")
        return None

    sub = gr_df[gr_df["Drug Name"].isin(present)].dropna(subset=["GRmax"]).copy()
    sub["hit"] = sub["GRmax"] <= cutoff

    wide = sub.groupby(["line_key", "Drug Name"])["hit"].max().unstack().reindex(columns=present).dropna()
    if wide.empty:
        print("[Method Y] no cell line measured for all requested drugs; skipped.")
        return None
    res = coverage_inclusion_exclusion(wide.astype(bool))

    if abs(res["union_ie"] - res["union_direct"]) > 1e-9:
        raise AssertionError(
            f"inclusion-exclusion union {res['union_ie']} != direct union {res['union_direct']}"
        )

    print(f"\n[Method Y] {len(present)} drugs, {res['n_lines']} lines; single-agent coverage: "
          + ", ".join(f"{d}={wide[d].mean():.0%}" for d in present))
    print(f"  union={res['union_ie']:.1%}, best single={res['best_single']:.1%}, "
          f"lift={res['lift_over_best_single']:+.1%}, max pairwise overlap={res['max_pairwise_overlap']:.0%}")
    return res
