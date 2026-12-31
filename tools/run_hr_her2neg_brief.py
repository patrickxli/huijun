"""HR-positive / HER2- Breast Cancer Perturbation Verification & Coverage Analysis.

Implements a five-step reproducible workflow built on top of `huijun`:
1. Filter HMS LINCS `Screen20269_HeiserDS2.xlsx` to `Clinical Subtype == "HR+"` (14 cell lines).
2. Align DepMap baseline expression axes (E2F/G2M arrest & APOP/P53 kill), somatic mutations
   (`OmicsSomaticMutations.csv`), and optional gene copy number (`OmicsCNGene.csv`).
3. Run Method Y (inclusion-exclusion single-agent coverage and pairwise overlap across HR+ lines).
4. Run Method X (frozen scorecard) and repeated stratified CV with permutation testing and
   Benjamini-Hochberg q-values (`perm_q`) on Everolimus, Temsirolimus, and (Z)-4-Hydroxytamoxifen.
5. Summarize overlapping HR+ cell lines in `Screen20344_DrugSensitivity2.xlsx` for CDK4/6 and PI3K
   inhibitors descriptively without fitting an underpowered scorecard.

Designed to run directly via CLI or inside PyCharm Python Console.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import sys
from typing import Sequence
import math
import numpy as np
import pandas as pd

import huijun as hj


def _sanitize_json(obj):
    """Recursively replace NaN/inf with None and numpy scalars with Python types."""
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def canon_id(val: object) -> str:
    """Canonicalize cell line or drug identifiers for punctuation-free joins."""
    return re.sub(r"[^A-Z0-9]", "", str(val).upper())


# =============================================================================
# Step 1: Load and Filter HMS LINCS Screen20269 for HR+ Cell Lines
# =============================================================================

def load_hr_positive_20269(
    path: Path = Path("data/Screen20269_HeiserDS2.xlsx"),
    sheet: str = "Data",
    subtype: str = "HR+",
) -> pd.DataFrame:
    """
    Load Screen20269 and filter to the specified Clinical Subtype (default: HR+).

    Duplicate (line_key, Drug Name) rows are aggregated by mean GRmax. If you need a different
    aggregation (e.g. max for hit calling), override `aggfunc` explicitly.
    """
    df = pd.read_excel(path, sheet_name=sheet)
    need = {"CellLine", "DrugName", "GRmax"}
    if not need <= set(df.columns):
        raise ValueError(f"20269 missing columns {sorted(need - set(df.columns))}; found {list(df.columns)}")

    if "Clinical Subtype" in df.columns and subtype:
        df = df[df["Clinical Subtype"].astype(str).str.strip() == subtype].copy()

    df["GRmax"] = pd.to_numeric(df["GRmax"], errors="coerce")
    df = df.dropna(subset=["CellLine", "DrugName", "GRmax"])
    df = df[np.isfinite(df["GRmax"])].copy()

    df["Cell_Line"] = df["CellLine"].astype(str).str.strip()
    df["Drug Name"] = df["DrugName"].astype(str).str.strip()
    df["line_key"] = df["Cell_Line"].map(canon_id)

    hr_gr = (
        df.groupby(["line_key", "Drug Name"], as_index=False)
        .agg(GRmax=("GRmax", "mean"), Cell_Line=("Cell_Line", "first"))
    )
    print(f"[Step 1] {subtype} lines: {hr_gr['line_key'].nunique()} ({sorted(hr_gr['Cell_Line'].unique())})")
    print(f"[Step 1] {subtype} drugs: {hr_gr['Drug Name'].nunique()}, records: {len(hr_gr)}")
    return hr_gr


# =============================================================================
# Step 2: Align DepMap Expression Axes, Mutations, and Optional Copy Number
# =============================================================================

def load_hr_positive_features(
    hr_line_names: Sequence[str],
    expr_path: Path = Path("data/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"),
    model_path: Path = Path("data/Model.csv"),
    mut_path: Path = Path("data/OmicsSomaticMutations.csv"),
    cn_path: Path = Path("data/OmicsCNGene.csv"),
    mut_genes: Sequence[str] = tuple(hj.DEFAULT_MUT_GENES),
    cn_genes: Sequence[str] = ("RB1", "CDKN2A", "CCND1", "ERBB2", "PIK3CA"),
    gmt_path: Path | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Extract baseline dual-axis scores and optional somatic mutation / copy number features."""
    arrest_g, kill_g = hj.load_gmt_axes(gmt_path) if gmt_path else (None, None)
    feats = hj.load_ccle_features(hr_line_names, expr_path, model_path, arrest_g, kill_g)
    feats = feats.drop_duplicates(subset=["line_key"], keep="first").reset_index(drop=True)

    extra_cols: list[str] = []

    if mut_path is not None and mut_path.exists() and mut_genes:
        mut = hj.load_mutation_matrix(mut_path, feats["model_id"], list(mut_genes))
        mut = mut.drop_duplicates(subset=["model_id"], keep="first")
        feats = feats.merge(mut, on="model_id", how="left")
        m_cols = [f"mut_{g.upper()}" for g in mut_genes if f"mut_{g.upper()}" in feats.columns]
        feats[m_cols] = feats[m_cols].fillna(0.0)
        extra_cols.extend(m_cols)

    if cn_path is not None and cn_path.exists() and cn_genes:
        cn_raw = pd.read_csv(cn_path)
        id_col = "ModelID" if "ModelID" in cn_raw.columns else cn_raw.columns[0]
        if "IsDefaultEntryForModel" in cn_raw.columns:
            cn_raw = cn_raw[cn_raw["IsDefaultEntryForModel"].astype(str).str.lower().isin({"yes", "true"})]
        cn_raw = cn_raw.drop_duplicates(subset=[id_col], keep="first").set_index(id_col)

        gene_col_map: dict[str, str] = {}
        for g in cn_genes:
            gu = g.upper()
            matched = [c for c in cn_raw.columns if str(c).rsplit(" (", 1)[0].strip().upper() == gu]
            if matched:
                gene_col_map[f"cn_{gu}"] = matched[0]

        if gene_col_map:
            cn_sub = pd.DataFrame(index=feats["model_id"])
            for out_col, src_col in gene_col_map.items():
                cn_sub[out_col] = pd.to_numeric(cn_raw[src_col].reindex(feats["model_id"]), errors="coerce")
            cn_sub = cn_sub.reset_index()
            feats = feats.merge(cn_sub, on="model_id", how="left")
            extra_cols.extend(list(gene_col_map.keys()))

    print(f"[Step 2] Final feature rows: {len(feats)}, extra molecular cols: {extra_cols}")
    return feats, extra_cols


# =============================================================================
# Step 3: Method Y — Single-Agent Population Coverage & Overlap on HR+ Lines
# =============================================================================

def run_hr_positive_method_y(
    hr_gr: pd.DataFrame,
    drugs: Sequence[str] = ("(Z)-4-Hydroxytamoxifen", "Everolimus", "Sirolimus", "Temsirolimus"),
    cutoff: float = -0.10,
) -> dict[str, float] | None:
    """
    Compute inclusion-exclusion coverage across HR-positive cell lines.

    NOTE: This pivots directly (instead of calling `hj.run_method_y`) so per-drug hit rates
    can be printed; semantics are equivalent to `hj.run_method_y` and must be kept in sync.
    """
    avail = {canon_id(d): d for d in hr_gr["Drug Name"].unique()}
    present = list(dict.fromkeys(
        avail[canon_id(d)] for d in drugs if canon_id(d) in avail
    ))
    missing = [d for d in drugs if canon_id(d) not in avail]
    if missing:
        print(f"[Step 3 WARN] Drugs not found in HR-positive 20269: {missing}")
    if len(present) < 2:
        print("[Step 3 SKIP] Fewer than 2 target drugs available.")
        return None

    sub = hr_gr[hr_gr["Drug Name"].isin(present)].copy()
    sub["hit"] = sub["GRmax"] <= cutoff
    wide = (
        sub.pivot_table(index="line_key", columns="Drug Name", values="hit", aggfunc="max")
        .reindex(columns=present)
        .dropna(how="any")
        .astype(bool)
    )
    if wide.empty:
        print("[Step 3 SKIP] No HR-positive cell line has complete measurements across all selected drugs.")
        return None

    res = hj.coverage_inclusion_exclusion(wide)
    union_key = "union_prob_ie" if "union_prob_ie" in res else "union_ie"
    lift_key = "incremental_lift_over_best_single" if "incremental_lift_over_best_single" in res else "lift_over_best_single"
    overlap_key = "max_pairwise_conditional_overlap" if "max_pairwise_conditional_overlap" in res else "max_pairwise_overlap"

    print("\n[Step 3] Method Y (HR-positive single-agent coverage; NOT within-cell combination synergy):")
    print(f"  Complete HR-positive lines: {int(res['n_lines'])} | cutoff: GRmax <= {cutoff}")
    for d in present:
        print(f"  Single hit rate - {d}: {wide[d].mean():.1%} ({int(wide[d].sum())}/{len(wide)})")
    print(
        f"  Union coverage (IE): {res[union_key]:.1%} | "
        f"Best single: {res['best_single']:.1%} | "
        f"Lift: {res[lift_key]:+.1%} | "
        f"Max pairwise overlap: {res[overlap_key]:.1%}"
    )
    return res


# =============================================================================
# Step 4: Method X & Repeated Stratified CV with Permutation Testing (perm_q)
# =============================================================================

def run_hr_positive_method_x_and_cv(
    hr_gr: pd.DataFrame,
    feats: pd.DataFrame,
    extra_cols: Sequence[str],
    drugs: Sequence[str] = ("Everolimus", "Temsirolimus", "(Z)-4-Hydroxytamoxifen"),
    cutoff: float = -0.10,
    folds: int = 4,
    repeats: int = 5,
    n_perm: int = 100,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, object]], list[dict[str, object]]]:
    """Run repeated stratified CV with BH-adjusted permutation q-values and exploratory Method X."""
    avail = {canon_id(d): d for d in hr_gr["Drug Name"].unique()}
    cv_rows: list[dict[str, object]] = []
    mx_rows: list[dict[str, object]] = []
    mx_skips: list[dict[str, object]] = []
    cv_skips: list[dict[str, object]] = []

    for drug in drugs:
        d_canon = canon_id(drug)
        if d_canon not in avail:
            print(f"\n[Step 4 WARN] {drug} not in HR-positive 20269; skipped.")
            mx_skips.append(
                {"drug": drug, "stage": "lookup", "reason": "drug not found in 20269"})
            continue

        actual_name = avail[d_canon]
        d_sub = (
            hr_gr[hr_gr["Drug Name"] == actual_name][["line_key", "Cell_Line", "GRmax"]]
            .merge(feats, on="line_key", how="inner")
            .drop_duplicates(subset=["line_key"], keep="first")
            .reset_index(drop=True)
        )

        valid_extra = [
            c for c in extra_cols
            if c in d_sub.columns and d_sub[c].notna().sum() == len(d_sub)
        ]
        mut_only = [c for c in valid_extra if c.startswith("mut_")]
        # 只对真正进入 X 的列 dropna；cn_* 不参与 Method X，不应用它丢行
        x_cols = ["raw_arrest", "raw_kill", "naive_global_shift", *mut_only]
        d_sub = d_sub.dropna(subset=x_cols + ["GRmax"]).reset_index(drop=True)

        specs = hj.make_specs(mut_only)

        print(f"\n=== [Step 4] HR-positive Evaluation: {actual_name} (n={len(d_sub)} lines) ===")
        tbl, info = hj.evaluate_drug(
            X=d_sub[["raw_arrest", "raw_kill", *mut_only]],
            gr=d_sub["GRmax"].to_numpy(float),
            specs=specs,
            mode="auto",
            cutoff=cutoff,
            q=0.30,
            n_splits_max=folds,
            repeats=repeats,
            n_perm=n_perm,
            seed=seed,
        )
        print(
            f"  CV status: {info['status']} | mode: {info['label_mode']} | "
            f"pos/total: {info['n_pos']}/{info['n']} | folds: {info['n_splits']}"
        )
        if tbl.empty:
            n_total = int(info.get("n", 0))
            n_pos = int(info.get("n_pos", 0))
            cv_skips.append({
                "drug": actual_name,
                "stage": "cv",
                "reason": info.get("status", "unknown"),
                "n_pos": n_pos,
                "n_neg": max(0, n_total - n_pos),
            })
        else:
            show_cols = [c for c in ["model", "auc", "auc_sd_repeats", "brier",
                                     "null_auc_mean", "perm_p", "perm_q"]
                         if c in tbl.columns]
            print(tbl[show_cols].round(3).to_string(index=False))
            for _, r in tbl.iterrows():
                cv_rows.append({"drug": actual_name, "n_lines": len(d_sub), **info, **r.to_dict()})

        y_bin = (d_sub["GRmax"].to_numpy(float) <= cutoff).astype(int)
        if y_bin.sum() >= 2 and (len(y_bin) - y_bin.sum()) >= 2 and len(d_sub) >= 6:
            cal, test = hj.split_cal_test(d_sub, "GRmax", cutoff, cal_fraction=0.65, seed=seed)
            try:
                card = hj.fit_method_x(
                    cal,
                    gr_col="GRmax",
                    kill_cutoff=cutoff,
                    prob_threshold=0.65,
                    naive_quantile=0.75,
                    allow_small=True,
                )
                scored_t, m_t = card.evaluate(test, gr_col="GRmax")
                print(
                    f"  Frozen scorecard (small-n exploratory, cal={len(cal)}/test={len(test)}): "
                    + ", ".join(f"{k}={v:.3f}" for k, v in m_t.items() if np.isfinite(v))
                )

                if m_t["n_test"] <= 6:
                    print(
                        f"  [CAVEAT] n_test={int(m_t['n_test'])}; AUC/Brier are seed-sensitive at this n. "
                        f"Do not treat as a conclusion."
                    )

                mx_rows.append({"drug": actual_name, "seed": seed, **m_t})

            except hj.InsufficientDataError as exc:
                print(f"  Frozen scorecard skipped: {exc}")
                mx_skips.append(
                    {"drug": actual_name, "stage": "fit", "reason": str(exc)})
        else:
            reason = (
                f"single class or too few positives at GRmax <= {cutoff}: "
                f"pos={int(y_bin.sum())}, neg={int(len(y_bin) - y_bin.sum())}, n={len(d_sub)}"
            )
            print(f"  Frozen scorecard skipped: {reason}")
            mx_skips.append({"drug": actual_name, "stage": "guard", "reason": reason})

    out_cv = pd.DataFrame(cv_rows)
    if not out_cv.empty and "perm_p" in out_cv.columns:
        out_cv["perm_q"] = np.nan
        # BH family 按 drug 分组：每个药物的 5 个模型一起校正，跨药物不混
        for _drug, idx in out_cv.groupby("drug").groups.items():
            p = out_cv.loc[idx, "perm_p"].to_numpy(float)
            mask = np.isfinite(p)
            if mask.any():
                out_cv.loc[idx[mask], "perm_q"] = hj.bh_adjust(p[mask])

    out_mx = pd.DataFrame(mx_rows)
    return out_cv, out_mx, mx_skips, cv_skips


# =============================================================================
# Step 5: Descriptive Control on Overlapping HR+ Lines in Screen20344
# =============================================================================

def summarize_20344_hr_positive_control(
    hr_line_keys: set[str],
    path_20344: Path = Path("data/Screen20344_DrugSensitivity2.xlsx"),
    control_drugs: Sequence[str] = (
        "Abemaciclib/LY2835219",
        "Palbociclib/PD0332991",
        "Alpelisib/BYL719",
        "Taselisib/GDC0032",
    ),
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """
    Summarize GRmax and (if available) Death_AUC on overlapping HR-positive lines in Screen20344.

    This is a descriptive orthogonal death anchor, not a scorecard fit. When Death_AUC is present,
    compare Death_AUC between GRmax <= -0.10 and GRmax > -0.10 rows to check whether the GRmax kill
    cutoff corresponds to actual death signal.
    """
    meta: dict[str, object] = {"death_auc_available": False}

    if not path_20344.exists():
        print(f"\n[Step 5 SKIP] {path_20344} not found.")
        return pd.DataFrame(), pd.DataFrame(), meta

    g = pd.read_excel(path_20344, sheet_name="Data")
    g["GRmax"] = pd.to_numeric(g["GRmax"], errors="coerce")
    g = g.dropna(subset=["Cell_Line", "Drug Name", "GRmax"])
    g = g[np.isfinite(g["GRmax"])].copy()
    g["line_key"] = g["Cell_Line"].map(canon_id)

    sub = g[g["line_key"].isin(hr_line_keys) & g["Drug Name"].isin(control_drugs)].copy()
    if sub.empty:
        print("\n[Step 5] No overlapping HR-positive rows found in Screen20344.")
        return pd.DataFrame(), pd.DataFrame(), meta

    piv = sub.groupby(["Drug Name", "line_key"])["GRmax"].mean().unstack("line_key").round(3)
    summary = pd.DataFrame(
        {
            "n_hr_positive_lines": piv.notna().sum(axis=1),
            "gr_min": piv.min(axis=1),
            "gr_median": piv.median(axis=1),
            "gr_max": piv.max(axis=1),
            "n_le_neg010": (piv <= -0.10).sum(axis=1),
        }
    )

    # Orthogonal death anchor: only if Death_AUC exists
    if "Death_AUC" in sub.columns:
        meta["death_auc_available"] = True
        sub["Death_AUC"] = pd.to_numeric(sub["Death_AUC"], errors="coerce")
        sub["gr_kill"] = sub["GRmax"] <= -0.10
        death_rows = []
        for drug, ddf in sub.groupby("Drug Name"):
            kill_vals = ddf.loc[ddf["gr_kill"], "Death_AUC"].dropna().to_numpy(float)
            nokill_vals = ddf.loc[~ddf["gr_kill"], "Death_AUC"].dropna().to_numpy(float)
            death_rows.append({
                "Drug Name": drug,
                "n_gr_kill": int(len(kill_vals)),
                "n_gr_nonkill": int(len(nokill_vals)),
                "death_auc_median_kill": float(np.median(kill_vals)) if len(kill_vals) else float("nan"),
                "death_auc_median_nonkill": float(np.median(nokill_vals)) if len(nokill_vals) else float("nan"),
                "death_auc_delta_kill_minus_nonkill": (
                    float(np.median(kill_vals) - np.median(nokill_vals))
                    if len(kill_vals) and len(nokill_vals) else float("nan")
                ),
            })
        death_summary = pd.DataFrame(death_rows)
        print("\n[Step 5] Orthogonal Death_AUC anchor (GRmax <= -0.10 vs > -0.10):")
        print(death_summary.round(3).to_string(index=False))
        max_kill_n = max([r["n_gr_kill"] for r in death_rows], default=0)
        if max_kill_n <= 3:
            print("  [CAVEAT] n_gr_kill <= 3 per drug; descriptive only, not a significance test.")
        meta["death_auc_summary"] = death_summary.to_dict(orient="records")
        meta["small_n_caveat"] = f"max n_gr_kill={max_kill_n}; descriptive only"
    else:
        print("\n[Step 5] Screen20344 has no Death_AUC column; orthogonal death anchor degraded to GRmax-only.")
        meta["death_auc_note"] = "column Death_AUC not found"

    print("\n[Step 5] Descriptive control from Screen20344 on overlapping HR-positive lines (NO scorecard fitted):")
    print("  Note: small overlap (~4 lines) and cytostatic/arrest drugs often have GRmax > -0.10.")
    print(piv.to_string())
    print("\n  Summary across overlapping HR-positive lines:")
    print(summary.round(3).to_string())
    return piv, summary, meta


# =============================================================================
# Step 6: End-to-End Orchestrator & CLI / PyCharm Console Entry Point
# =============================================================================

def run_hr_positive_workflow(
    gr_20269_path: Path = Path("data/Screen20269_HeiserDS2.xlsx"),
    gr_20344_path: Path = Path("data/Screen20344_DrugSensitivity2.xlsx"),
    expr_path: Path = Path("data/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"),
    model_path: Path = Path("data/Model.csv"),
    mut_path: Path = Path("data/OmicsSomaticMutations.csv"),
    cn_path: Path = Path("data/OmicsCNGene.csv"),
    gmt_path: Path | None = None,
    out_dir: Path = Path("outputs_hr_positive"),
    cutoff: float = -0.10,
    folds: int = 4,
    repeats: int = 5,
    n_perm: int = 100,
    seed: int = 42,
) -> dict[str, object]:
    """Execute the full HR-positive breast cancer validation and coverage workflow."""
    out_dir.mkdir(parents=True, exist_ok=True)

    hr_gr = load_hr_positive_20269(gr_20269_path, subtype="HR+")
    feats, extra_cols = load_hr_positive_features(
        hr_line_names=hr_gr["Cell_Line"].unique(),
        expr_path=expr_path,
        model_path=model_path,
        mut_path=mut_path,
        cn_path=cn_path,
        gmt_path=gmt_path,
    )
    feats.to_csv(out_dir / "hr_positive_features.csv", index=False)

    y_res = run_hr_positive_method_y(
        hr_gr,
        drugs=["(Z)-4-Hydroxytamoxifen", "Everolimus", "Sirolimus", "Temsirolimus"],
        cutoff=cutoff,
    )
    matched_keys =\
        set(feats["line_key"]) if "line_key" in feats.columns else set()
    if not matched_keys:
        print("[WARN] no line_key in feats; unmatched_ccle will list all HR+ lines.")

    unmatched_ccle = sorted(
        hr_gr.loc[~hr_gr["line_key"].isin(matched_keys), "Cell_Line"].unique()
    )

    cv_df, mx_df, mx_skips, cv_skips = run_hr_positive_method_x_and_cv(
        hr_gr,
        feats,
        extra_cols,
        drugs=["Everolimus", "Temsirolimus", "(Z)-4-Hydroxytamoxifen"],
        cutoff=cutoff,
        folds=folds,
        repeats=repeats,
        n_perm=n_perm,
        seed=seed,
    )
    if not cv_df.empty:
        cv_df.to_csv(out_dir / "hr_positive_cv_results.csv", index=False)

        if "perm_q" in cv_df.columns:
            print("\n[Step 4] CV results with BH-adjusted perm_q (family = per drug):")
            cols = [c for c in ["drug", "model", "auc", "brier", "perm_p", "perm_q"]
                    if c in cv_df.columns]
            print(cv_df[cols].round(3).to_string(index=False))


    if not mx_df.empty:
        mx_df.to_csv(out_dir / "hr_positive_method_x_exploratory.csv", index=False)

    piv_20344, sum_20344, meta_20344 = summarize_20344_hr_positive_control(
        set(hr_gr["line_key"].unique()),
        path_20344=gr_20344_path,
    )
    if not sum_20344.empty:
        piv_20344.to_csv(out_dir / "hr_positive_20344_grmax_matrix.csv")
        sum_20344.to_csv(out_dir / "hr_positive_20344_control_summary.csv")
    if meta_20344.get("death_auc_available"):
        pd.DataFrame(meta_20344["death_auc_summary"]).to_csv(
            out_dir / "hr_positive_20344_death_anchor.csv", index=False
        )

    report = {
        "subtype_filter": "HR+",
        "n_hr_positive_lines_20269": int(hr_gr["line_key"].nunique()),
        "n_hr_positive_lines_matched_depmap": int(len(feats)),
        "unmatched_ccle_lines": unmatched_ccle,
        "extra_molecular_features": extra_cols,
        "cutoff": cutoff,
        "method_y_coverage": y_res,
        "cv_rows": int(len(cv_df)),
        "method_x_exploratory_rows": int(len(mx_df)),
        "method_x_skips": mx_skips,
        "cv_skips": cv_skips,
        "bh_family": "per_drug",
        "overlapping_hr_positive_lines_20344": int(piv_20344.shape[1]) if not piv_20344.empty else 0,
        "orthogonal_20344": meta_20344,
    }
    (out_dir / "hr_positive_summary.json").write_text(
        json.dumps(_sanitize_json(report), indent=2, ensure_ascii=False,
                   allow_nan=False),
        encoding="utf-8",
    )
    print(f"\n[DONE] Outputs written to {out_dir.resolve()}")
    return report


def main() -> None:
    if "ipykernel" in sys.modules or "pydevconsole" in sys.modules:
        run_hr_positive_workflow()
        return

    parser = argparse.ArgumentParser(description="HR-positive / HER2- breast cancer validation script for huijun")
    parser.add_argument("--gr-20269", type=Path, default=Path("data/Screen20269_HeiserDS2.xlsx"))
    parser.add_argument("--gr-20344", type=Path, default=Path("data/Screen20344_DrugSensitivity2.xlsx"))
    parser.add_argument("--expr", type=Path, default=Path("data/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"))
    parser.add_argument("--model", type=Path, default=Path("data/Model.csv"))
    parser.add_argument("--mutations", type=Path, default=Path("data/OmicsSomaticMutations.csv"))
    parser.add_argument("--cn", type=Path, default=Path("data/OmicsCNGene.csv"))
    parser.add_argument("--gmt", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_hr_positive"))
    parser.add_argument("--cutoff", type=float, default=-0.10)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--n-perm", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args, _ = parser.parse_known_args()

    run_hr_positive_workflow(
        gr_20269_path=args.gr_20269,
        gr_20344_path=args.gr_20344,
        expr_path=args.expr,
        model_path=args.model,
        mut_path=args.mutations,
        cn_path=args.cn,
        gmt_path=args.gmt,
        out_dir=args.out_dir,
        cutoff=args.cutoff,
        folds=args.folds,
        repeats=args.repeats,
        n_perm=args.n_perm,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
