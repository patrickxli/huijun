"""HR+ / HER2- Breast Cancer Perturbation Verification & Coverage Analysis.

Implements a five-step reproducible workflow built on top of `huijun`:
1. Filter HMS LINCS `Screen20269_HeiserDS2.xlsx` to `Clinical Subtype == "HR+"` (14 cell lines).
2. Align DepMap baseline expression axes (E2F/G2M arrest & APOP/P53 kill), somatic mutations
   (`OmicsSomaticMutations.csv`), and optional gene copy number (`OmicsCNGene.csv`).
3. Run Method Y (inclusion-exclusion single-agent coverage and pairwise overlap across HR+ lines).
4. Run Method X (frozen scorecard) and repeated stratified CV with permutation testing and
   Benjamini-Hochberg q-values (`perm_q`) on Everolimus, Temsirolimus, and (Z)-4-Hydroxytamoxifen.
5. Summarize overlapping HR+ cell lines in `Screen20344_DrugSensitivity2.xlsx` for CDK4/6 and PI3K
   inhibitors descriptively without fitting an underpowered scorecard.

Designed to run directly via CLI or inside PyCharm Python Console (`parse_known_args`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Sequence

import numpy as np
import pandas as pd

import huijun as hj


def canon_id(val: object) -> str:
    """Canonicalize cell line or drug identifiers for punctuation-free joins."""
    return re.sub(r"[^A-Z0-9]", "", str(val).upper())


# =============================================================================
# Step 1: Load and Filter HMS LINCS Screen20269 for HR+ Cell Lines
# =============================================================================

def load_hr_20269(
    path: Path = Path("data/Screen20269_HeiserDS2.xlsx"),
    sheet: str = "Data",
    subtype: str = "HR+",
) -> pd.DataFrame:
    """Load Screen20269 and filter to the specified Clinical Subtype (default: HR+)."""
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

def load_hr_features(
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

def run_hr_method_y(
    hr_gr: pd.DataFrame,
    drugs: Sequence[str] = ("(Z)-4-Hydroxytamoxifen", "Everolimus", "Sirolimus", "Temsirolimus"),
    cutoff: float = -0.10,
) -> dict[str, float] | None:
    """Compute inclusion-exclusion coverage across HR+ cell lines (descriptive population reach)."""
    avail = {canon_id(d): d for d in hr_gr["Drug Name"].unique()}
    present = [avail[canon_id(d)] for d in drugs if canon_id(d) in avail]
    missing = [d for d in drugs if canon_id(d) not in avail]
    if missing:
        print(f"[Step 3 WARN] Drugs not found in HR+ 20269: {missing}")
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
        print("[Step 3 SKIP] No HR+ cell line has complete measurements across all selected drugs.")
        return None

    res = hj.coverage_inclusion_exclusion(wide)
    union_key = "union_prob_ie" if "union_prob_ie" in res else "union_ie"
    lift_key = "incremental_lift_over_best_single" if "incremental_lift_over_best_single" in res else "lift_over_best_single"
    overlap_key = "max_pairwise_conditional_overlap" if "max_pairwise_conditional_overlap" in res else "max_pairwise_overlap"

    print("\n[Step 3] Method Y (HR+ single-agent coverage; NOT within-cell combination synergy):")
    print(f"  Complete HR+ lines: {int(res['n_lines'])} | cutoff: GRmax <= {cutoff}")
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

def run_hr_method_x_and_cv(
    hr_gr: pd.DataFrame,
    feats: pd.DataFrame,
    extra_cols: Sequence[str],
    drugs: Sequence[str] = ("Everolimus", "Temsirolimus", "(Z)-4-Hydroxytamoxifen"),
    cutoff: float = -0.10,
    folds: int = 4,
    repeats: int = 5,
    n_perm: int = 100,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run repeated stratified CV with BH-adjusted permutation q-values and exploratory Method X."""
    avail = {canon_id(d): d for d in hr_gr["Drug Name"].unique()}
    cv_rows: list[dict[str, object]] = []
    mx_rows: list[dict[str, object]] = []

    for drug in drugs:
        d_canon = canon_id(drug)
        if d_canon not in avail:
            print(f"\n[Step 4 WARN] {drug} not in HR+ 20269; skipped.")
            continue

        actual_name = avail[d_canon]
        d_sub = (
            hr_gr[hr_gr["Drug Name"] == actual_name][["line_key", "Cell_Line", "GRmax"]]
            .merge(feats, on="line_key", how="inner")
            .drop_duplicates(subset=["line_key"], keep="first")
            .reset_index(drop=True)
        )

        valid_extra = [c for c in extra_cols if c in d_sub.columns and d_sub[c].notna().sum() == len(d_sub)]
        feat_cols = ["raw_arrest", "raw_kill", "naive_global_shift", *valid_extra]
        d_sub = d_sub.dropna(subset=feat_cols + ["GRmax"]).reset_index(drop=True)

        mut_only = [c for c in valid_extra if c.startswith("mut_")]
        specs = hj.make_specs(mut_only)

        print(f"\n=== [Step 4] HR+ Evaluation: {actual_name} (n={len(d_sub)} lines) ===")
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
        if not tbl.empty:
            print(tbl.round(3).to_string(index=False))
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
                mx_rows.append({"drug": actual_name, **m_t})
            except hj.InsufficientDataError as exc:
                print(f"  Frozen scorecard skipped: {exc}")
        else:
            print(
                f"  Frozen scorecard skipped at GRmax <= {cutoff} "
                f"(pos={int(y_bin.sum())}, neg={int(len(y_bin) - y_bin.sum())}; small HR+ sample)."
            )

    out_cv = pd.DataFrame(cv_rows)
    if not out_cv.empty and "perm_p" in out_cv.columns:
        out_cv["perm_q"] = hj.bh_adjust(out_cv["perm_p"].to_numpy(float))

    out_mx = pd.DataFrame(mx_rows)
    return out_cv, out_mx


# =============================================================================
# Step 5: Descriptive Control on Overlapping HR+ Lines in Screen20344
# =============================================================================

def summarize_20344_hr_control(
    hr_line_keys: set[str],
    path_20344: Path = Path("data/Screen20344_DrugSensitivity2.xlsx"),
    control_drugs: Sequence[str] = (
        "Abemaciclib/LY2835219",
        "Palbociclib/PD0332991",
        "Alpelisib/BYL719",
        "Taselisib/GDC0032",
    ),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize GRmax on overlapping HR+ lines in Screen20344 without fitting an underpowered scorecard."""
    if not path_20344.exists():
        print(f"\n[Step 5 SKIP] {path_20344} not found.")
        return pd.DataFrame(), pd.DataFrame()

    g = pd.read_excel(path_20344, sheet_name="Data")
    g["GRmax"] = pd.to_numeric(g["GRmax"], errors="coerce")
    g = g.dropna(subset=["Cell_Line", "Drug Name", "GRmax"])
    g = g[np.isfinite(g["GRmax"])].copy()
    g["line_key"] = g["Cell_Line"].map(canon_id)

    sub = g[g["line_key"].isin(hr_line_keys) & g["Drug Name"].isin(control_drugs)].copy()
    if sub.empty:
        print("\n[Step 5] No overlapping HR+ rows found in Screen20344.")
        return pd.DataFrame(), pd.DataFrame()

    piv = sub.groupby(["Drug Name", "line_key"])["GRmax"].mean().unstack("line_key").round(3)
    summary = pd.DataFrame(
        {
            "n_hr_lines": piv.notna().sum(axis=1),
            "gr_min": piv.min(axis=1),
            "gr_median": piv.median(axis=1),
            "gr_max": piv.max(axis=1),
            "n_le_neg010": (piv <= -0.10).sum(axis=1),
        }
    )
    print("\n[Step 5] Descriptive control from Screen20344 on overlapping HR+ lines (NO scorecard fitted):")
    print("  Note: small overlap (~4 lines) and cytostatic/arrest drugs often have GRmax > -0.10.")
    print(piv.to_string())
    print("\n  Summary across overlapping HR+ lines:")
    print(summary.round(3).to_string())
    return piv, summary


# =============================================================================
# Step 6: End-to-End Orchestrator & CLI / PyCharm Console Entry Point
# =============================================================================

def run_hr_workflow(
    gr_20269_path: Path = Path("data/Screen20269_HeiserDS2.xlsx"),
    gr_20344_path: Path = Path("data/Screen20344_DrugSensitivity2.xlsx"),
    expr_path: Path = Path("data/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"),
    model_path: Path = Path("data/Model.csv"),
    mut_path: Path = Path("data/OmicsSomaticMutations.csv"),
    cn_path: Path = Path("data/OmicsCNGene.csv"),
    gmt_path: Path | None = None,
    out_dir: Path = Path("outputs_hr_plus"),
    cutoff: float = -0.10,
    folds: int = 4,
    repeats: int = 5,
    n_perm: int = 100,
    seed: int = 42,
) -> dict[str, object]:
    """Execute the full HR+ breast cancer validation and coverage workflow."""
    out_dir.mkdir(parents=True, exist_ok=True)

    hr_gr = load_hr_20269(gr_20269_path, subtype="HR+")
    feats, extra_cols = load_hr_features(
        hr_line_names=hr_gr["Cell_Line"].unique(),
        expr_path=expr_path,
        model_path=model_path,
        mut_path=mut_path,
        cn_path=cn_path,
        gmt_path=gmt_path,
    )
    feats.to_csv(out_dir / "hr_plus_features.csv", index=False)

    y_res = run_hr_method_y(
        hr_gr,
        drugs=["(Z)-4-Hydroxytamoxifen", "Everolimus", "Sirolimus", "Temsirolimus"],
        cutoff=cutoff,
    )

    cv_df, mx_df = run_hr_method_x_and_cv(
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
        cv_df.to_csv(out_dir / "hr_plus_cv_results.csv", index=False)
    if not mx_df.empty:
        mx_df.to_csv(out_dir / "hr_plus_method_x_exploratory.csv", index=False)

    piv_20344, sum_20344 = summarize_20344_hr_control(
        set(hr_gr["line_key"].unique()),
        path_20344=gr_20344_path,
    )
    if not sum_20344.empty:
        piv_20344.to_csv(out_dir / "hr_plus_20344_grmax_matrix.csv")
        sum_20344.to_csv(out_dir / "hr_plus_20344_control_summary.csv")

    report = {
        "subtype_filter": "HR+",
        "n_hr_lines_20269": int(hr_gr["line_key"].nunique()),
        "n_hr_lines_matched_depmap": int(len(feats)),
        "extra_molecular_features": extra_cols,
        "cutoff": cutoff,
        "method_y_coverage": y_res,
        "cv_rows": int(len(cv_df)),
        "method_x_exploratory_rows": int(len(mx_df)),
        "overlapping_hr_lines_20344": int(piv_20344.shape[1]) if not piv_20344.empty else 0,
    }
    (out_dir / "hr_plus_summary.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"\n[DONE] Outputs written to {out_dir.resolve()}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="HR+ / HER2- breast cancer validation script for huijun")
    parser.add_argument("--gr-20269", type=Path, default=Path("data/Screen20269_HeiserDS2.xlsx"))
    parser.add_argument("--gr-20344", type=Path, default=Path("data/Screen20344_DrugSensitivity2.xlsx"))
    parser.add_argument("--expr", type=Path, default=Path("data/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"))
    parser.add_argument("--model", type=Path, default=Path("data/Model.csv"))
    parser.add_argument("--mutations", type=Path, default=Path("data/OmicsSomaticMutations.csv"))
    parser.add_argument("--cn", type=Path, default=Path("data/OmicsCNGene.csv"))
    parser.add_argument("--gmt", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_hr_plus"))
    parser.add_argument("--cutoff", type=float, default=-0.10)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--n-perm", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args, _ = parser.parse_known_args()

    run_hr_workflow(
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
