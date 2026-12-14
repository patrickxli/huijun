"""Command line: `huijun ...` or `python -m huijun ...`.

Per drug it can run Method X (frozen scorecard), a CV model comparison (prior | arrest | kill | axes | mut | axes+mut
with permutation tests), and Method Y (coverage). Baseline CCLE expression/mutation -> measured GRmax.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .combo import run_method_y
from .cv import bh_adjust, evaluate_drug, make_specs
from .data import (DEFAULT_DRUGS, DEFAULT_MUT_GENES, canon, load_ccle_features, load_gmt_axes, load_gr,
                   load_mutation_matrix)
from .scorecard import run_method_x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gr-xlsx", type=Path, default=Path("data/Screen20344_DrugSensitivity2.xlsx"))
    ap.add_argument("--expr", type=Path, default=Path("data/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"))
    ap.add_argument("--model", type=Path, default=Path("data/Model.csv"))
    ap.add_argument("--mutations", type=Path, default=Path("data/OmicsSomaticMutations.csv"))
    ap.add_argument("--gmt", type=Path, default=None, help="local MSigDB Hallmark GMT (optional)")
    ap.add_argument("--mut-genes", nargs="*", default=DEFAULT_MUT_GENES)
    ap.add_argument("--drugs", nargs="*", default=DEFAULT_DRUGS)
    ap.add_argument("--cutoff", type=float, default=-0.10)
    ap.add_argument("--label-mode", choices=["auto", "abs", "quantile"], default="auto")
    ap.add_argument("--quantile", type=float, default=0.30)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--analysis", choices=["all", "cv", "method_x", "method_y"], default="all")
    ap.add_argument("--x-cutoff", type=float, default=None, help="Method X kill cutoff (default: --cutoff)")
    ap.add_argument("--prob-threshold", type=float, default=0.65)
    ap.add_argument("--naive-quantile", type=float, default=0.75)
    ap.add_argument("--cal-fraction", type=float, default=0.6)
    ap.add_argument("--x-repeats", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    a = ap.parse_args()

    gr = load_gr(a.gr_xlsx)
    arrest_g, kill_g = load_gmt_axes(a.gmt) if a.gmt else (None, None)
    feats = load_ccle_features(gr["Cell_Line"].unique(), a.expr, a.model, arrest_g, kill_g)

    mut_cols: list[str] = []
    if a.mutations.exists() and a.mut_genes:
        mut = load_mutation_matrix(a.mutations, feats["model_id"], a.mut_genes)
        feats = feats.merge(mut, on="model_id", how="inner")  # same rows for ALL models (fair comparison)
        mut_cols = [c for c in feats.columns if c.startswith("mut_")]
    else:
        print("[3] No mutation file: 'mut' and 'axes+mut' models are skipped.")
    print(f"    Feature table: {len(feats)} cell lines.")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    feats.to_csv(a.out_dir / "features.csv", index=False)
    specs = make_specs(mut_cols)

    avail = {canon(d): d for d in gr["Drug Name"].unique()}
    all_rows, deltas = [], []
    for drug in a.drugs:
        if canon(drug) not in avail:
            print(f"\n[WARN] {drug}: not in data; skipped.")
            continue
        d = gr[gr["Drug Name"] == avail[canon(drug)]].merge(feats, on="line_key", how="inner")

        if a.analysis in ("all", "method_x"):
            run_method_x(d, drug, a.x_cutoff if a.x_cutoff is not None else a.cutoff, a.prob_threshold,
                         a.naive_quantile, a.cal_fraction, a.seed, a.x_repeats, a.out_dir)

        if a.analysis in ("all", "cv"):
            print(f"\n=== CV model comparison: {drug}: {len(d)} lines with features + GRmax ===")
            table, info = evaluate_drug(d[["raw_arrest", "raw_kill", *mut_cols]], d["GRmax"].to_numpy(float), specs,
                                        a.label_mode, a.cutoff, a.quantile, a.folds, a.repeats, a.n_perm, a.seed)
            print(f" label mode: {info['label_mode']} | positives: {info['n_pos']}/{info['n']} | status: {info['status']}")
            if table.empty:
                continue
            print(table.round(3).to_string(index=False))
            if "delta_auc_axesmut_vs_best_baseline" in info:
                print(f" axes+mut minus best single baseline: dAUC={info['delta_auc_axesmut_vs_best_baseline']:+.3f} "
                      f"(permutation p={info['delta_perm_p']:.3f})")
            table.insert(0, "drug", drug)
            for k, v in info.items():
                table[k] = v
            all_rows.append(table)
            if "delta_perm_p" in info:
                deltas.append({"drug": drug, "dAUC": info["delta_auc_axesmut_vs_best_baseline"], "perm_p": info["delta_perm_p"]})
    if all_rows:
        res = pd.concat(all_rows, ignore_index=True)
        res["perm_q"] = bh_adjust(res["perm_p"])  # BH across ALL drug x model tests in this run
        res.to_csv(a.out_dir / "cv_results.csv", index=False)
        print(f"\n[OK] wrote {a.out_dir / 'cv_results.csv'} (perm_q = Benjamini-Hochberg across {int(res['perm_p'].notna().sum())} tests)")
        print("Pooled out-of-fold AUC of a null model is typically < 0.5; compare with `null_auc_mean`, and trust perm_q.")
        if deltas:
            dd = pd.DataFrame(deltas)
            dd["perm_q"] = bh_adjust(dd["perm_p"])
            print("\n=== Does axes+mut beat the best single baseline? (BH across drugs) ===")
            print(dd.round(3).to_string(index=False))

    if a.analysis in ("all", "method_y"):
        run_method_y(gr, a.drugs, a.cutoff)
