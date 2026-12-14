"""Data loading: GR table (HMS LINCS), CCLE baseline-expression axes, somatic-mutation flags."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd

# Demo-size gene lists (real Hallmark sets have ~200 genes each; pass --gmt for the real ones).
E2F = ["CDK1", "CCNE1", "CCNA2", "MCM2", "MCM3", "MCM4", "MCM6", "MCM7", "PCNA", "TOP2A", "TK1", "TYMS",
       "DHFR", "CHEK1", "AURKA", "PLK1"]
G2M = ["CDK1", "CCNB1", "CCNB2", "CDC25A", "CDC25B", "CDC25C", "PLK1", "AURKB", "BUB1", "BUB1B", "CHEK1",
       "CHEK2", "E2F1", "FOXM1", "TOP2A"]
APOP = ["BAX", "BAK1", "BBC3", "PMAIP1", "BID", "BCL2L11", "CASP3", "CASP7", "CASP8", "CASP9", "CYCS", "APAF1",
        "DIABLO", "FAS", "FADD", "TNFRSF10B"]
P53 = ["CDKN1A", "MDM2", "BAX", "BBC3", "PMAIP1", "GADD45A", "SFN", "ZMAT3", "TP53I3", "PERP", "SESN1", "SESN2",
       "BTG2", "TIGAR", "PPM1D"]
MIN_GENES = 5
DEFAULT_DRUGS = ["Cisplatin", "Alpelisib/BYL719", "Buparlisib/NVP-BKM120", "Palbociclib/PD0332991"]
DEFAULT_MUT_GENES = ["PIK3CA", "PTEN", "TP53", "RB1"]


def canon(text: object) -> str:
    """'MDA-MB-231' and 'MDAMB231' collide on purpose (DepMap stripped names have no punctuation)."""
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())


def load_gr(path: Path, sheet: str = "Data") -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet)
    need = ["Cell_Line", "Drug Name", "GRmax"]
    if not set(need) <= set(df.columns):
        raise ValueError(f"GR sheet needs columns {need}; found {list(df.columns)}")
    df = df[need].dropna(subset=["Cell_Line", "Drug Name"]).copy()
    df["GRmax"] = pd.to_numeric(df["GRmax"], errors="coerce")
    df = df[np.isfinite(df["GRmax"])]  # drops NaN, Inf, -Inf, 'inf', ...
    n_dup = int(df.duplicated(["Cell_Line", "Drug Name"]).sum())
    if n_dup:
        print(f"[INFO] Averaging {n_dup} duplicate (cell line, drug) GRmax rows.")
    df = df.groupby(["Cell_Line", "Drug Name"], as_index=False)["GRmax"].mean()
    df["line_key"] = df["Cell_Line"].map(canon)
    print(f"[1] GR data: {len(df)} records, {df['Cell_Line'].nunique()} lines, {df['Drug Name'].nunique()} drugs.")
    return df


def load_gmt_axes(gmt_path: Path) -> tuple[list[str], list[str]]:
    sets = {}
    for line in gmt_path.read_text().splitlines():
        p = line.split("\t")
        if len(p) >= 3:
            sets[p[0]] = [g.upper() for g in p[2:] if g]
    need = ["HALLMARK_E2F_TARGETS", "HALLMARK_G2M_CHECKPOINT", "HALLMARK_APOPTOSIS", "HALLMARK_P53_PATHWAY"]
    miss = [n for n in need if n not in sets]
    if miss:
        raise ValueError(f"GMT lacks {miss}")
    return (sorted(set(sets[need[0]]) | set(sets[need[1]])), sorted(set(sets[need[2]]) | set(sets[need[3]])))


def load_ccle_features(
    line_names, expr_path: Path, model_path: Path,
    arrest_genes: list[str] | None = None, kill_genes: list[str] | None = None,
) -> pd.DataFrame:
    """RAW (unstandardised) arrest/kill axes per matched cell line, from the DEFAULT expression entry per model."""
    arrest_genes = [g.upper() for g in (arrest_genes or sorted(set(E2F) | set(G2M)))]
    kill_genes = [g.upper() for g in (kill_genes or sorted(set(APOP) | set(P53)))]

    model = pd.read_csv(model_path)
    for c in ("StrippedCellLineName", "ModelID"):
        if c not in model.columns:
            raise ValueError(f"--model file lacks '{c}' (expected DepMap Model.csv); has {list(model.columns)[:8]}...")
    key_to_id, collisions = {}, set()
    for name, mid in zip(model["StrippedCellLineName"], model["ModelID"]):
        if pd.isna(name):
            continue
        k = canon(name)
        if k in key_to_id and key_to_id[k] != mid:
            collisions.add(k)
        key_to_id.setdefault(k, mid)
    if collisions:
        print(f"[WARN] {len(collisions)} ambiguous stripped names in Model.csv (first id kept): {sorted(collisions)[:5]}")

    expr = pd.read_csv(expr_path)
    id_col = "ModelID" if "ModelID" in expr.columns else expr.columns[0]  # new format vs old format
    if "IsDefaultEntryForModel" in expr.columns:
        before = len(expr)
        expr = expr[expr["IsDefaultEntryForModel"].astype(str).str.lower().isin({"yes", "true"})]
        print(f"[2] Kept {len(expr)}/{before} expression rows flagged IsDefaultEntryForModel.")
    dup = int(expr[id_col].duplicated().sum())
    if dup:
        print(f"[WARN] {dup} duplicate ModelID rows remain after default filtering; keeping the first.")
        expr = expr.drop_duplicates(subset=id_col, keep="first")
    gene_cols = [c for c in expr.columns if re.search(r"\(\d+\)$", str(c))]
    if not gene_cols:
        raise ValueError("No 'SYMBOL (id)' gene columns found in the expression file.")
    sym = {c: str(c).rsplit(" (", 1)[0].upper() for c in gene_cols}
    mat = expr.set_index(id_col)[gene_cols].rename(columns=sym)
    mat = mat.loc[:, ~mat.columns.duplicated()]

    a_genes = [g for g in arrest_genes if g in mat.columns]
    k_genes = [g for g in kill_genes if g in mat.columns]
    if len(a_genes) < MIN_GENES or len(k_genes) < MIN_GENES:
        raise ValueError(f"Too few axis genes in expression matrix: arrest={len(a_genes)}, kill={len(k_genes)}")

    axis_genes = a_genes + [g for g in k_genes if g not in a_genes]
    ref_median = mat[axis_genes].median(axis=0)  # reference = ALL default CCLE models, independent of any cal/test split
    rows, unmatched = [], []
    for name in sorted(set(line_names)):
        mid = key_to_id.get(canon(name))
        if mid is None or mid not in mat.index:
            unmatched.append(name)
            continue
        r = mat.loc[mid]
        rows.append({"line_key": canon(name), "model_id": mid,
                     "raw_arrest": -float(r[a_genes].mean()), "raw_kill": float(r[k_genes].mean()),
                     "naive_global_shift": float((r[axis_genes] - ref_median).abs().mean())})
    print(f"[2] Matched {len(rows)}/{len(set(line_names))} cell lines to CCLE "
          f"(axis genes: arrest={len(a_genes)}, kill={len(k_genes)}).")
    if unmatched:
        print(f"    Unmatched ({len(unmatched)}): {unmatched}")
    if not rows:
        raise ValueError("No cell lines matched; check naming conventions.")
    return pd.DataFrame(rows).drop_duplicates("line_key")


def load_mutation_matrix(path: Path, model_ids, genes: list[str]) -> pd.DataFrame:
    """Binary non-silent mutation flags `mut_<GENE>` for models that appear in the mutation file at all."""
    m = pd.read_csv(path, usecols=lambda c: c in {"ModelID", "HugoSymbol", "VariantInfo"})
    for c in ("ModelID", "HugoSymbol"):
        if c not in m.columns:
            raise ValueError(f"mutation file lacks '{c}'")
    has_data = set(m["ModelID"])
    if "VariantInfo" in m.columns:
        m = m[~m["VariantInfo"].astype(str).str.upper().str.contains("SILENT")]
    genes = [g.upper() for g in genes]
    m = m[m["HugoSymbol"].str.upper().isin(genes)]
    flags = pd.crosstab(m["ModelID"], m["HugoSymbol"].str.upper()).clip(upper=1)
    ids = [i for i in model_ids if i in has_data]
    flags = flags.reindex(index=ids, columns=genes, fill_value=0).astype(float)
    flags.columns = [f"mut_{g}" for g in genes]
    flags["model_id"] = flags.index
    print(f"[3] Mutation flags for {len(ids)}/{len(list(model_ids))} models; "
          + ", ".join(f"{g}={int(flags[f'mut_{g}'].sum())}" for g in genes))
    return flags.reset_index(drop=True)
