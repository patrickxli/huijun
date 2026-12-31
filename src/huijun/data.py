"""Data layer: pure normalization/feature builders separated from thin file I/O adapters.

All domain invariants (canonicalization, finite GR filtering, default expression entry selection,
silent-mutation filtering, dual-axis definitions) live in pure functions that operate on in-memory
DataFrames/strings. File readers are thin wrappers that preserve the existing public API.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# Demo-size gene lists (real Hallmark sets have ~200 genes each; pass --gmt for the real ones).
E2F = [
    "CDK1", "CCNE1", "CCNA2", "MCM2", "MCM3", "MCM4", "MCM6", "MCM7", "PCNA", "TOP2A",
    "TK1", "TYMS", "DHFR", "CHEK1", "AURKA", "PLK1",
]
G2M = [
    "CDK1", "CCNB1", "CCNB2", "CDC25A", "CDC25B", "CDC25C", "PLK1", "AURKB", "BUB1", "BUB1B",
    "CHEK1", "CHEK2", "E2F1", "FOXM1", "TOP2A",
]
APOP = [
    "BAX", "BAK1", "BBC3", "PMAIP1", "BID", "BCL2L11", "CASP3", "CASP7", "CASP8", "CASP9",
    "CYCS", "APAF1", "DIABLO", "FAS", "FADD", "TNFRSF10B",
]
P53 = [
    "CDKN1A", "MDM2", "BAX", "BBC3", "PMAIP1", "GADD45A", "SFN", "ZMAT3", "TP53I3", "PERP",
    "SESN1", "SESN2", "BTG2", "TIGAR", "PPM1D",
]
MIN_GENES = 5
DEFAULT_DRUGS = ["Cisplatin", "Alpelisib/BYL719", "Buparlisib/NVP-BKM120", "Palbociclib/PD0332991"]
DEFAULT_MUT_GENES = ["PIK3CA", "PTEN", "TP53", "RB1"]

REQUIRED_HALLMARK_SETS = (
    "HALLMARK_E2F_TARGETS",
    "HALLMARK_G2M_CHECKPOINT",
    "HALLMARK_APOPTOSIS",
    "HALLMARK_P53_PATHWAY",
)


# ==============================================================================
# Audit receipt (optional structured metadata returned by pure builders)
# ==============================================================================

@dataclass(frozen=True)
class DataReceipt:
    """Structured reconciliation summary produced alongside normalized tables."""

    source: str
    n_input_rows: int
    n_output_rows: int
    sha256: str | None = None
    details: dict[str, object] = field(default_factory=dict)


# ==============================================================================
# Pure functions (NO disk I/O)
# ==============================================================================

def canon(text: object) -> str:
    """'MDA-MB-231' and 'MDAMB231' collide on purpose (DepMap stripped names have no punctuation)."""
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())


def parse_gmt_text(text: str) -> tuple[list[str], list[str]]:
    """Parse MSigDB GMT content into (arrest_genes, kill_genes)."""
    sets: dict[str, list[str]] = {}
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            sets[parts[0]] = [g.upper() for g in parts[2:] if g]
    missing = [name for name in REQUIRED_HALLMARK_SETS if name not in sets]
    if missing:
        raise ValueError(f"GMT lacks {missing}")
    arrest = sorted(set(sets[REQUIRED_HALLMARK_SETS[0]]) | set(sets[REQUIRED_HALLMARK_SETS[1]]))
    kill = sorted(set(sets[REQUIRED_HALLMARK_SETS[2]]) | set(sets[REQUIRED_HALLMARK_SETS[3]]))
    return arrest, kill


def normalize_gr_df(
    raw_df: pd.DataFrame,
    cell_col: str = "Cell_Line",
    drug_col: str = "Drug Name",
    gr_col: str = "GRmax",
    source: str = "in_memory_gr",
    sha256: str | None = None,
) -> tuple[pd.DataFrame, DataReceipt]:
    """Validate, drop non-finite GRmax values, average duplicates, and attach canonical `line_key`."""
    need = [cell_col, drug_col, gr_col]
    if not set(need) <= set(raw_df.columns):
        raise ValueError(f"GR table needs columns {need}; found {list(raw_df.columns)}")

    n_in = len(raw_df)
    df = raw_df[need].dropna(subset=[cell_col, drug_col]).copy()
    df = df.rename(columns={cell_col: "Cell_Line", drug_col: "Drug Name", gr_col: "GRmax"})
    df["GRmax"] = pd.to_numeric(df["GRmax"], errors="coerce")
    finite_mask = np.isfinite(df["GRmax"])
    n_nonfinite = int((~finite_mask).sum())
    df = df[finite_mask]

    n_dup = int(df.duplicated(["Cell_Line", "Drug Name"]).sum())
    df = df.groupby(["Cell_Line", "Drug Name"], as_index=False)["GRmax"].mean()
    df["line_key"] = df["Cell_Line"].map(canon)

    receipt = DataReceipt(
        source=source,
        n_input_rows=n_in,
        n_output_rows=len(df),
        sha256=sha256,
        details={
            "n_dropped_nonfinite": n_nonfinite,
            "n_duplicates_averaged": n_dup,
            "n_lines": int(df["Cell_Line"].nunique()),
            "n_drugs": int(df["Drug Name"].nunique()),
        },
    )
    return df, receipt


def build_ccle_features(
    line_names: Iterable[object],
    expr_df: pd.DataFrame,
    model_df: pd.DataFrame,
    arrest_genes: Sequence[str] | None = None,
    kill_genes: Sequence[str] | None = None,
    source: str = "in_memory_ccle",
    sha256: str | None = None,
) -> tuple[pd.DataFrame, DataReceipt]:
    """Compute raw (unstandardised) arrest/kill axes and naive_global_shift from in-memory tables."""
    arrest_list = [g.upper() for g in (arrest_genes or sorted(set(E2F) | set(G2M)))]
    kill_list = [g.upper() for g in (kill_genes or sorted(set(APOP) | set(P53)))]

    for col in ("StrippedCellLineName", "ModelID"):
        if col not in model_df.columns:
            raise ValueError(
                f"model table lacks '{col}' (expected DepMap Model.csv); has {list(model_df.columns)[:8]}..."
            )

    key_to_id: dict[str, object] = {}
    collisions: set[str] = set()
    for name, mid in zip(model_df["StrippedCellLineName"], model_df["ModelID"]):
        if pd.isna(name):
            continue
        k = canon(name)
        if k in key_to_id and key_to_id[k] != mid:
            collisions.add(k)
        key_to_id.setdefault(k, mid)

    expr = expr_df
    id_col = "ModelID" if "ModelID" in expr.columns else expr.columns[0]
    n_expr_before = len(expr)
    if "IsDefaultEntryForModel" in expr.columns:
        expr = expr[expr["IsDefaultEntryForModel"].astype(str).str.lower().isin({"yes", "true"})]
    n_expr_default = len(expr)

    n_dup_model = int(expr[id_col].duplicated().sum())
    if n_dup_model:
        expr = expr.drop_duplicates(subset=id_col, keep="first")

    gene_cols = [c for c in expr.columns if re.search(r"\(\d+\)$", str(c))]
    if not gene_cols:
        raise ValueError("No 'SYMBOL (id)' gene columns found in the expression table.")
    sym_map = {c: str(c).rsplit(" (", 1)[0].upper() for c in gene_cols}
    mat = expr.set_index(id_col)[gene_cols].rename(columns=sym_map)
    mat = mat.loc[:, ~mat.columns.duplicated()]

    a_genes = [g for g in arrest_list if g in mat.columns]
    k_genes = [g for g in kill_list if g in mat.columns]
    if len(a_genes) < MIN_GENES or len(k_genes) < MIN_GENES:
        raise ValueError(f"Too few axis genes in expression matrix: arrest={len(a_genes)}, kill={len(k_genes)}")

    axis_genes = a_genes + [g for g in k_genes if g not in a_genes]
    ref_median = mat[axis_genes].median(axis=0)

    unique_lines = sorted(set(line_names))
    rows: list[dict[str, object]] = []
    unmatched: list[object] = []
    for name in unique_lines:
        mid = key_to_id.get(canon(name))
        if mid is None or mid not in mat.index:
            unmatched.append(name)
            continue
        r = mat.loc[mid]
        rows.append({
            "line_key": canon(name),
            "model_id": mid,
            "raw_arrest": -float(r[a_genes].mean()),
            "raw_kill": float(r[k_genes].mean()),
            "naive_global_shift": float((r[axis_genes] - ref_median).abs().mean()),
        })

    if not rows:
        raise ValueError("No cell lines matched; check naming conventions.")

    out = pd.DataFrame(rows).drop_duplicates("line_key")
    receipt = DataReceipt(
        source=source,
        n_input_rows=len(unique_lines),
        n_output_rows=len(out),
        sha256=sha256,
        details={
            "n_model_name_collisions": len(collisions),
            "collisions_sample": sorted(collisions)[:5],
            "n_expr_before_default_filter": n_expr_before,
            "n_expr_after_default_filter": n_expr_default,
            "n_dup_model_ids_dropped": n_dup_model,
            "n_arrest_genes": len(a_genes),
            "n_kill_genes": len(k_genes),
            "unmatched_lines": unmatched,
        },
    )
    return out, receipt


def build_mutation_matrix(
    mut_df: pd.DataFrame,
    model_ids: Iterable[object],
    genes: Sequence[str],
    source: str = "in_memory_mutations",
    sha256: str | None = None,
) -> tuple[pd.DataFrame, DataReceipt]:
    """Build binary non-silent mutation flags `mut_<GENE>` for models present in the mutation table."""
    for col in ("ModelID", "HugoSymbol"):
        if col not in mut_df.columns:
            raise ValueError(f"mutation table lacks '{col}'")

    model_id_list = list(model_ids)
    has_data = set(mut_df["ModelID"])
    m = mut_df
    if "VariantInfo" in m.columns:
        m = m[~m["VariantInfo"].astype(str).str.upper().str.contains("SILENT")]

    gene_list = [g.upper() for g in genes]
    m = m[m["HugoSymbol"].str.upper().isin(gene_list)]
    flags = pd.crosstab(m["ModelID"], m["HugoSymbol"].str.upper()).clip(upper=1)
    ids = [i for i in model_id_list if i in has_data]
    flags = flags.reindex(index=ids, columns=gene_list, fill_value=0).astype(float)
    flags.columns = [f"mut_{g}" for g in gene_list]
    flags["model_id"] = flags.index
    out = flags.reset_index(drop=True)

    receipt = DataReceipt(
        source=source,
        n_input_rows=len(model_id_list),
        n_output_rows=len(out),
        sha256=sha256,
        details={
            "mut_counts": {g: int(out[f"mut_{g}"].sum()) for g in gene_list},
        },
    )
    return out, receipt


# ==============================================================================
# Thin I/O adapters (file reading + SHA-256 + delegation to pure builders)
# ==============================================================================

def sha256_file(path: Path) -> str:
    """Compute SHA-256 digest of a file for reproducibility provenance."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gr(path: Path, sheet: str = "Data") -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=sheet)
    df, r = normalize_gr_df(raw, source=str(path), sha256=sha256_file(path))
    if r.details["n_duplicates_averaged"]:
        print(f"[INFO] Averaging {r.details['n_duplicates_averaged']} duplicate (cell line, drug) GRmax rows.")
    print(f"[1] GR data: {len(df)} records, {r.details['n_lines']} lines, {r.details['n_drugs']} drugs.")
    return df


def load_gmt_axes(gmt_path: Path) -> tuple[list[str], list[str]]:
    return parse_gmt_text(gmt_path.read_text(encoding="utf-8"))


def load_ccle_features(
    line_names,
    expr_path: Path,
    model_path: Path,
    arrest_genes: list[str] | None = None,
    kill_genes: list[str] | None = None,
) -> pd.DataFrame:
    model_df = pd.read_csv(model_path)
    expr_df = pd.read_csv(expr_path)
    df, r = build_ccle_features(
        line_names,
        expr_df,
        model_df,
        arrest_genes,
        kill_genes,
        source=str(expr_path),
        sha256=sha256_file(expr_path),
    )
    if r.details["n_model_name_collisions"]:
        print(
            f"[WARN] {r.details['n_model_name_collisions']} ambiguous stripped names in Model.csv "
            f"(first id kept): {r.details['collisions_sample']}"
        )
    if r.details["n_expr_before_default_filter"] != r.details["n_expr_after_default_filter"]:
        print(
            f"[2] Kept {r.details['n_expr_after_default_filter']}/"
            f"{r.details['n_expr_before_default_filter']} expression rows flagged IsDefaultEntryForModel."
        )
    if r.details["n_dup_model_ids_dropped"]:
        print(f"[WARN] {r.details['n_dup_model_ids_dropped']} duplicate ModelID rows remain after default filtering; keeping the first.")
    print(
        f"[2] Matched {r.n_output_rows}/{r.n_input_rows} cell lines to CCLE "
        f"(axis genes: arrest={r.details['n_arrest_genes']}, kill={r.details['n_kill_genes']})."
    )
    unmatched = r.details["unmatched_lines"]
    if unmatched:
        print(f"    Unmatched ({len(unmatched)}): {unmatched}")
    return df


def load_mutation_matrix(path: Path, model_ids, genes: list[str]) -> pd.DataFrame:
    raw = pd.read_csv(path, usecols=lambda c: c in {"ModelID", "HugoSymbol", "VariantInfo"})
    df, r = build_mutation_matrix(raw, model_ids, genes, source=str(path), sha256=sha256_file(path))
    mut_counts = r.details["mut_counts"]
    print(
        f"[3] Mutation flags for {r.n_output_rows}/{r.n_input_rows} models; "
        + ", ".join(f"{g}={c}" for g, c in mut_counts.items())
    )
    return df
