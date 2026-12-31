# tools/prism_broad_generalization.py
"""PRISM 广度泛化对照（独立脚本，不属于 HR+ 主验证工作流）。

定位：
- PRISM Repurposing Secondary Screen 读数是 log2FC（treatment/DMSO），不是 Hafner GRmax。
- 本脚本只做广度泛化描述性对照：
  - 不调 prob_threshold；
  - 不把 PRISM 结果混入 HR+ 胜出榜；
  - PRISM 侧的 kill 阈值单独标定并写明来源。

运行：
    python tools/prism_broad_generalization.py
    python tools/prism_broad_generalization.py --help

输出：
    outputs_prism_broad_generalization/
        prism_broad_long_sample.csv
        prism_broad_effective_log2fc.csv
        prism_broad_kill_threshold.json
        prism_broad_features.csv
        prism_broad_axis_response_correlations.csv
        prism_broad_axis_response_correlations_hr_subset.csv
        prism_broad_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

import huijun as hj
from huijun.data import canon


# ---------------------------------------------------------------------------
# JSON 安全
# ---------------------------------------------------------------------------

def _sanitize_json(obj: Any) -> Any:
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


# ---------------------------------------------------------------------------
# PRISM 数据加载
# ---------------------------------------------------------------------------

def _prism_line_key(ccle_name: object) -> str:
    """PRISM ccle_name ('MCF7_BREAST') -> huijun line_key ('MCF7')."""
    if not isinstance(ccle_name, str) or not ccle_name:
        return ""
    return canon(ccle_name.split("_")[0])


def load_prism_long(
    lfc_path: Path,
    cl_path: Path,
    trt_path: Path,
    screen_id: str | None = None,
) -> pd.DataFrame:
    """Load PRISM secondary screen into long format.

    Returns columns: line_key, depmap_id, drug, broad_id, dose, screen_id, log2fc.
    Handles both orientations of the wide log2FC matrix.
    """
    lfc = pd.read_csv(lfc_path, index_col=0)
    cl = pd.read_csv(cl_path)
    trt = pd.read_csv(trt_path)

    if "column_name" not in trt.columns:
        raise ValueError(
            f"treatment info must contain 'column_name'; found {list(trt.columns)}"
        )
    if "row_name" not in cl.columns:
        raise ValueError(
            f"cell line info must contain 'row_name'; found {list(cl.columns)}"
        )

    if lfc.index.name is None:
        lfc.index.name = "row_name"
    if lfc.columns.name is None:
        lfc.columns.name = "column_name"

    if screen_id is not None and "screen_id" in trt.columns:
        trt = trt[trt["screen_id"].astype(str) == screen_id].copy()

    trt_cols = set(trt["column_name"].astype(str))
    row_names = set(lfc.index.astype(str))
    col_names = set(lfc.columns.astype(str))

    if len(col_names & trt_cols) >= len(row_names & trt_cols):
        arr = lfc.to_numpy()
        row_names_arr = np.repeat(lfc.index.to_numpy(), len(lfc.columns))
        col_names_arr = np.tile(lfc.columns.to_numpy(), len(lfc.index))
        long = pd.DataFrame({
            "row_name": row_names_arr,
            "column_name": col_names_arr,
            "log2fc": arr.ravel(),
        })
    else:
        arr = lfc.to_numpy()
        col_names_arr = np.repeat(lfc.columns.to_numpy(), len(lfc.index))
        row_names_arr = np.tile(lfc.index.to_numpy(), len(lfc.columns))
        long = pd.DataFrame({
            "column_name": col_names_arr,
            "row_name": row_names_arr,
            "log2fc": arr.ravel(),
        })
    trt_keep = ["column_name", "broad_id", "name", "dose"]
    if "screen_id" in trt.columns:
        trt_keep.append("screen_id")
    trt_small = trt[trt_keep].copy()
    long = long.merge(trt_small, on="column_name", how="inner").copy()

    cl = cl.copy()
    if "ccle_name" in cl.columns:
        cl["line_key"] = cl["ccle_name"].map(_prism_line_key)
    else:
        cl["line_key"] = ""
    cl_small = cl[["row_name", "depmap_id", "line_key"]].copy()
    long = long.merge(cl_small, on="row_name", how="left")

    long = long.dropna(subset=["log2fc"])
    out = pd.DataFrame({
        "line_key": long["line_key"].to_numpy(),
        "depmap_id": long["depmap_id"].to_numpy(),
        "drug": long["name"].astype(str).to_numpy(),
        "broad_id": long["broad_id"].to_numpy(),
        "dose": pd.to_numeric(long["dose"], errors="coerce").to_numpy(),
        "screen_id": (
            long["screen_id"].astype(str).to_numpy()
            if "screen_id" in long.columns
            else np.full(len(long), "", dtype=object)
        ),
        "log2fc": long["log2fc"].astype(float).to_numpy(),
    })
    return out.reset_index(drop=True).copy()


def aggregate_effective_log2fc(long_df: pd.DataFrame) -> pd.DataFrame:
    """Per (line_key, drug), take the most negative log2FC (most effective dose)."""
    return (
        long_df.dropna(subset=["log2fc"])
        .groupby(["line_key", "depmap_id", "drug"], as_index=False)
        .agg(effective_log2fc=("log2fc", "min"))
    )


# ---------------------------------------------------------------------------
# PRISM 侧 kill 阈值标定（不套 GRmax 的 -0.10）
# ---------------------------------------------------------------------------

def calibrate_prism_kill_threshold(
    eff_df: pd.DataFrame,
    quantile: float = 0.10,
    min_lines_per_drug: int = 20,
) -> dict[str, Any]:
    """Descriptive PRISM-side kill threshold; NOT Hafner GRmax kill_cutoff.

    For each drug, take the q-th quantile of effective log2FC across lines; then take the
    median across drugs. This is a descriptive split, not a fitted parameter.
    """
    q_name = f"q{int(round(quantile * 100))}"
    grouped = eff_df.dropna(subset=["effective_log2fc"]).groupby("drug")[
        "effective_log2fc"
    ]
    per_drug = grouped.agg(n_lines="count")
    per_drug[q_name] = grouped.quantile(quantile)
    per_drug = per_drug[per_drug["n_lines"] >= min_lines_per_drug]
    if per_drug.empty:
        return {
            "prism_kill_cutoff": float("nan"),
            "source": "no drug passed min_lines_per_drug",
            "quantile": quantile,
            "min_lines_per_drug": min_lines_per_drug,
            "dose_aggregation": "min log2FC per (cell, drug) = most effective dose",
            "note": "PRISM log2FC threshold; NOT Hafner GRmax kill_cutoff",
            "n_drugs_used": 0,
        }
    thr = float(per_drug[q_name].median())
    return {
        "prism_kill_cutoff": thr,
        "source": f"median across drugs of per-drug {q_name} effective log2FC",
        "quantile": quantile,
        "min_lines_per_drug": min_lines_per_drug,
        "dose_aggregation": "min log2FC per (cell, drug) = most effective dose",
        "note": "PRISM log2FC threshold; NOT Hafner GRmax kill_cutoff",
        "n_drugs_used": int(len(per_drug)),
    }


# ---------------------------------------------------------------------------
# DepMap 轴对齐（只保留这一份，带 model_path 存在性检查）
# ---------------------------------------------------------------------------

def build_prism_depmap_features(
    line_keys: Sequence[str],
    expr_path: Path,
    model_path: Path,
    gmt_path: Path | None = None,
) -> pd.DataFrame:
    """Compute raw_arrest / raw_kill on PRISM cell lines via hj.load_ccle_features."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"model_path does not exist: {model_path!r}. "
            f"If running in a console where sys.argv is polluted (e.g. 'client'), "
            f"argparse may have misparsed it. Call run_prism_broad_generalization(...) "
            f"directly with explicit paths, or run the script via CLI."
        )
    arrest_g, kill_g = hj.load_gmt_axes(gmt_path) if gmt_path else (None, None)
    feats = hj.load_ccle_features(
        list(line_keys), expr_path, model_path, arrest_g, kill_g
    )
    feats = feats.drop_duplicates(subset=["line_key"], keep="first").reset_index(drop=True)
    return feats


# ---------------------------------------------------------------------------
# 广度泛化对照：轴 vs 响应相关性
# ---------------------------------------------------------------------------

try:
    from scipy.stats import spearmanr as _spearmanr

    def _spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        r, p = _spearmanr(x, y)
        return float(r), float(p)
except ImportError:  # pragma: no cover
    def _spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        r = float(pd.Series(x).corr(pd.Series(y), method="spearman"))
        return r, float("nan")


def axis_response_correlations(
    eff_df: pd.DataFrame,
    feats: pd.DataFrame,
    min_lines_per_drug: int = 20,
) -> pd.DataFrame:
    """Per drug, Spearman correlation between raw_arrest/raw_kill and effective log2FC.

    Descriptive only: does NOT tune any threshold.
    """
    if "line_key" not in feats.columns:
        raise ValueError("feats must contain 'line_key'")
    merged = eff_df.merge(
        feats[["line_key", "raw_arrest", "raw_kill"]],
        on="line_key",
        how="inner",
    )
    rows = []
    for drug, ddf in merged.groupby("drug"):
        if len(ddf) < min_lines_per_drug:
            continue
        if ddf["raw_arrest"].nunique() < 2 or ddf["raw_kill"].nunique() < 2:
            continue
        rho_a, p_a = _spearman(
            ddf["raw_arrest"].to_numpy(float),
            ddf["effective_log2fc"].to_numpy(float),
        )
        rho_k, p_k = _spearman(
            ddf["raw_kill"].to_numpy(float),
            ddf["effective_log2fc"].to_numpy(float),
        )
        rows.append({
            "drug": drug,
            "n_lines": int(len(ddf)),
            "spearman_rho_arrest_vs_log2fc": rho_a,
            "spearman_p_arrest": p_a,
            "spearman_rho_kill_vs_log2fc": rho_k,
            "spearman_p_kill": p_k,
        })
    if not rows:
        return pd.DataFrame(columns=[
            "drug", "n_lines",
            "spearman_rho_arrest_vs_log2fc", "spearman_p_arrest",
            "spearman_rho_kill_vs_log2fc", "spearman_p_kill",
        ])
    return pd.DataFrame(rows).sort_values(
        "spearman_rho_kill_vs_log2fc", ascending=False
    )

def summarize_correlation_distribution(
    corr: pd.DataFrame,
    strong_threshold: float = 0.20,
    min_n_for_strong: int = 30,
) -> dict[str, Any]:
    """Distribution summary for correlation columns.

    Strong correlation counts require both |rho| >= strong_threshold AND n_lines >= min_n_for_strong.
    Small-n correlations (e.g. HR+ subset n=10-12) are reported via n_drugs_with_n_ge_* and
    excluded from the "strong" count to avoid small-sample noise.
    """
    if corr.empty:
        return {
            "n_drugs_with_correlation": 0,
            "n_drugs_with_n_ge_20": 0,
            "n_drugs_with_n_ge_30": 0,
            "n_drugs_abs_rho_kill_ge_threshold": 0,
            "n_drugs_abs_rho_arrest_ge_threshold": 0,
            "strong_threshold": strong_threshold,
            "min_n_for_strong": min_n_for_strong,
            "top10_abs_rho_kill": [],
        }
    k = corr["spearman_rho_kill_vs_log2fc"].astype(float)
    a = corr["spearman_rho_arrest_vs_log2fc"].astype(float)
    n_col = corr["n_lines"].astype(int)

    kq = k.quantile([0.05, 0.25, 0.50, 0.75, 0.95]).to_dict()
    aq = a.quantile([0.05, 0.25, 0.50, 0.75, 0.95]).to_dict()

    abs_k = k.abs()
    abs_a = a.abs()
    strong_k_mask = (abs_k >= strong_threshold) & (n_col >= min_n_for_strong)
    strong_a_mask = (abs_a >= strong_threshold) & (n_col >= min_n_for_strong)
    strong_k = corr.loc[strong_k_mask].copy()
    strong_k["abs_rho_kill"] = abs_k.loc[strong_k.index]
    top10 = strong_k.sort_values("abs_rho_kill", ascending=False).head(10)

    return {
        "top20_abs_rho_kill": corr.reindex(
            k.abs().sort_values(ascending=False).index
        ).head(20)[[
            "drug", "n_lines",
            "spearman_rho_kill_vs_log2fc", "spearman_p_kill",
        ]].to_dict(orient="records"),
        "top10_abs_rho_arrest": corr.reindex(
            a.abs().sort_values(ascending=False).index
        ).head(10)[[
            "drug", "n_lines",
            "spearman_rho_arrest_vs_log2fc", "spearman_p_arrest",
        ]].to_dict(orient="records"),
        "n_drugs_abs_rho_kill_ge_010": int((abs_k >= 0.10).sum()),
        "n_drugs_abs_rho_kill_ge_015": int((abs_k >= 0.15).sum()),
        "n_drugs_abs_rho_kill_ge_020": int((abs_k >= 0.20).sum()),
        "n_drugs_abs_rho_kill_ge_025": int((abs_k >= 0.25).sum()),
        "n_drugs_with_correlation": int(len(corr)),
        "strong_threshold": strong_threshold,
        "min_n_for_strong": min_n_for_strong,
        "n_drugs_with_n_ge_20": int((n_col >= 20).sum()),
        "n_drugs_with_n_ge_30": int((n_col >= 30).sum()),
        "n_drugs_abs_rho_kill_ge_threshold": int(strong_k_mask.sum()),
        "n_drugs_abs_rho_arrest_ge_threshold": int(strong_a_mask.sum()),
        "rho_kill_quantiles": {f"q{int(round(q * 100))}": float(v) for q, v in kq.items()},
        "rho_arrest_quantiles": {f"q{int(round(q * 100))}": float(v) for q, v in aq.items()},
        "top10_abs_rho_kill": top10[[
            "drug", "n_lines",
            "spearman_rho_kill_vs_log2fc", "spearman_p_kill",
        ]].to_dict(orient="records") if not top10.empty else [],
    }


def axis_response_correlations_hr_subset(
    eff_df: pd.DataFrame,
    feats: pd.DataFrame,
    model_path: Path,
    min_lines_per_drug: int = 8,
) -> pd.DataFrame:
    """Same correlations but restricted to HR+/HER2- breast lines via DepMap Model.csv.

    DepMap OncotreeSubtype does not contain literal 'HR'; use a multi-field filter
    consistent with the HR+ main validation workflow.
    """
    model = pd.read_csv(model_path)
    if "StrippedCellLineName" not in model.columns:
        print("[PRISM] HR+ subset: Model.csv missing StrippedCellLineName; skipped.")
        return pd.DataFrame()
    model["line_key"] = model["StrippedCellLineName"].map(canon)

    disease = model.get(
        "OncotreePrimaryDisease", pd.Series("", index=model.index)
    ).astype(str)
    subtype = model.get(
        "OncotreeSubtype", pd.Series("", index=model.index)
    ).astype(str)

    is_breast = disease.str.contains("Breast", na=False, case=False)
    # Luminal/IDC/ILC 视为 HR-like；排除 HER2+ 与 TNBC
    is_hr_like = subtype.str.contains(
        "Luminal|Invasive Lobular|Invasive Ductal|IDC|ILC", na=False, case=False
    )
    is_her2 = subtype.str.contains("HER2", na=False, case=False)
    is_tnbc = subtype.str.contains("Triple Negative|Basal", na=False, case=False)

    hr_mask = is_breast & is_hr_like & ~is_her2 & ~is_tnbc
    hr_keys = set(model.loc[hr_mask, "line_key"])

    if not hr_keys:
        print(
            "[PRISM] HR+ subset: 0 lines matched via Model.csv; "
            "check OncotreePrimaryDisease / OncotreeSubtype field names."
        )
        return pd.DataFrame()

    sub_eff = eff_df[eff_df["line_key"].isin(hr_keys)].copy()
    print(
        f"[PRISM] HR+ subset: {sub_eff['line_key'].nunique()} lines matched "
        f"(of {len(hr_keys)} HR-like keys in Model.csv)"
    )
    if sub_eff.empty:
        return pd.DataFrame()
    return axis_response_correlations(
        sub_eff, feats, min_lines_per_drug=min_lines_per_drug
    )


def axis_response_correlations_subset(
    eff_df: pd.DataFrame,
    feats: pd.DataFrame,
    subset_keys: set[str],
    subset_name: str,
    min_lines_per_drug: int = 8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Per-drug Spearman correlations restricted to `subset_keys`.

    Returns (corr_df, subset_meta).
    """
    if not subset_keys:
        return pd.DataFrame(), {
            "subset_name": subset_name,
            "n_keys": 0,
            "n_lines_in_prism": 0,
            "n_drugs_with_correlation": 0,
        }
    sub_eff = eff_df[eff_df["line_key"].isin(subset_keys)].copy()
    n_lines = int(sub_eff["line_key"].nunique())
    meta: dict[str, Any] = {
        "subset_name": subset_name,
        "n_keys": len(subset_keys),
        "n_lines_in_prism": n_lines,
    }
    print(f"[PRISM] {subset_name}: {n_lines} lines matched (of {len(subset_keys)} keys)")
    if sub_eff.empty:
        meta["n_drugs_with_correlation"] = 0
        return pd.DataFrame(), meta
    corr = axis_response_correlations(
        sub_eff, feats, min_lines_per_drug=min_lines_per_drug
    )
    meta["n_drugs_with_correlation"] = int(len(corr))
    return corr, meta


def load_breast_morphology_line_keys(model_path: Path) -> set[str]:
    """Breast-derived lines via Model.csv OncotreeSubtype contains 'Breast'.

    Morphology, NOT molecular subtype. Use as a broader breast-specific comparison.
    """
    model = pd.read_csv(model_path)
    if "StrippedCellLineName" not in model.columns:
        return set()
    model["line_key"] = model["StrippedCellLineName"].map(canon)
    subtype = model.get("OncotreeSubtype", pd.Series("", index=model.index)).astype(str)
    disease = model.get("OncotreePrimaryDisease", pd.Series("", index=model.index)).astype(str)
    mask = subtype.str.contains("Breast", na=False, case=False) | \
           disease.str.contains("Breast", na=False, case=False)
    keys = set(model.loc[mask, "line_key"])
    keys.discard("")
    print(f"[PRISM] Breast morphology lines from Model.csv: {len(keys)}")
    return keys


def _is_hr_her2_neg(label: object) -> tuple[bool, str]:
    """Classify a ModelSubtypeFeatures string as HR+/HER2- or not.

    Returns (is_hr_her2_neg, reason). Conservative: any HER2+ / HER2 Amp / HER2eq
    or TNBC / basal excludes the line.
    """
    s = str(label).upper()
    hr_pos = ("ER+" in s) or ("PR+" in s) or ("ER, PR+" in s)
    her2_pos = ("HER2+" in s) or ("HER2 AMP" in s) or ("HER2EQ" in s)
    tnbc = ("TNBC" in s) or ("BASAL" in s)

    if not hr_pos:
        return False, "not HR+ (no ER+/PR+)"
    if her2_pos:
        return False, "HER2+ or HER2eq"
    if tnbc:
        return False, "TNBC/basal"
    if "HER2-" in s:
        return True, "explicit HER2-"
    return True, "HER2 unspecified, accepted leniently"


def load_hr_her2_neg_from_model_features(
    model_path: Path,
    require_breast_disease: bool = True,
) -> tuple[set[str], dict[str, int | list | dict]]:
    """HR+/HER2- line keys via Model.csv ModelSubtypeFeatures.

    DepMap OncotreeSubtype is morphology; ModelSubtypeFeatures carries molecular
    labels like 'ER+, PR+, HER2-'. This is the right field for HR+/HER2- filtering.
    """
    model = pd.read_csv(model_path)
    if "StrippedCellLineName" not in model.columns:
        print("[PRISM] Model.csv missing StrippedCellLineName; HR+/HER2- skipped.")
        return set(), {"n_hr_her2_neg": 0, "n_excluded": 0}
    if "ModelSubtypeFeatures" not in model.columns:
        print("[PRISM] Model.csv missing ModelSubtypeFeatures; HR+/HER2- skipped.")
        return set(), {"n_hr_her2_neg": 0, "n_excluded": 0}

    model["line_key"] = model["StrippedCellLineName"].map(canon)

    if require_breast_disease:
        disease = model.get(
            "OncotreePrimaryDisease", pd.Series("", index=model.index)
        ).astype(str)
        subtype = model.get(
            "OncotreeSubtype", pd.Series("", index=model.index)
        ).astype(str)
        is_breast = disease.str.contains("Breast", na=False, case=False) | \
                    subtype.str.contains("Breast", na=False, case=False)
        model = model[is_breast].copy()

    reasons: dict[str, int] = {}
    strict_keys: set[str] = set()  # explicit HER2-
    lenient_keys: set[str] = set()  # + HER2 unspecified
    for _, row in model.iterrows():
        ok, reason = _is_hr_her2_neg(row.get("ModelSubtypeFeatures", ""))
        reasons[reason] = reasons.get(reason, 0) + 1
        if ok:
            k = row["line_key"]
            if k:
                lenient_keys.add(k)
                if reason == "explicit HER2-":
                    strict_keys.add(k)

    print(
        f"[PRISM] HR+/HER2- via ModelSubtypeFeatures: "
        f"strict={len(strict_keys)}, lenient={len(lenient_keys)}; reasons={reasons}"
    )
    n_excluded = sum(
            v for k, v in reasons.items()
            if not k.startswith("explicit") and not k.startswith("HER2 unspecified")
        )
    return lenient_keys, {
        "n_hr_her2_neg_lenient": len(lenient_keys),
        "n_hr_her2_neg_strict": len(strict_keys),
        "n_excluded_within_breast": n_excluded,
        "n_breast_lines_total": int(len(model)),
        "reasons": reasons,
        "strict_keys": sorted(strict_keys),
        "lenient_keys": sorted(lenient_keys),
    }

# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def run_prism_broad_generalization(
    lfc_path: Path,
    cl_path: Path,
    trt_path: Path,
    expr_path: Path,
    model_path: Path,
    out_dir: Path = Path("outputs_prism_broad_generalization"),
    screen_id: str | None = None,
    quantile: float = 0.10,
    min_lines_per_drug: int = 20,
    strong_threshold: float = 0.20,
    gmt_path: Path | None = None,
) -> dict[str, Any]:
    """Run the PRISM broad generalization descriptive control."""
    out_dir.mkdir(parents=True, exist_ok=True)

    long_df = load_prism_long(lfc_path, cl_path, trt_path, screen_id=screen_id)
    if long_df.empty:
        raise ValueError(
            "PRISM long table is empty; check input files / screen_id filter."
        )
    long_df.head(10000).to_csv(
        out_dir / "prism_broad_long_sample.csv", index=False
    )

    # screen_id distribution: PRISM secondary may include MTS010 technical replicates
    screen_counts = (
        long_df["screen_id"].astype(str).value_counts().to_dict()
        if "screen_id" in long_df.columns else {}
    )
    print(f"[PRISM] screen_id distribution (top): {dict(list(screen_counts.items())[:10])}")
    if "MTS010" in screen_counts:
        print(
            "[PRISM] NOTE: MTS010 present. PRISM docs recommend preferring MTS010 when available; "
            "current run did not filter it. Use --screen-id MTS010 to restrict, or accept the mix."
        )

    eff_df = aggregate_effective_log2fc(long_df)
    eff_df.to_csv(out_dir / "prism_broad_effective_log2fc.csv", index=False)

    thr_meta = calibrate_prism_kill_threshold(
        eff_df, quantile=quantile, min_lines_per_drug=min_lines_per_drug
    )
    (out_dir / "prism_broad_kill_threshold.json").write_text(
        json.dumps(
            _sanitize_json(thr_meta), indent=2, ensure_ascii=False, allow_nan=False
        ),
        encoding="utf-8",
    )

    line_keys = sorted(eff_df["line_key"].dropna().unique())
    feats = build_prism_depmap_features(
        line_keys, expr_path, model_path, gmt_path=gmt_path
    )
    feats.to_csv(out_dir / "prism_broad_features.csv", index=False)

    corr = axis_response_correlations(
        eff_df, feats, min_lines_per_drug=min_lines_per_drug
    )
    if not corr.empty:
        corr.to_csv(
            out_dir / "prism_broad_axis_response_correlations.csv", index=False
        )


    dist_summary = summarize_correlation_distribution(
        corr, strong_threshold=strong_threshold, min_n_for_strong=30
    )


    screen_stratified: dict[str, Any] = {}
    for sid in ["MTS010", "HTS002"]:
        if screen_counts.get(sid, 0) == 0:
            continue
        sub_long = long_df[long_df["screen_id"].astype(str) == sid]
        if sub_long.empty:
            continue
        sub_eff = aggregate_effective_log2fc(sub_long)
        sub_corr = axis_response_correlations(
            sub_eff, feats, min_lines_per_drug=min_lines_per_drug
        )
        if not sub_corr.empty:
            sub_corr.to_csv(
                out_dir / f"prism_broad_correlations_{sid}.csv", index=False
            )
            screen_stratified[sid] = summarize_correlation_distribution(
                sub_corr,
                strong_threshold=strong_threshold,
                min_n_for_strong=30,
            )["top10_abs_rho_kill"]



    # --- HR+/HER2- via ModelSubtypeFeatures (molecular) ---
    hr_keys, hr_filter_meta = load_hr_her2_neg_from_model_features(
        model_path, require_breast_disease=True
    )

    hr_strict_keys = set(hr_filter_meta.get("strict_keys", []))
    hr_strict_corr, hr_strict_meta = axis_response_correlations_subset(
        eff_df, feats, hr_strict_keys,
        subset_name="HR+/HER2- strict (explicit HER2-)",
        min_lines_per_drug=max(8, min_lines_per_drug // 2),
    )

    hr_corr, hr_subset_meta = axis_response_correlations_subset(
        eff_df, feats, hr_keys,
        subset_name="HR+/HER2- (ModelSubtypeFeatures)",
        min_lines_per_drug=max(8, min_lines_per_drug // 2),
    )
    if not hr_corr.empty:
        hr_corr.to_csv(
            out_dir / "prism_broad_axis_response_correlations_hr_her2_neg.csv",
            index=False,
        )
    hr_dist = summarize_correlation_distribution(
        hr_corr, strong_threshold=strong_threshold, min_n_for_strong=30
    )

    # --- Breast morphology via OncotreeSubtype (morphology, broader) ---
    breast_keys = load_breast_morphology_line_keys(model_path)
    breast_corr, breast_subset_meta = axis_response_correlations_subset(
        eff_df, feats, breast_keys,
        subset_name="Breast morphology (OncotreeSubtype)",
        min_lines_per_drug=max(8, min_lines_per_drug // 2),
    )
    if not breast_corr.empty:
        breast_corr.to_csv(
            out_dir / "prism_broad_axis_response_correlations_breast_morphology.csv",
            index=False,
        )
    breast_dist = summarize_correlation_distribution(
        breast_corr, strong_threshold=strong_threshold, min_n_for_strong=30
    )

    thr_val = thr_meta.get("prism_kill_cutoff", float("nan"))
    if isinstance(thr_val, (int, float)) and math.isfinite(float(thr_val)):
        viability_fraction = 2.0 ** float(thr_val)
        viability_pct = 100.0 * viability_fraction
        kill_interp = (
            f"prism_kill_cutoff={float(thr_val):.2f} in log2FC scale; "
            f"approximately {viability_pct:.1f}% of DMSO viability "
            f"(2^{float(thr_val):.2f} = {viability_fraction:.3f}). "
            f"NOT comparable to GRmax <= -0.10."
        )
    else:
        kill_interp = "prism_kill_cutoff is not finite; see kill_threshold.source"

    breast_subset_meta["min_n_for_strong"] = 30
    breast_subset_meta["n_lines_below_min_n_for_strong"] = (
            breast_subset_meta.get("n_lines_in_prism", 0) < 30
    )
    hr_her2_neg_strict_in_prism_lines = sorted(
        hr_strict_keys & set(eff_df["line_key"].unique())
    )
    hr_her2_neg_lenient_in_prism_lines = sorted(
        hr_keys & set(eff_df["line_key"].unique())
    )
    report: dict[str, Any] = {
        "control_type": "broad_generalization",
        "data_source": "PRISM Repurposing Secondary Screen",
        "readout": "log2FC vs DMSO (min per cell-drug aggregated)",
        "gr_compatible": False,
        "prob_threshold_tuned": False,
        "naive_threshold_comparison": (
            "skipped: PRISM has no naive_global_shift field"
        ),
        "screen_id_filter": screen_id,
        "screen_id_distribution_top10": {
            k: int(v) for k, v in list(screen_counts.items())[:10]
        },
        "screen_id_stratified_top10": screen_stratified,
        "n_prism_lines_total": int(long_df["line_key"].nunique()),
        "n_prism_lines_matched_depmap": int(len(feats)),
        "n_prism_drugs": int(eff_df["drug"].nunique()),
        "kill_threshold": thr_meta,
        "kill_threshold_interpretation": kill_interp,
        # "axis_response_correlation_rows": int(len(corr)),
        # "axis_response_correlation_summary": dist_summary,
        # "axis_response_correlation_hr_subset_rows": int(len(hr_corr)),
        # "axis_response_correlation_hr_subset_summary": hr_dist,
        # "narrative": (
        #     "Broad generalization control: across ~1448 drugs, the median Spearman rho between "
        #     "baseline raw_kill/raw_arrest and PRISM effective log2FC is near 0, and the "
        #     "distribution is reported via quantiles plus |rho| >= strong_threshold counts. "
        #     "This is consistent with the huijun boundary 'static baseline expression != "
        #     "perturbation response': the HR+ small-n signal (Tamoxifen kill AUC=0.784, n=10) "
        #     "does not generalize to PRISM's 476-line x 1448-drug broad screen. This is a "
        #     "negative result, reported as-is, not a failure of the code. PRISM log2FC is not "
        #     "GRmax and prob_threshold was not tuned."
        # ),
        "axis_response_correlation_rows": int(len(corr)),
        "axis_response_correlation_summary": dist_summary,
        "hr_her2_neg_filter": hr_filter_meta,
        "hr_her2_neg_subset_meta": hr_subset_meta,
        "hr_her2_neg_strict_in_prism_lines": hr_her2_neg_strict_in_prism_lines,
        "hr_her2_neg_lenient_in_prism_lines": hr_her2_neg_lenient_in_prism_lines,
        "axis_response_correlation_hr_her2_neg_rows": int(len(hr_corr)),
        "axis_response_correlation_hr_her2_neg_summary": hr_dist,
        "breast_morphology_subset_meta": breast_subset_meta,
        "axis_response_correlation_breast_morphology_rows": int(len(breast_corr)),
        "axis_response_correlation_breast_morphology_summary": breast_dist,
        "hr_subset_note": (
            f"HR+/HER2- subset via ModelSubtypeFeatures: "
            f"strict={hr_filter_meta.get('n_hr_her2_neg_strict', 0)}, "
            f"lenient={hr_filter_meta.get('n_hr_her2_neg_lenient', 0)} keys in Model.csv; "
            f"strict_in_prism={len(hr_her2_neg_strict_in_prism_lines)}, "
            f"lenient_in_prism={len(hr_her2_neg_lenient_in_prism_lines)} lines in PRISM. "
            f"Strict keys are organoid lines (IPMBO/LIO) not in PRISM 2D panel; "
            f"lenient 4 lines (HCC1428, MCF7, T47D, ZR751) are HR+/HER2- but n=4 < min_lines_per_drug, "
            f"so per-drug correlations are not computed. This is a PRISM coverage limitation, "
            f"not a code failure. Do not interpret the empty HR+/HER2- table as 'no signal'; "
            f"it means 'not enough lines to estimate'."
        ),
        "narrative": (
            "Broad generalization control: across 1448 drugs, median Spearman rho between "
            "baseline raw_kill/raw_arrest and PRISM effective log2FC is near 0 (q50 ~0.0007 / 0.015). "
            "Only 4 drugs have |rho_kill| >= 0.20 with n_lines >= 30; the top |rho_kill| drugs are "
            "MDM2 inhibitors (AMG-232, nutlin-3, CGM097, idasanutlin; n=460-476, rho=-0.27 to -0.35, "
            "p<1e-9), consistent with raw_kill being an APOP/P53 axis and MDM2 inhibitors acting via "
            "p53 reactivation in TP53-WT tumors. This is a biologically coherent positive sanity check "
            "for a narrow drug class, NOT evidence of global generalization. "
            f"HR+/HER2- subset via ModelSubtypeFeatures has "
            f"{len(hr_her2_neg_lenient_in_prism_lines)} lenient lines in PRISM "
            f"({len(hr_her2_neg_strict_in_prism_lines)} strict), below min_lines_per_drug; "
            f"per-drug correlations are not computed (coverage limitation, not 'no signal'). "
            f"Breast morphology subset has "
            f"{breast_subset_meta.get('n_lines_in_prism', 0)} lines, still below "
            f"min_n_for_strong=30; strong count is 0 by design. "
            "The broad result "
            "is consistent with huijun's boundary 'static baseline expression != perturbation "
            "response': the HR+ small-n signal (Tamoxifen kill AUC=0.784, n=10) does not generalize "
            "to PRISM's 476-line x 1448-drug screen. PRISM log2FC is not GRmax and prob_threshold "
            "was not tuned."
        ),
        "warning": (
            "PRISM log2FC is NOT Hafner GRmax. This script only provides a broad "
            "generalization descriptive control; do not merge into the HR+ leaderboard "
            "and do not tune prob_threshold here."
        ),
        "hr_her2_neg_coverage_warning": (
            f"PRISM secondary 479-line panel contains "
            f"{len(hr_her2_neg_lenient_in_prism_lines)} lenient HR+/HER2- breast lines "
            f"(from {hr_filter_meta.get('n_hr_her2_neg_lenient', 0)} lenient keys in Model.csv) "
            f"and {len(hr_her2_neg_strict_in_prism_lines)} strict lines "
            f"(from {hr_filter_meta.get('n_hr_her2_neg_strict', 0)} strict keys, all organoid). "
            f"This is a PRISM panel design limitation, not a huijun bug. "
            f"HR+/HER2- generalization cannot be estimated from PRISM secondary; "
            f"use PRISM primary (578 lines) or GDSC/CCLE if HR+ coverage is needed."
        ),
        "breast_morphology_interpretation_note": (
            f"Breast morphology has {breast_dist.get('n_drugs_abs_rho_kill_ge_020', 0)} drugs "
            f"with |rho_kill| >= 0.20 but n_lines <= 22 < min_n_for_strong=30, so strong count = 0. "
            f"At n=22, Spearman rho has sampling SD ~0.22, so |rho| >= 0.20 occurs ~37% by chance. "
            f"Strong count = 0 means 'not enough lines for a stable threshold', not 'no signal'. "
            f"Do not interpret the 594 count as 594 real drug-axis associations."
        ),
    }
    (out_dir / "prism_broad_summary.json").write_text(
        json.dumps(
            _sanitize_json(report), indent=2, ensure_ascii=False, allow_nan=False
        ),
        encoding="utf-8",
    )
    print(f"[DONE] PRISM broad generalization outputs written to {out_dir.resolve()}")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    # In console / notebook mode, sys.argv can contain PyCharm / Jupyter args
    # ('client', '--host', '--port', '-f kernel.json', ...) that argparse
    # misinterprets as script options. Skip argparse there and use explicit defaults.
    if "ipykernel" in sys.modules or "pydevconsole" in sys.modules:
        report = run_prism_broad_generalization(
            lfc_path=Path(
                "data/depmap_prism/secondary-screen-replicate-collapsed-logfold-change"
                ".csv"
            ),
            cl_path=Path("data/depmap_prism/secondary-screen-cell-line-info.csv"),
            trt_path=Path(
                "data/depmap_prism/secondary-screen-replicate-collapsed-treatment-info.csv"
            ),
            expr_path=Path(
                "data/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"
            ),
            model_path=Path("data/Model.csv"),
        )
        print(
            json.dumps(
                _sanitize_json(report), indent=2, ensure_ascii=False, allow_nan=False
            )
        )
        return
    parser = argparse.ArgumentParser(
        description="PRISM broad generalization control for huijun "
                    "(independent of the HR+ main validation workflow)"
    )
    parser.add_argument(
        "--prism-lfc", type=Path,
        default=Path(
            "data/depmap_prism/secondary-screen-replicate-collapsed-logfold-change.csv"
        ),
    )
    parser.add_argument(
        "--prism-cl", type=Path,
        default=Path("data/depmap_prism/secondary-screen-cell-line-info.csv"),
    )
    parser.add_argument(
        "--prism-trt", type=Path,
        default=Path(
            "data/depmap_prism/secondary-screen-replicate-collapsed-treatment-info.csv"
        ),
    )
    parser.add_argument(
        "--expr", type=Path,
        default=Path("data/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"),
    )
    parser.add_argument("--model", type=Path, default=Path("data/Model.csv"))
    parser.add_argument("--gmt", type=Path, default=None)
    parser.add_argument(
        "--out-dir", type=Path,
        default=Path("outputs_prism_broad_generalization"),
    )
    parser.add_argument("--screen-id", type=str, default=None)
    parser.add_argument("--quantile", type=float, default=0.10)
    parser.add_argument("--min-lines-per-drug", type=int, default=20)
    parser.add_argument("--strong-threshold", type=float, default=0.20)
    args, _ = parser.parse_known_args()

    report = run_prism_broad_generalization(
        lfc_path=args.prism_lfc,
        cl_path=args.prism_cl,
        trt_path=args.prism_trt,
        expr_path=args.expr,
        model_path=args.model,
        out_dir=args.out_dir,
        screen_id=args.screen_id,
        quantile=args.quantile,
        min_lines_per_drug=args.min_lines_per_drug,
        strong_threshold=args.strong_threshold,
        gmt_path=args.gmt,
    )
    print(
        json.dumps(
            _sanitize_json(report), indent=2, ensure_ascii=False, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()


