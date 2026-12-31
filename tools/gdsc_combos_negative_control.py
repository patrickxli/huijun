# tools/gdsc_combos_negative_control.py
"""GDSC Combos 组合机制负向对照（独立脚本，不属于 HR+ / PRISM 工作流）。

定位：
- GDSC Combos 是锚定式 7x7 组合矩阵，读数是协同孔计数 / MaxE 增益，不是 GRmax。
- 本脚本只做描述性负向对照：在同一批细胞系和药物对上，对比
  (a) GDSC2 单药 AUC 命中率 与
  (b) GDSC Combos 组合协同率
  的落差，展示 "单药覆盖 != 联合协同"。

硬边界：
- 不调 prob_threshold；
- 不把组合协同混入 HR+ 或 PRISM 胜出榜；
- 单药 AUC 阈值是描述性分位，不是拟合参数；
- Bliss_synergistic_wells 是 0..49 孔计数，不能直接 >0 当二元协同。

只读取 .csv 文件（不读 .csv.gz）：
    data/gdsc_combos/gdsc-007_matrix_results.csv
    data/gdsc_combos/gdsc-008_matrix_results.csv
    data/gdsc_combos/gdsc-009_matrix_results.csv
    data/gdsc_combos/gdsc-010_matrix_results.csv
    data/gdsc_combos/sandpiper-01_matrix_results.csv
    data/gdsc_combos/GDSC2_fitted_dose_response_27Oct23.xlsx

运行：
    python tools/gdsc_combos_negative_control.py
    python tools/gdsc_combos_negative_control.py --help
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from huijun.data import canon


# ---------------------------------------------------------------------------
# JSON 安全
# ---------------------------------------------------------------------------

def _sanitize_json(obj: Any) -> Any:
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
# 通用读取
# ---------------------------------------------------------------------------

def _read_table_auto(path: Path) -> pd.DataFrame:
    """Read a .csv that may actually be comma or tab separated."""
    if not path.exists():
        raise FileNotFoundError(f"file not found: {path}")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    df = pd.read_csv(path, low_memory=False)
    if df.shape[1] == 1:
        header = str(df.columns[0])
        if "\t" in header:
            df = pd.read_csv(path, sep="\t", low_memory=False)
        elif ";" in header:
            df = pd.read_csv(path, sep=";", low_memory=False)
    return df


def _to_nullable_int(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    return x.round().astype("Int64")


def _id_key(x: Any) -> str | None:
    if x is None:
        return None
    try:
        if pd.isna(x):
            return None
    except Exception:
        pass
    try:
        f = float(x)
        if math.isnan(f):
            return None
        return str(int(round(f)))
    except Exception:
        s = str(x).strip()
        return s or None


# ---------------------------------------------------------------------------
# GDSC2 单药
# ---------------------------------------------------------------------------

def _build_cosmic_bridge_maps(
    model_list_path: Path | None,
) -> tuple[dict[str, int], dict[str, int], dict[str, Any]]:
    """Build (sidm -> COSMIC_ID, canon_name -> COSMIC_ID) with conflict guards."""
    meta: dict[str, Any] = {
        "bridge_used": False,
        "bridge_path": str(model_list_path) if model_list_path else None,
        "n_sidm_mapped": 0,
        "n_name_mapped": 0,
        "n_sidm_conflicts_dropped": 0,
        "n_name_conflicts_dropped": 0,
    }
    if model_list_path is None:
        return {}, {}, meta

    m = _read_table_auto(model_list_path)
    need = {"model_id", "COSMIC_ID"}
    if need - set(m.columns):
        raise ValueError(
            f"model_list missing columns {sorted(need - set(m.columns))}; "
            f"found {list(m.columns)}"
        )

    m = m.copy()
    m["sidm"] = m["model_id"].astype(str).str.strip()
    m["cosmic_num"] = pd.to_numeric(m["COSMIC_ID"], errors="coerce")
    m = m[
        m["sidm"].ne("")
        & m["sidm"].ne("nan")
        & m["cosmic_num"].notna()
        & (m["cosmic_num"] > 0)
    ].copy()
    m["cosmic_int"] = m["cosmic_num"].round().astype("Int64")

    # 1. SIDM -> COSMIC_ID（冲突键剔除，避免静默覆盖）
    sidm_pairs = m[["sidm", "cosmic_int"]].drop_duplicates()
    sidm_counts = sidm_pairs.groupby("sidm")["cosmic_int"].nunique()
    bad_sidm = set(sidm_counts[sidm_counts > 1].index)
    sidm_clean = sidm_pairs[~sidm_pairs["sidm"].isin(bad_sidm)]
    sidm_map = {
        str(k): int(v) for k, v in zip(sidm_clean["sidm"], sidm_clean["cosmic_int"])
    }

    # 2. canon(model_name / synonyms) -> COSMIC_ID
    name_rows: list[tuple[str, int]] = []
    name_cols = [c for c in ("model_name", "synonyms") if c in m.columns]
    for _, r in m[name_cols + ["cosmic_int"]].iterrows():
        c_val = int(r["cosmic_int"])
        for col in name_cols:
            raw_val = r[col]
            if pd.isna(raw_val):
                continue
            # synonyms 常见分隔符兼容
            tokens = (
                [raw_val]
                if col == "model_name"
                else [t for sep in (";", "|", ",") for t in str(raw_val).split(sep)]
            ) if False else str(raw_val).replace("|", ";").replace(",", ";").split(";")
            for tok in tokens:
                key = canon(tok)
                if key:
                    name_rows.append((key, c_val))

    name_map: dict[str, int] = {}
    bad_names: set[str] = set()
    if name_rows:
        ndf = pd.DataFrame(name_rows, columns=["key", "cosmic_int"]).drop_duplicates()
        ncounts = ndf.groupby("key")["cosmic_int"].nunique()
        bad_names = set(ncounts[ncounts > 1].index)
        nclean = ndf[~ndf["key"].isin(bad_names)]
        name_map = {str(k): int(v) for k, v in zip(nclean["key"], nclean["cosmic_int"])}

    meta.update({
        "bridge_used": True,
        "n_sidm_mapped": len(sidm_map),
        "n_name_mapped": len(name_map),
        "n_sidm_conflicts_dropped": len(bad_sidm),
        "n_name_conflicts_dropped": len(bad_names),
    })
    return sidm_map, name_map, meta


def load_gdsc2_single_agent(
    path: Path,
    model_list_path: Path | None = None,
    bridge_stats_out: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Load GDSC2 fitted dose response.

    Returns: cell_uid, line_key, cosmic_id, drug_id, drug_name, auc, ln_ic50
    """
    df = _read_table_auto(path)
    need = {"CELL_LINE_NAME", "DRUG_NAME", "AUC"}
    if need - set(df.columns):
        raise ValueError(
            f"GDSC2 missing columns {sorted(need - set(df.columns))}; "
            f"found {list(df.columns)}"
        )

    out = df.copy()
    out["line_key"] = out["CELL_LINE_NAME"].astype(str).map(canon)

    cosmic_col = next(
        (c for c in ("COSMIC_ID", "COSMICID", "cosmic_id", "COSMIC") if c in out.columns),
        None,
    )
    if cosmic_col is not None:
        cosmic_num = pd.to_numeric(out[cosmic_col], errors="coerce")
        bridge_meta = {"bridge_used": False, "source_col": cosmic_col}
    else:
        sidm_map, name_map, bridge_meta = _build_cosmic_bridge_maps(model_list_path)
        cosmic_from_sidm = pd.Series(np.nan, index=out.index, dtype="float64")

        sidm_col = next(
            (c for c in ("SANGER_MODEL_ID", "model_id", "MODEL_ID") if
             c in out.columns),
            None,
        )
        if sidm_col is not None and sidm_map:
            sidm_series = out[sidm_col].astype(str).str.strip()
            cosmic_from_sidm = pd.to_numeric(sidm_series.map(sidm_map), errors="coerce")

        cosmic_from_name = pd.Series(np.nan, index=out.index, dtype="float64")
        if name_map:
            cosmic_from_name = pd.to_numeric(out["line_key"].map(name_map),
                                             errors="coerce")

        cosmic_num = cosmic_from_sidm.combine_first(cosmic_from_name)

    out["cosmic_id"] = cosmic_num
    out["cell_uid"] = [
        f"cosmic:{int(round(float(c)))}" if pd.notna(c) and float(c) > 0 else f"name:{k}"
        for c, k in zip(out["cosmic_id"], out["line_key"])
    ]

    out["drug_name"] = out["DRUG_NAME"].astype(str).str.strip()
    out["drug_id"] = (
        _to_nullable_int(out["DRUG_ID"]) if "DRUG_ID" in out.columns else pd.NA
    )
    out["auc"] = pd.to_numeric(out["AUC"], errors="coerce")
    out["ln_ic50"] = (
        pd.to_numeric(out["LN_IC50"], errors="coerce")
        if "LN_IC50" in out.columns else np.nan
    )

    out = out.dropna(subset=["cell_uid", "drug_name", "auc"])
    out = out[np.isfinite(out["auc"].to_numpy(float))].copy()

    out["drug_key"] = [
        f"id:{_id_key(i)}" if _id_key(i) is not None else f"name:{canon(n)}"
        for i, n in zip(out["drug_id"], out["drug_name"])
    ]

    # 统一 cosmic_id 的可空整数/浮点表现，避免 groupby 拆分
    out["cosmic_id"] = pd.to_numeric(out["cosmic_id"], errors="coerce")
    agg = (
        out.groupby(
            ["cell_uid", "line_key", "cosmic_id", "drug_key", "drug_id", "drug_name"],
            as_index=False,
            dropna=False,
        )
        .agg(auc=("auc", "median"), ln_ic50=("ln_ic50", "median"))
    )

    if bridge_stats_out is not None:
        n_cosmic = int(agg["cell_uid"].str.startswith("cosmic:").sum())
        bridge_stats_out.clear()
        bridge_stats_out.update({
            **bridge_meta,
            "n_agg_rows": int(len(agg)),
            "n_cosmic_rows": n_cosmic,
            "n_name_fallback_rows": int(len(agg) - n_cosmic),
            "n_unique_cosmic_uids": int(
                agg.loc[agg["cell_uid"].str.startswith("cosmic:"), "cell_uid"].nunique()
            ),
        })

    return agg.reset_index(drop=True)

#
# def load_gdsc2_single_agent(path: Path) -> pd.DataFrame:
#     """Load GDSC2 fitted dose response.
#
#     Returns: cell_uid, line_key, cosmic_id, drug_id, drug_name, auc, ln_ic50
#     """
#     df = _read_table_auto(path)
#     need = {"CELL_LINE_NAME", "DRUG_NAME", "AUC"}
#     if need - set(df.columns):
#         raise ValueError(
#             f"GDSC2 missing columns {sorted(need - set(df.columns))}; "
#             f"found {list(df.columns)}"
#         )
#
#     out = df.copy()
#     out["line_key"] = out["CELL_LINE_NAME"].astype(str).map(canon)
#     out["cosmic_id"] = (
#         pd.to_numeric(out["COSMIC_ID"], errors="coerce")
#         if "COSMIC_ID" in out.columns else np.nan
#     )
#     out["cell_uid"] = [
#         f"cosmic:{int(c)}" if pd.notna(c) and float(c) > 0 else f"name:{k}"
#         for c, k in zip(out["cosmic_id"], out["line_key"])
#     ]
#
#     out["drug_name"] = out["DRUG_NAME"].astype(str).str.strip()
#     out["drug_id"] = (
#         _to_nullable_int(out["DRUG_ID"]) if "DRUG_ID" in out.columns else pd.NA
#     )
#     out["auc"] = pd.to_numeric(out["AUC"], errors="coerce")
#     out["ln_ic50"] = (
#         pd.to_numeric(out["LN_IC50"], errors="coerce")
#         if "LN_IC50" in out.columns else np.nan
#     )
#
#     out = out.dropna(subset=["cell_uid", "drug_name", "auc"])
#     out = out[np.isfinite(out["auc"].to_numpy(float))].copy()
#
#     # 若同一 (cell_uid, drug_key) 有多条，取中位 AUC
#     out["drug_key"] = [
#         f"id:{_id_key(i)}" if _id_key(i) is not None else f"name:{canon(n)}"
#         for i, n in zip(out["drug_id"], out["drug_name"])
#     ]
#     agg = (
#         out.groupby(["cell_uid", "line_key", "cosmic_id", "drug_key",
#                      "drug_id", "drug_name"], as_index=False, dropna=False)
#         .agg(auc=("auc", "median"), ln_ic50=("ln_ic50", "median"))
#     )
#     return agg.reset_index(drop=True)

def calibrate_single_agent_auc_cutoff(
    single_df: pd.DataFrame,
    quantile: float = 0.25,
    min_cells_per_drug: int = 20,
) -> dict[str, Any]:
    """Descriptive global AUC cutoff = median across drugs of per-drug q25 AUC.

    Lower AUC = more sensitive. This is a descriptive split, NOT a fitted parameter
    and NOT GRmax <= -0.10.
    """
    g = single_df.groupby("drug_key")["auc"]
    per_drug = pd.DataFrame({
        "n_cells": g.count(),
        "q": g.quantile(quantile),
    })
    per_drug = per_drug[per_drug["n_cells"] >= min_cells_per_drug]
    if per_drug.empty:
        return {
            "single_agent_auc_cutoff": float("nan"),
            "source": "no drug passed min_cells_per_drug",
            "quantile": quantile,
            "min_cells_per_drug": min_cells_per_drug,
            "n_drugs_used": 0,
        }
    cutoff = float(per_drug["q"].median())
    return {
        "single_agent_auc_cutoff": cutoff,
        "source": f"median across drugs of per-drug q{int(round(quantile * 100))} AUC",
        "quantile": quantile,
        "min_cells_per_drug": min_cells_per_drug,
        "n_drugs_used": int(len(per_drug)),
        "per_drug_q_low": float(per_drug["q"].quantile(0.05)),
        "per_drug_q_median": float(per_drug["q"].median()),
        "per_drug_q_high": float(per_drug["q"].quantile(0.95)),
        "note": "GDSC2 AUC threshold; lower AUC = more sensitive. NOT GRmax.",
    }


# ---------------------------------------------------------------------------
# GDSC Combos
# ---------------------------------------------------------------------------

# def load_model_bridge(bridge_path: Path) -> tuple[dict[str, str], dict[str, str]]:
#     """Return (sidm_to_cosmic_uid, canon_name_to_cosmic_uid)."""
#     m = _read_table_auto(bridge_path)
#     m["sidm"] = m["model_id"].astype(str).str.strip()
#     m["cosmic_num"] = pd.to_numeric(m["COSMIC_ID"], errors="coerce")
#     m = m[m["cosmic_num"].notna() & (m["cosmic_num"] > 0)].copy()
#     m["cosmic_uid"] = "cosmic:" + m["cosmic_num"].round().astype("Int64").astype(str)
#
#     # 冲突检查：同一 sidm 映射到多个 cosmic_uid 时剔除或留日志
#     sidm_counts = m.groupby("sidm")["cosmic_uid"].nunique()
#     dup_sidm = set(sidm_counts[sidm_counts > 1].index)
#     m_clean = m[~m["sidm"].isin(dup_sidm)]
#
#     sidm_map = dict(zip(m_clean["sidm"], m_clean["cosmic_uid"]))
#     name_map = (
#         m_clean.assign(name_key=m_clean["model_name"].astype(str).map(canon))
#         .drop_duplicates("name_key")
#         .set_index("name_key")["cosmic_uid"]
#         .to_dict()
#     )
#     return sidm_map, name_map


def load_gdsc_combos(paths: list[Path]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load 5 GDSC Combos matrix .csv files (NOT .csv.gz) into a normalized frame."""
    frames = []
    loaded_files = []
    missing_files = []
    for p in paths:
        if not p.exists():
            missing_files.append(str(p))
            continue
        df = _read_table_auto(p)
        df["__source_file"] = p.name
        frames.append(df)
        loaded_files.append({"file": p.name, "rows": int(len(df))})

    if not frames:
        raise FileNotFoundError(
            f"No GDSC Combos .csv files found. Missing: {missing_files}"
        )

    raw = pd.concat(frames, ignore_index=True)

    need = {
        "CELL_LINE_NAME", "COSMIC_ID",
        "lib1_ID", "lib1_name", "lib2_ID", "lib2_name",
        "Bliss_synergistic_wells", "HSA_synergistic_wells",
        "lib1_MaxE", "lib2_MaxE", "combo_MaxE",
    }
    missing_cols = need - set(raw.columns)
    if missing_cols:
        raise ValueError(
            f"GDSC Combos missing columns {sorted(missing_cols)}; "
            f"found {list(raw.columns)}"
        )

    raw["line_key"] = raw["CELL_LINE_NAME"].astype(str).map(canon)
    raw["cosmic_id"] = pd.to_numeric(raw["COSMIC_ID"], errors="coerce")
    raw["cell_uid"] = [
        f"cosmic:{int(c)}" if pd.notna(c) and float(c) > 0 else f"name:{k}"
        for c, k in zip(raw["cosmic_id"], raw["line_key"])
    ]

    raw["lib1_id"] = _to_nullable_int(raw["lib1_ID"])
    raw["lib2_id"] = _to_nullable_int(raw["lib2_ID"])
    raw["lib1_key"] = [
        f"id:{_id_key(i)}" if _id_key(i) is not None else f"name:{canon(n)}"
        for i, n in zip(raw["lib1_id"], raw["lib1_name"])
    ]
    raw["lib2_key"] = [
        f"id:{_id_key(i)}" if _id_key(i) is not None else f"name:{canon(n)}"
        for i, n in zip(raw["lib2_id"], raw["lib2_name"])
    ]

    raw["lib1_drug"] = raw["lib1_name"].astype(str).str.strip()
    raw["lib2_drug"] = raw["lib2_name"].astype(str).str.strip()
    raw["bliss_wells"] = pd.to_numeric(raw["Bliss_synergistic_wells"], errors="coerce")
    raw["hsa_wells"] = pd.to_numeric(raw["HSA_synergistic_wells"], errors="coerce")
    raw["lib1_maxe"] = pd.to_numeric(raw["lib1_MaxE"], errors="coerce")
    raw["lib2_maxe"] = pd.to_numeric(raw["lib2_MaxE"], errors="coerce")
    raw["combo_maxe"] = pd.to_numeric(raw["combo_MaxE"], errors="coerce")

    # 组合相对最佳单药的效应增益
    raw["best_single_maxe"] = raw[["lib1_maxe", "lib2_maxe"]].max(axis=1)
    raw["delta_maxe_over_best_single"] = raw["combo_maxe"] - raw["best_single_maxe"]

    # 多种协同定义
    raw["synergy_bliss_gt0"] = (raw["bliss_wells"] > 0).astype(int)
    raw["synergy_bliss_ge5"] = (raw["bliss_wells"] >= 5).astype(int)
    raw["synergy_bliss_ge10"] = (raw["bliss_wells"] >= 10).astype(int)
    raw["synergy_hsa_ge10"] = (raw["hsa_wells"] >= 10).astype(int)
    raw["synergy_delta_ge010"] = (raw["delta_maxe_over_best_single"] >= 0.10).astype(int)
    raw["synergy_delta_ge020"] = (raw["delta_maxe_over_best_single"] >= 0.20).astype(int)

    if "TISSUE" in raw.columns:
        raw["tissue"] = raw["TISSUE"].astype(str)
    else:
        raw["tissue"] = ""
    if "CANCER_TYPE" in raw.columns:
        raw["cancer_type"] = raw["CANCER_TYPE"].astype(str)
    else:
        raw["cancer_type"] = ""

    keep = [
        "cell_uid", "line_key", "cosmic_id", "tissue", "cancer_type",
        "lib1_id", "lib1_key", "lib1_drug",
        "lib2_id", "lib2_key", "lib2_drug",
        "bliss_wells", "hsa_wells",
        "lib1_maxe", "lib2_maxe", "combo_maxe",
        "best_single_maxe", "delta_maxe_over_best_single",
        "synergy_bliss_gt0", "synergy_bliss_ge5", "synergy_bliss_ge10",
        "synergy_hsa_ge10", "synergy_delta_ge010", "synergy_delta_ge020",
        "__source_file",
    ]
    out = raw[keep].dropna(subset=["cell_uid", "lib1_key", "lib2_key", "bliss_wells"])

    meta = {
        "loaded_files": loaded_files,
        "missing_files": missing_files,
        "n_rows_concat": int(len(raw)),
        "n_rows_after_dropna": int(len(out)),
        "n_unique_cell_uids": int(out["cell_uid"].nunique()),
        "n_unique_drug_pairs": int(
            out[["lib1_key", "lib2_key"]].drop_duplicates().shape[0]
        ),
        "n_source_files": int(out["__source_file"].nunique()),
    }
    return out.reset_index(drop=True), meta


def aggregate_combo_records(combos: pd.DataFrame) -> pd.DataFrame:
    """Aggregate duplicate (cell_uid, lib1_key, lib2_key) records across screens."""
    agg = (
        combos.groupby(["cell_uid", "line_key", "cosmic_id", "lib1_key", "lib2_key"],
                       as_index=False)
        .agg(
            lib1_drug=("lib1_drug", "first"),
            lib2_drug=("lib2_drug", "first"),
            tissue=("tissue", "first"),
            cancer_type=("cancer_type", "first"),
            bliss_wells=("bliss_wells", "max"),
            hsa_wells=("hsa_wells", "max"),
            delta_maxe_over_best_single=("delta_maxe_over_best_single", "max"),
            synergy_bliss_gt0=("synergy_bliss_gt0", "max"),
            synergy_bliss_ge5=("synergy_bliss_ge5", "max"),
            synergy_bliss_ge10=("synergy_bliss_ge10", "max"),
            synergy_hsa_ge10=("synergy_hsa_ge10", "max"),
            synergy_delta_ge010=("synergy_delta_ge010", "max"),
            synergy_delta_ge020=("synergy_delta_ge020", "max"),
            n_records=("lib1_key", "size"),
        )
    )
    return agg


# ---------------------------------------------------------------------------
# 药物对齐
# ---------------------------------------------------------------------------

def build_drug_lookup(single_df: pd.DataFrame) -> tuple[dict[str, str], dict[str, str]]:
    by_id: dict[str, str] = {}
    by_name: dict[str, str] = {}
    for _, r in single_df[["drug_id", "drug_name", "drug_key"]].drop_duplicates().iterrows():
        dk = r["drug_key"]
        if isinstance(dk, str) and dk.startswith("id:"):
            by_id[dk] = dk
        by_name[canon(r["drug_name"])] = dk
    return by_id, by_name


def resolve_drug_key(
    drug_id: Any,
    drug_name: str,
    by_id: dict[str, str],
    by_name: dict[str, str],
) -> tuple[str | None, str]:
    idd = _id_key(drug_id)
    if idd is not None and f"id:{idd}" in by_id:
        return f"id:{idd}", "id"
    cn = canon(drug_name)
    if cn in by_name:
        return by_name[cn], "name"
    return None, "unmatched"


# ---------------------------------------------------------------------------
# 负向对照表
# ---------------------------------------------------------------------------

def build_negative_control_table(
    combos_agg: pd.DataFrame,
    single_df: pd.DataFrame,
    auc_cutoff: float,
    primary_def: str = "delta_ge020",
    min_shared_lines: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Per (lib1, lib2) pair: single-agent hit rate vs synergy rate on shared cells."""
    singles = single_df.copy()
    singles["hit"] = singles["auc"] <= auc_cutoff

    hit_wide = (
        singles.pivot_table(
            index="cell_uid", columns="drug_key", values="hit", aggfunc="max"
        )
    )

    by_id, by_name = build_drug_lookup(single_df)

    # 预先解析所有 pair 的药物 key
    pair_rows = (
        combos_agg[["lib1_key", "lib2_key", "lib1_drug", "lib2_drug"]]
        .drop_duplicates()
    )
    pair_resolve = {}
    unresolved = []
    for _, r in pair_rows.iterrows():
        k1, how1 = resolve_drug_key(
            r["lib1_key"].split(":")[1] if str(r["lib1_key"]).startswith("id:") else None,
            r["lib1_drug"], by_id, by_name
        )
        k2, how2 = resolve_drug_key(
            r["lib2_key"].split(":")[1] if str(r["lib2_key"]).startswith("id:") else None,
            r["lib2_drug"], by_id, by_name
        )
        pair_resolve[(r["lib1_key"], r["lib2_key"])] = (k1, k2, how1, how2)
        if k1 is None or k2 is None:
            unresolved.append({
                "lib1_key": r["lib1_key"], "lib1_drug": r["lib1_drug"],
                "lib2_key": r["lib2_key"], "lib2_drug": r["lib2_drug"],
                "lib1_match": how1, "lib2_match": how2,
            })

    rows = []
    skipped_no_single = 0
    skipped_few_lines = 0

    for (l1k, l2k), g in combos_agg.groupby(["lib1_key", "lib2_key"]):
        k1, k2, how1, how2 = pair_resolve[(l1k, l2k)]
        if k1 is None or k2 is None:
            skipped_no_single += 1
            continue
        if k1 not in hit_wide.columns or k2 not in hit_wide.columns:
            skipped_no_single += 1
            continue

        cells = g["cell_uid"].unique()
        sub_hits = hit_wide.reindex(cells)
        if k1 not in sub_hits.columns or k2 not in sub_hits.columns:
            skipped_no_single += 1
            continue

        h1 = sub_hits[k1].dropna()
        h2 = sub_hits[k2].dropna()
        shared = h1.index.intersection(h2.index)
        if len(shared) < min_shared_lines:
            skipped_few_lines += 1
            continue

        gg = g[g["cell_uid"].isin(shared)].set_index("cell_uid").reindex(shared)
        h1 = h1.reindex(shared)
        h2 = h2.reindex(shared)

        row = {
            "lib1_key": l1k, "lib1_drug": g["lib1_drug"].iloc[0],
            "lib2_key": l2k, "lib2_drug": g["lib2_drug"].iloc[0],
            "lib1_gdsc2_key": k1, "lib2_gdsc2_key": k2,
            "lib1_match": how1, "lib2_match": how2,
            "n_lines_shared": int(len(shared)),
            "lib1_hit_rate": float(h1.mean()),
            "lib2_hit_rate": float(h2.mean()),
            "mean_single_hit_rate": float(np.mean([h1.mean(), h2.mean()])),
            "n_lib1_hits": int(h1.sum()),
            "n_lib2_hits": int(h2.sum()),
            "synergy_rate_bliss_gt0": float(gg["synergy_bliss_gt0"].mean()),
            "synergy_rate_bliss_ge5": float(gg["synergy_bliss_ge5"].mean()),
            "synergy_rate_bliss_ge10": float(gg["synergy_bliss_ge10"].mean()),
            "synergy_rate_hsa_ge10": float(gg["synergy_hsa_ge10"].mean()),
            "synergy_rate_delta_ge010": float(gg["synergy_delta_ge010"].mean()),
            "synergy_rate_delta_ge020": float(gg["synergy_delta_ge020"].mean()),
            "median_bliss_wells": float(gg["bliss_wells"].median()),
            "median_delta_maxe_over_best_single": float(gg["delta_maxe_over_best_single"].median()),
        }
        if primary_def == "delta_ge020":
            row["synergy_rate_primary"] = row["synergy_rate_delta_ge020"]
        elif primary_def == "bliss_ge10":
            row["synergy_rate_primary"] = row["synergy_rate_bliss_ge10"]
        elif primary_def == "bliss_ge5":
            row["synergy_rate_primary"] = row["synergy_rate_bliss_ge5"]
        elif primary_def == "bliss_gt0":
            row["synergy_rate_primary"] = row["synergy_rate_bliss_gt0"]
        elif primary_def == "delta_ge010":
            row["synergy_rate_primary"] = row["synergy_rate_delta_ge010"]
        else:
            row["synergy_rate_primary"] = row["synergy_rate_delta_ge020"]

        row["gap_primary_minus_single"] = (
            row["synergy_rate_primary"] - row["mean_single_hit_rate"]
        )
        row["gap_delta020_minus_single"] = (
            row["synergy_rate_delta_ge020"] - row["mean_single_hit_rate"]
        )
        row["gap_bliss_gt0_minus_single"] = (
            row["synergy_rate_bliss_gt0"] - row["mean_single_hit_rate"]
        )
        rows.append(row)

    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values(
            ["gap_primary_minus_single", "n_lines_shared"],
            ascending=[True, False],
        )

    info = {
        "n_pairs_with_shared_single_agent": int(len(table)),
        "n_pairs_skipped_unmatched_drug": int(skipped_no_single),
        "n_pairs_skipped_few_shared_lines": int(skipped_few_lines),
        "min_shared_lines": min_shared_lines,
    }
    unresolved_df = pd.DataFrame(unresolved)
    return table, unresolved_df, info


# ---------------------------------------------------------------------------
# 乳腺癌子集（描述性，不是 HR+）
# ---------------------------------------------------------------------------

def breast_subset_table(table: pd.DataFrame, combos_agg: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Descriptive breast subset from CANCER_TYPE / TISSUE, NOT HR+ molecular subtype."""
    if table.empty:
        return pd.DataFrame(), {"n_pairs": 0}

    breast_mask = (
        combos_agg["cancer_type"].str.contains("breast", case=False, na=False)
        | combos_agg["tissue"].str.contains("breast", case=False, na=False)
    )
    breast_cells = set(combos_agg.loc[breast_mask, "cell_uid"])
    if not breast_cells:
        return pd.DataFrame(), {"n_pairs": 0, "note": "no breast cells identified via TISSUE/CANCER_TYPE"}

    # 用 breast cells 重算每个 pair 的共享细胞数/协同率
    sub_combos = combos_agg[combos_agg["cell_uid"].isin(breast_cells)]
    # 简单过滤：仅保留共享细胞数按乳腺子集重算 >= 5 的 pair
    rows = []
    for _, r in table.iterrows():
        g = sub_combos[
            (sub_combos["lib1_key"] == r["lib1_key"])
            & (sub_combos["lib2_key"] == r["lib2_key"])
        ]
        if g.empty:
            continue
        n = int(g["cell_uid"].nunique())
        if n < 5:
            continue
        rows.append({
            "lib1_drug": r["lib1_drug"],
            "lib2_drug": r["lib2_drug"],
            "n_lines_shared_breast": n,
            "synergy_rate_primary_breast": float(g["synergy_delta_ge020"].mean()),
            "synergy_rate_bliss_gt0_breast": float(g["synergy_bliss_gt0"].mean()),
            "synergy_rate_delta_ge020_breast": float(g["synergy_delta_ge020"].mean()),
        })
    breast_df = pd.DataFrame(rows)
    meta = {
        "n_breast_cells": int(len(breast_cells)),
        "n_pairs_breast": int(len(breast_df)),
        "note": "breast subset is CANCER_TYPE/TISSUE-based, morphology, NOT HR+/HER2- molecular subtype",
    }
    return breast_df, meta


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run_gdsc_combos_negative_control(
    combo_paths: list[Path],
    gdsc2_path: Path,
    model_list_path: Path | None = None,
    out_dir: Path = Path("outputs_gdsc_combos_negative_control"),
    auc_quantile: float = 0.25,
    primary_def: str = "delta_ge020",
    min_shared_lines: int = 5,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    combos_raw, combos_meta = load_gdsc_combos(combo_paths)
    combos_agg = aggregate_combo_records(combos_raw)
    combos_agg.to_csv(out_dir / "gdsc_combos_pair_cell_aggregated.csv", index=False)

    bridge_stats: dict[str, Any] = {}
    single_df = load_gdsc2_single_agent(
        gdsc2_path,
        model_list_path=model_list_path,
        bridge_stats_out=bridge_stats,
    )

    thr_meta = calibrate_single_agent_auc_cutoff(single_df, quantile=auc_quantile)
    auc_cutoff = thr_meta["single_agent_auc_cutoff"]

    (out_dir / "gdsc_combos_thresholds.json").write_text(
        json.dumps(_sanitize_json(thr_meta), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    table, unresolved_df, pair_info = build_negative_control_table(
        combos_agg, single_df, auc_cutoff,
        primary_def=primary_def, min_shared_lines=min_shared_lines,
    )
    if not table.empty:
        table.to_csv(out_dir / "gdsc_combos_single_vs_synergy.csv", index=False)
    if not unresolved_df.empty:
        unresolved_df.to_csv(out_dir / "gdsc_combos_unmatched_drugs.csv", index=False)

    breast_df, breast_meta = breast_subset_table(table, combos_agg)
    if not breast_df.empty:
        breast_df.to_csv(out_dir / "gdsc_combos_breast_subset.csv", index=False)

    # 全局协同率（所有聚合行）用于展示 bliss > 0 陷阱
    global_rates = {
        "bliss_gt0_rate": float(combos_agg["synergy_bliss_gt0"].mean()),
        "bliss_ge5_rate": float(combos_agg["synergy_bliss_ge5"].mean()),
        "bliss_ge10_rate": float(combos_agg["synergy_bliss_ge10"].mean()),
        "hsa_ge10_rate": float(combos_agg["synergy_hsa_ge10"].mean()),
        "delta_ge010_rate": float(combos_agg["synergy_delta_ge010"].mean()),
        "delta_ge020_rate": float(combos_agg["synergy_delta_ge020"].mean()),
        "median_bliss_wells": float(combos_agg["bliss_wells"].median()),
        "median_delta_maxe": float(combos_agg["delta_maxe_over_best_single"].median()),
        "pct_bliss_wells_gt0": float((combos_agg["bliss_wells"] > 0).mean() * 100.0),
    }

    if not table.empty:
        nc_summary = {
            "n_pairs_evaluated": int(len(table)),
            "median_mean_single_hit_rate": float(table["mean_single_hit_rate"].median()),
            "median_synergy_rate_primary": float(table["synergy_rate_primary"].median()),
            "median_gap_primary_minus_single": float(table["gap_primary_minus_single"].median()),
            "median_gap_delta020_minus_single": float(table["gap_delta020_minus_single"].median()),
            "median_gap_bliss_gt0_minus_single": float(table["gap_bliss_gt0_minus_single"].median()),
            "n_pairs_gap_primary_negative": int((table["gap_primary_minus_single"] < 0).sum()),
            "frac_pairs_gap_primary_negative": float((table["gap_primary_minus_single"] < 0).mean()),
            "median_synergy_rate_bliss_gt0": float(table["synergy_rate_bliss_gt0"].median()),
            "median_synergy_rate_delta_ge020": float(table["synergy_rate_delta_ge020"].median()),
            "median_synergy_rate_bliss_ge10": float(table["synergy_rate_bliss_ge10"].median()),
        }
    else:
        nc_summary = {"n_pairs_evaluated": 0}

    report: dict[str, Any] = {
        "control_type": "combination_mechanism_negative_control",
        "data_source": "GDSC Combos matrix .csv (5 screens, no .gz) + GDSC2 single-agent AUC",
        "readout": "GDSC Combos Bliss/HSA/DMaxE synergy vs GDSC2 AUC single-agent hit",
        "gdsc2_model_bridge": bridge_stats,
        "gr_compatible": False,
        "prob_threshold_tuned": False,
        "files_used": {
            "combo_files": [str(p) for p in combo_paths],
            "gdsc2": str(gdsc2_path),
            "note": ".csv.gz intentionally not used",
        },
        "combos_load_meta": combos_meta,
        "single_agent_threshold": thr_meta,
        "primary_synergy_definition": primary_def,
        "synergy_definitions": {
            "primary": primary_def,
            "delta_ge020": "combo_MaxE - max(lib1_MaxE, lib2_MaxE) >= 0.20",
            "delta_ge010": "combo_MaxE - max(lib1_MaxE, lib2_MaxE) >= 0.10",
            "bliss_ge10": "Bliss_synergistic_wells >= 10 (out of 49)",
            "bliss_ge5": "Bliss_synergistic_wells >= 5",
            "bliss_gt0": "Bliss_synergistic_wells > 0 (WARNING: counts synergistic wells, not binary label)",
            "hsa_ge10": "HSA_synergistic_wells >= 10",
        },
        "global_combo_rates": global_rates,
        "pair_alignment_info": pair_info,
        "negative_control_summary": nc_summary,
        "breast_subset_meta": breast_meta,
        "narrative": (
            "GDSC Combos negative control: on shared cell lines and drug pairs, "
            "single-agent AUC hit rate is compared against combination synergy. "
            "Bliss_synergistic_wells is a 0..49 well count, not a binary label; "
            "using >0 yields a near-100% rate and is reported only as a sensitivity trap. "
            "Primary synergy uses delta MaxE >= 0.20 (combo must exceed the best single agent). "
            "The median gap (synergy_rate_primary - mean_single_hit_rate) is expected to be negative "
            "or near zero, demonstrating huijun's boundary 'single-agent coverage != combination synergy'. "
            "No prob_threshold was tuned; GDSC Combos is anchor-library 7x7 matrix and should not be "
            "merged into HR+ or PRISM leaderboards."
        ),
        "warning": (
            "GDSC Combos synergy is NOT GRmax; GDSC2 AUC is NOT GRmax. "
            "Do not tune prob_threshold here and do not merge into HR+ leaderboard."
        ),
    }

    (out_dir / "gdsc_combos_negative_control_summary.json").write_text(
        json.dumps(_sanitize_json(report), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"[DONE] GDSC Combos negative control written to {out_dir.resolve()}")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    default_combos = [
        Path("data/gdsc_combos/gdsc-007_matrix_results.csv"),
        Path("data/gdsc_combos/gdsc-008_matrix_results.csv"),
        Path("data/gdsc_combos/gdsc-009_matrix_results.csv"),
        Path("data/gdsc_combos/gdsc-010_matrix_results.csv"),
        Path("data/gdsc_combos/sandpiper-01_matrix_results.csv"),
    ]
    default_gdsc2 = Path("data/gdsc_combos/GDSC2_fitted_dose_response_27Oct23.xlsx")
    default_model_list = Path("data/gdsc_combos/model_list_20261013.csv")

    if "ipykernel" in sys.modules or "pydevconsole" in sys.modules:
        report = run_gdsc_combos_negative_control(
            combo_paths=default_combos,
            gdsc2_path=default_gdsc2,
            model_list_path=default_model_list,
        )
        print(json.dumps(_sanitize_json(report), indent=2, ensure_ascii=False, allow_nan=False))
        return

    parser = argparse.ArgumentParser(
        description="GDSC Combos negative control: single-agent AUC hit vs synergy (uses .csv only)"
    )
    parser.add_argument("--combos", type=Path, nargs="+", default=default_combos)
    parser.add_argument("--gdsc2", type=Path, default=default_gdsc2)
    parser.add_argument("--model-list", type=Path, default=default_model_list)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_gdsc_combos_negative_control"))
    parser.add_argument("--auc-quantile", type=float, default=0.25)
    parser.add_argument("--min-shared-lines", type=int, default=5)
    parser.add_argument(
        "--primary-synergy-def",
        choices=["delta_ge020", "delta_ge010", "bliss_ge10", "bliss_ge5", "bliss_gt0"],
        default="delta_ge020",
    )
    args, _ = parser.parse_known_args()

    report = run_gdsc_combos_negative_control(
        combo_paths=args.combos,
        gdsc2_path=args.gdsc2,
        model_list_path=args.model_list,
        out_dir=args.out_dir,
        auc_quantile=args.auc_quantile,
        primary_def=args.primary_synergy_def,
        min_shared_lines=args.min_shared_lines,
    )
    print(json.dumps(_sanitize_json(report), indent=2, ensure_ascii=False, allow_nan=False))



if __name__ == "__main__":
    main()
