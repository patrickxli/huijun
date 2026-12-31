# tests/test_tools_negative_controls.py
from __future__ import annotations

import json
import math
from pathlib import Path
from tools.gdsc_combos_negative_control import canon
import numpy as np
import pandas as pd
import pytest


from tools.gdsc_combos_negative_control import (
    _build_cosmic_bridge_maps,
    _id_key,
    _sanitize_json,
    aggregate_combo_records,
    breast_subset_table,
    build_drug_lookup,
    build_negative_control_table,
    calibrate_single_agent_auc_cutoff,
    load_gdsc2_single_agent,
    load_gdsc_combos,
    resolve_drug_key,
    run_gdsc_combos_negative_control,
)


def test_sanitize_json_handles_nan_inf_and_numpy():
    raw = {
        "nan": float("nan"),
        "inf": float("inf"),
        "ninf": float("-inf"),
        "np_float": np.float64(1.5),
        "np_nan": np.float64("nan"),
        "np_int": np.int64(7),
        "np_bool": np.bool_(True),
        "nested": [1, float("nan"), (np.int64(2), np.bool_(False))],
    }
    clean = _sanitize_json(raw)
    assert clean["nan"] is None
    assert clean["inf"] is None
    assert clean["ninf"] is None
    assert clean["np_float"] == 1.5
    assert clean["np_nan"] is None
    assert clean["np_int"] == 7 and type(clean["np_int"]) is int
    assert clean["np_bool"] is True and type(clean["np_bool"]) is bool
    assert clean["nested"] == [1, None, [2, False]]


def test_id_key():
    assert _id_key(101) == "101"
    assert _id_key(101.0) == "101"
    assert _id_key("202") == "202"
    assert _id_key(None) is None
    assert _id_key(float("nan")) is None
    assert _id_key(pd.NA) is None
    assert _id_key("  ") is None


def test_build_cosmic_bridge_maps_with_conflicts(tmp_path: Path):
    model_csv = tmp_path / "model_list.csv"
    pd.DataFrame(
        [
            {"model_id": "SIDM001", "COSMIC_ID": 1001, "model_name": "MCF-7", "synonyms": "MCF7;HTB-22"},
            # 同一 SIDM 对应两个不同 COSMIC_ID -> 应剔除 SIDM002
            {"model_id": "SIDM002", "COSMIC_ID": 1002, "model_name": "T47D", "synonyms": ""},
            {"model_id": "SIDM002", "COSMIC_ID": 1003, "model_name": "T47D-dup", "synonyms": ""},
            # 同名冲突：SHARED 对应 1004 和 1005 -> 应剔除 shared
            {"model_id": "SIDM004", "COSMIC_ID": 1004, "model_name": "SHARED", "synonyms": ""},
            {"model_id": "SIDM005", "COSMIC_ID": 1005, "model_name": "SHARED", "synonyms": ""},
            # 空 COSMIC_ID 应被忽略
            {"model_id": "SIDM006", "COSMIC_ID": np.nan, "model_name": "NO-COSMIC", "synonyms": ""},
        ]
    ).to_csv(model_csv, index=False)

    sidm_map, name_map, meta = _build_cosmic_bridge_maps(model_csv)

    assert meta["bridge_used"] is True
    assert sidm_map["SIDM001"] == 1001
    assert "SIDM002" not in sidm_map
    assert "SIDM006" not in sidm_map
    assert meta["n_sidm_conflicts_dropped"] == 1
    assert meta["n_name_conflicts_dropped"] == 1

    assert name_map[canon("MCF-7")] == 1001
    assert name_map[canon("HTB-22")] == 1001
    assert "shared" not in name_map


def test_load_gdsc2_single_agent_uses_bridge_and_combine_first(tmp_path: Path):
    model_csv = tmp_path / "model_list.csv"
    pd.DataFrame(
        [
            {"model_id": "SIDM001", "COSMIC_ID": 1001, "model_name": "MCF-7", "synonyms": ""},
            {"model_id": "SIDM002", "COSMIC_ID": 1002, "model_name": "T47D", "synonyms": ""},
        ]
    ).to_csv(model_csv, index=False)

    gdsc2_csv = tmp_path / "gdsc2.csv"
    pd.DataFrame(
        [
            # 靠 SANGER_MODEL_ID 命中
            {"CELL_LINE_NAME": "MCF7-alt", "SANGER_MODEL_ID": "SIDM001", "DRUG_ID": 1, "DRUG_NAME": "DrugA", "AUC": 0.4, "LN_IC50": -1.0},
            # 同一 (cell_uid, drug_key) 重复 -> 取中位数
            {"CELL_LINE_NAME": "MCF7-alt", "SANGER_MODEL_ID": "SIDM001", "DRUG_ID": 1, "DRUG_NAME": "DrugA", "AUC": 0.6, "LN_IC50": 0.0},
            # SIDM 缺失，靠 CELL_LINE_NAME 命中 name_map
            {"CELL_LINE_NAME": "T47D", "SANGER_MODEL_ID": "", "DRUG_ID": 2, "DRUG_NAME": "DrugB", "AUC": 0.8, "LN_IC50": 1.0},
            # 两者都未命中 -> 回退 name:
            {"CELL_LINE_NAME": "UNKNOWN1", "SANGER_MODEL_ID": "", "DRUG_ID": 3, "DRUG_NAME": "DrugC", "AUC": 0.9, "LN_IC50": 2.0},
        ]
    ).to_csv(gdsc2_csv, index=False)

    stats: dict = {}
    agg = load_gdsc2_single_agent(gdsc2_csv, model_list_path=model_csv, bridge_stats_out=stats)

    assert stats["bridge_used"] is True
    assert stats["n_cosmic_rows"] == 2
    assert stats["n_name_fallback_rows"] == 1
    assert stats["n_unique_cosmic_uids"] == 2

    mcf = agg[(agg["cell_uid"] == "cosmic:1001") & (agg["drug_key"] == "id:1")]
    assert len(mcf) == 1
    assert math.isclose(mcf["auc"].iloc[0], 0.5)

    assert "cosmic:1002" in set(agg["cell_uid"])
    assert any(u.startswith("name:") for u in agg["cell_uid"])


def test_calibrate_single_agent_auc_cutoff():
    rows = []
    for d, base in [("id:1", 0.5), ("id:2", 0.7), ("id:3", 0.9)]:
        for i in range(20):
            rows.append({"drug_key": d, "auc": base + i * 0.001})
    # 不足 20 个细胞系的药应被排除
    for i in range(5):
        rows.append({"drug_key": "id:small", "auc": 0.1})

    meta = calibrate_single_agent_auc_cutoff(pd.DataFrame(rows), quantile=0.25, min_cells_per_drug=20)
    assert meta["n_drugs_used"] == 3
    assert math.isclose(meta["single_agent_auc_cutoff"], 0.7 + 0.00475, rel_tol=1e-4)


def test_drug_lookup_and_resolve():
    single_df = pd.DataFrame(
        [
            {"drug_id": 10, "drug_name": "Drug-A", "drug_key": "id:10"},
            {"drug_id": pd.NA, "drug_name": "Drug-B", "drug_key": "name:drugb"},
        ]
    )
    by_id, by_name = build_drug_lookup(single_df)
    assert resolve_drug_key(10, "Anything", by_id, by_name) == ("id:10", "id")
    assert resolve_drug_key(999, "Drug-A", by_id, by_name) == ("id:10", "name")
    assert resolve_drug_key(999, "Drug-B", by_id, by_name) == ("name:drugb", "name")
    assert resolve_drug_key(999, "NoSuchDrug", by_id, by_name) == (None, "unmatched")


def test_run_gdsc_combos_negative_control_end_to_end(tmp_path: Path):
    # 1. 桥接表（6 个细胞系）
    model_csv = tmp_path / "model_list.csv"
    pd.DataFrame(
        [
            {"model_id": f"SIDM00{i}", "COSMIC_ID": 1000 + i, "model_name": f"CL{i}", "synonyms": ""}
            for i in range(1, 7)
        ]
    ).to_csv(model_csv, index=False)

    # 2. GDSC2 单药表（无 COSMIC_ID 列，强制走桥接）
    gdsc2_csv = tmp_path / "gdsc2.csv"
    single_rows = []
    for i in range(1, 7):
        single_rows.append(
            {"CELL_LINE_NAME": f"CL{i}", "SANGER_MODEL_ID": f"SIDM00{i}", "DRUG_ID": 10, "DRUG_NAME": "DrugA", "AUC": 0.4}
        )
        single_rows.append(
            {"CELL_LINE_NAME": f"CL{i}", "SANGER_MODEL_ID": f"SIDM00{i}", "DRUG_ID": 20, "DRUG_NAME": "DrugB", "AUC": 0.5}
        )
    pd.DataFrame(single_rows).to_csv(gdsc2_csv, index=False)

    # 3. GDSC Combos 表：1 对可匹配（6 个共享系，全是乳腺癌）+ 1 对未匹配药
    combo_csv = tmp_path / "gdsc-007_matrix_results.csv"
    combo_rows = []
    for i in range(1, 7):
        combo_rows.append(
            {
                "CELL_LINE_NAME": f"CL{i}",
                "COSMIC_ID": 1000 + i,
                "TISSUE": "Breast",
                "CANCER_TYPE": "Breast Carcinoma",
                "lib1_ID": 10,
                "lib1_name": "DrugA",
                "lib2_ID": 20,
                "lib2_name": "DrugB",
                "Bliss_synergistic_wells": 5,  # >0 必触发陷阱
                "HSA_synergistic_wells": 10,
                "lib1_MaxE": 0.5,
                "lib2_MaxE": 0.4,
                "combo_MaxE": 0.55 if i > 1 else 0.80,  # 仅 1/6 满足 delta >= 0.20
            }
        )
    # 未匹配药对
    combo_rows.append(
        {
            "CELL_LINE_NAME": "CL1",
            "COSMIC_ID": 1001,
            "TISSUE": "Breast",
            "CANCER_TYPE": "Breast Carcinoma",
            "lib1_ID": 999,
            "lib1_name": "MissingAnchor",
            "lib2_ID": 20,
            "lib2_name": "DrugB",
            "Bliss_synergistic_wells": 3,
            "HSA_synergistic_wells": 2,
            "lib1_MaxE": 0.2,
            "lib2_MaxE": 0.4,
            "combo_MaxE": 0.45,
        }
    )
    pd.DataFrame(combo_rows).to_csv(combo_csv, index=False)

    out_dir = tmp_path / "out"
    report = run_gdsc_combos_negative_control(
        combo_paths=[combo_csv],
        gdsc2_path=gdsc2_csv,
        model_list_path=model_csv,
        out_dir=out_dir,
        auc_quantile=0.25,
        primary_def="delta_ge020",
        min_shared_lines=5,
    )

    assert report["gr_compatible"] is False
    assert report["prob_threshold_tuned"] is False
    assert report["gdsc2_model_bridge"]["bridge_used"] is True
    assert report["gdsc2_model_bridge"]["n_cosmic_rows"] == 12
    assert report["pair_alignment_info"]["n_pairs_with_shared_single_agent"] == 1
    assert report["pair_alignment_info"]["n_pairs_skipped_unmatched_drug"] == 1
    assert report["negative_control_summary"]["n_pairs_evaluated"] == 1
    assert report["negative_control_summary"]["median_synergy_rate_bliss_gt0"] == 1.0
    assert math.isclose(report["negative_control_summary"]["median_synergy_rate_delta_ge020"], 1 / 6)
    assert report["breast_subset_meta"]["n_pairs_breast"] == 1

    # 输出文件存在且 JSON 合法无 NaN
    assert (out_dir / "gdsc_combos_single_vs_synergy.csv").exists()
    assert (out_dir / "gdsc_combos_unmatched_drugs.csv").exists()
    assert (out_dir / "gdsc_combos_breast_subset.csv").exists()
    assert (out_dir / "gdsc_combos_thresholds.json").exists()
    json.loads((out_dir / "gdsc_combos_thresholds.json").read_text(encoding="utf-8"))
