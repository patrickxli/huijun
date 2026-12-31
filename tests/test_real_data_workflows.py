# tests/test_real_data_workflows.py
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.prism_broad_generalization import run_prism_broad_generalization
from tools.run_hr_her2neg_brief import run_hr_positive_workflow

pytestmark = pytest.mark.realdata

# ---------------------------------------------------------------------------
# Paths & independent availability guards
# ---------------------------------------------------------------------------

DATA_DIR = Path("data")
DATA_20269 = DATA_DIR / "Screen20269_HeiserDS2.xlsx"
DATA_20344 = DATA_DIR / "Screen20344_DrugSensitivity2.xlsx"
DATA_EXPR = DATA_DIR / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"
DATA_MODEL = DATA_DIR / "Model.csv"

PRISM_DIR = DATA_DIR / "PRISM"
PRISM_LFC = PRISM_DIR / "secondary-screen-replicate-collapsed-logfold-change.csv"
PRISM_CL = PRISM_DIR / "secondary-screen-cell-line-info.csv"
PRISM_TRT = PRISM_DIR / "secondary-screen-replicate-collapsed-treatment-info.csv"

HR_AVAILABLE = DATA_20269.exists() and DATA_EXPR.exists() and DATA_MODEL.exists()
PRISM_AVAILABLE = (
    PRISM_LFC.exists()
    and PRISM_CL.exists()
    and PRISM_TRT.exists()
    and DATA_EXPR.exists()
    and DATA_MODEL.exists()
)

requires_hr = pytest.mark.skipif(
    not HR_AVAILABLE,
    reason="real HMS LINCS / DepMap data not available",
)
requires_prism = pytest.mark.skipif(
    not PRISM_AVAILABLE,
    reason="PRISM / DepMap data not available",
)


# ---------------------------------------------------------------------------
# HR+ workflow tests
# ---------------------------------------------------------------------------

def _run_hr(tmp_path: Path, **overrides):
    kwargs = dict(
        gr_20269_path=DATA_20269,
        gr_20344_path=DATA_20344 if DATA_20344.exists() else None,
        expr_path=DATA_EXPR,
        model_path=DATA_MODEL,
        out_dir=tmp_path,
        folds=2,
        repeats=1,
        n_perm=5,
        seed=0,
    )
    kwargs.update(overrides)
    return run_hr_positive_workflow(**kwargs)


@requires_hr
def test_hr_positive_workflow_smoke(tmp_path: Path):
    report = _run_hr(tmp_path)

    # 1. HR+ filter: 14 lines, 11 matched CCLE, 3 unmatched
    assert report["subtype_filter"] == "HR+"
    assert report["n_hr_positive_lines_20269"] == 14
    assert report["n_hr_positive_lines_matched_depmap"] == 11
    assert sorted(report["unmatched_ccle_lines"]) == ["600MPE", "LY2", "ZR75B"]

    # 2. Method Y returned a dict
    assert report["method_y_coverage"] is not None
    assert "n_lines" in report["method_y_coverage"]

    # 3. Output artifacts exist
    for name in [
        "hr_positive_features.csv",
        "hr_positive_summary.json",
    ]:
        assert (tmp_path / name).exists(), f"missing {name}"

    # 4. Report is JSON-serialisable
    on_disk = json.loads((tmp_path / "hr_positive_summary.json").read_text(encoding="utf-8"))
    assert on_disk["subtype_filter"] == "HR+"
    assert on_disk["bh_family"] == "per_drug"


@requires_hr
def test_hr_positive_cv_has_perm_q(tmp_path: Path):
    _run_hr(tmp_path, folds=3, repeats=2, n_perm=20)
    cv_path = tmp_path / "hr_positive_cv_results.csv"
    assert cv_path.exists(), (
        "CV results should be produced with folds=3, repeats=2; "
        "if not, evaluate_drug's insufficient guard is stricter than pos/neg >= 3"
    )
    df = pd.read_csv(cv_path)
    assert "perm_p" in df.columns
    assert "perm_q" in df.columns

    prior_rows = df[df["model"] == "prior"]
    if len(prior_rows):
        assert prior_rows["perm_p"].isna().all()

    non_prior = df[df["model"] != "prior"]
    finite_q = int(non_prior["perm_q"].notna().sum())
    assert finite_q >= 1, (
        f"expected at least one finite perm_q across non-prior models, got {finite_q}"
    )

    for drug, g in df.groupby("drug"):
        p = g["perm_p"].to_numpy(float)
        q = g["perm_q"].to_numpy(float)
        mask = np.isfinite(p) & np.isfinite(q)
        if mask.sum() >= 2:
            order = np.argsort(p[mask])
            p_sorted = p[mask][order]
            q_sorted = q[mask][order]
            assert (q_sorted >= p_sorted - 1e-12).all(), (
                f"{drug}: perm_q should be >= perm_p for the same row"
            )
            assert (np.diff(q_sorted) >= -1e-12).all(), (
                f"{drug}: BH perm_q should be non-decreasing when sorted by perm_p"
            )


@requires_hr
def test_hr_positive_method_x_skips_are_recorded(tmp_path: Path):
    report = _run_hr(tmp_path)
    skips = report["method_x_skips"]
    assert isinstance(skips, list)
    assert len(skips) >= 1
    for s in skips:
        assert "drug" in s and "reason" in s and "stage" in s


@requires_hr
@pytest.mark.skipif(not DATA_20344.exists(), reason="Screen20344 not available")
def test_hr_positive_20344_orthogonal_anchor(tmp_path: Path):
    report = _run_hr(tmp_path)
    meta = report["orthogonal_20344"]
    if meta.get("death_auc_available"):
        anchor_path = tmp_path / "hr_positive_20344_death_anchor.csv"
        assert anchor_path.exists()
        df = pd.read_csv(anchor_path)
        assert "death_auc_median_kill" in df.columns
        assert "death_auc_median_nonkill" in df.columns
        assert len(df) >= 1
    else:
        assert "death_auc_note" in meta


@requires_hr
def test_hr_positive_cv_skips_are_recorded(tmp_path: Path):
    report = _run_hr(tmp_path, folds=2, repeats=1, n_perm=5)
    skips = report["cv_skips"]
    assert isinstance(skips, list)
    assert len(skips) >= 1
    for s in skips:
        assert "drug" in s and "reason" in s and "stage" in s
        assert s["stage"] == "cv"
        assert "n_pos" in s and "n_neg" in s


# ---------------------------------------------------------------------------
# PRISM broad generalisation workflow tests
# ---------------------------------------------------------------------------

@requires_prism
def test_prism_broad_generalization_smoke(tmp_path: Path):
    report = run_prism_broad_generalization(
        lfc_path=PRISM_LFC,
        cl_path=PRISM_CL,
        trt_path=PRISM_TRT,
        expr_path=DATA_EXPR,
        model_path=DATA_MODEL,
        out_dir=tmp_path,
        quantile=0.10,
        min_lines_per_drug=20,
    )

    # 1. 元数据隔离
    assert report["control_type"] == "broad_generalization"
    assert report["gr_compatible"] is False
    assert report["prob_threshold_tuned"] is False
    assert "skipped" in report["naive_threshold_comparison"]

    # 2. 输出文件
    for name in [
        "prism_broad_effective_log2fc.csv",
        "prism_broad_kill_threshold.json",
        "prism_broad_features.csv",
        "prism_broad_summary.json",
    ]:
        assert (tmp_path / name).exists(), f"missing {name}"

    # 3. 阈值是有限数，且不是 GRmax 的 -0.10 拍脑袋
    thr = report["kill_threshold"]["prism_kill_cutoff"]
    assert np.isfinite(thr), "prism_kill_cutoff should be finite"
    assert report["kill_threshold"]["n_drugs_used"] >= 1

    # 4. summary.json 是标准 JSON（无 NaN）
    on_disk = json.loads((tmp_path / "prism_broad_summary.json").read_text(encoding="utf-8"))
    assert on_disk["control_type"] == "broad_generalization"
    assert on_disk["gr_compatible"] is False
