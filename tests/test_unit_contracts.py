# tests/test_unit_contracts.py
from __future__ import annotations

from dataclasses import FrozenInstanceError
import math
import subprocess
import sys
from typing import Mapping

import numpy as np
import pandas as pd
import pytest
import sklearn
from packaging.version import Version

import huijun as hj
from huijun import cv as hj_cv
from huijun import data as hj_data
from huijun.data import canon
from huijun.combo import (
    coverage_inclusion_exclusion,
    run_method_y,
)
from huijun.scorecard import (
    AxisScaler,
    FrozenScorecard,
    InsufficientDataError,
    _freeze,
    calibration_diagnostics,
    fit_method_x,
    run_method_x,
    split_cal_test,
)
from huijun import canon as pkg_canon
from huijun.data import canon as data_canon

for s in ["MDA-MB-231", "mda-mb-231", "A B", "", "---", None]:
    assert pkg_canon(s) == data_canon(s)


_SKLEARN_SUPPORTS_ALPHA = Version(sklearn.__version__) >= Version("1.10.0")


# ---------------------------------------------------------------------------
# 0. helpers
# ---------------------------------------------------------------------------

class FixedProbModel:
    """Deterministic predict_proba for scorecard tests."""
    def __init__(self, probs):
        self.probs = np.asarray(probs, dtype=float)

    def predict_proba(self, X):
        if len(X) != len(self.probs):
            raise AssertionError(f"expected {len(self.probs)} rows, got {len(X)}")
        p = self.probs
        return np.column_stack([1.0 - p, p])


def _cal_df(n_pos: int = 6, n_neg: int = 6) -> pd.DataFrame:
    n = n_pos + n_neg
    return pd.DataFrame({
        "line_key": [f"L{i}" for i in range(n)],
        "raw_arrest": np.linspace(-1.0, 1.0, n),
        "raw_kill": np.linspace(1.0, -1.0, n),
        "naive_global_shift": np.linspace(0.0, 1.0, n),
        "GRmax": np.array([-0.20] * n_pos + [0.10] * n_neg),
    })


def _single_class_df() -> pd.DataFrame:
    return pd.DataFrame({
        "line_key": [f"L{i}" for i in range(6)],
        "raw_arrest": np.linspace(-1.0, 1.0, 6),
        "raw_kill": np.linspace(1.0, -1.0, 6),
        "naive_global_shift": np.linspace(0.0, 1.0, 6),
        "GRmax": [0.10] * 6,  # all non-kill
    })


def _small_two_class_df() -> pd.DataFrame:
    return pd.DataFrame({
        "line_key": [f"L{i}" for i in range(6)],
        "raw_arrest": np.linspace(-1.0, 1.0, 6),
        "raw_kill": np.linspace(1.0, -1.0, 6),
        "naive_global_shift": np.linspace(0.0, 1.0, 6),
        "GRmax": [-0.20] * 3 + [0.10] * 3,
    })


def _scorecard_df() -> pd.DataFrame:
    return pd.DataFrame({
        "line_key": ["L1", "L2", "L3", "L4"],
        "raw_arrest": [0.0, 0.0, 0.0, 0.0],
        "raw_kill": [0.0, 0.0, 0.0, 0.0],
        "naive_global_shift": [1.0, 1.0, 1.0, 0.0],
        "GRmax": [-0.20, 0.00, -0.20, 0.00],
    })


def _make_card(probs, prob_threshold=0.5, naive_threshold=0.5, cal_prev=0.25):
    scaler = AxisScaler(
        arrest_mean=0.0, arrest_std=1.0,
        kill_mean=0.0, kill_std=1.0,
    )
    return FrozenScorecard(
        model=FixedProbModel(probs),
        scaler=scaler,
        kill_cutoff=-0.10,
        prob_threshold=prob_threshold,
        naive_threshold=naive_threshold,
        provenance={"cal_prevalence": cal_prev},
    )


# ---------------------------------------------------------------------------
# 1. Benjamini-Hochberg (bh_adjust) 契约
# ---------------------------------------------------------------------------

def test_bh_adjust_monotonicity_bounds_and_order():
    raw_p = np.array([0.001, 0.04, 0.03, 0.80, 0.20])
    q = np.asarray(hj_cv.bh_adjust(raw_p), dtype=float)

    assert q.shape == raw_p.shape
    assert np.all(np.isfinite(q))
    assert np.all(q >= raw_p - 1e-12)
    assert np.all(q <= 1.0 + 1e-12)

    order = np.argsort(raw_p)
    q_sorted = q[order]
    assert np.all(np.diff(q_sorted) >= -1e-12)

    q2 = np.asarray(hj_cv.bh_adjust(np.array([0.01, 0.04])), dtype=float)
    assert q2 == pytest.approx(np.array([0.02, 0.04]))


def test_bh_adjust_single_value_and_empty():
    q1 = np.asarray(hj_cv.bh_adjust(np.array([0.25])), dtype=float)
    assert q1.shape == (1,)
    assert q1[0] == pytest.approx(0.25)

    q0 = np.asarray(hj_cv.bh_adjust(np.array([])), dtype=float)
    assert q0.size == 0


# ---------------------------------------------------------------------------
# 2. 合成 GR 去重、有限值过滤与 line_key 契约
# ---------------------------------------------------------------------------

def test_synthetic_gr_dedup_mean_and_finite_filter():
    raw = pd.DataFrame(
        [
            {"Cell_Line": "MCF-7", "Drug Name": "Cisplatin", "GRmax": -0.20},
            {"Cell_Line": "MCF7", "Drug Name": "Cisplatin", "GRmax": -0.40},
            {"Cell_Line": "T47D", "Drug Name": "Cisplatin", "GRmax": np.inf},
            {"Cell_Line": "T47D", "Drug Name": "Cisplatin", "GRmax": np.nan},
            {"Cell_Line": "T47D", "Drug Name": "Cisplatin", "GRmax": 0.20},
            {"Cell_Line": "ZR-75-1", "Drug Name": "Cisplatin", "GRmax": -0.10},
        ]
    )

    norm_df, receipt = hj_data.normalize_gr_df(raw, source="synthetic_test")
    assert receipt.source == "synthetic_test"
    assert receipt.n_input_rows == 6
    assert receipt.n_output_rows == 4
    assert receipt.sha256 is None
    assert receipt.details["n_dropped_nonfinite"] == 2
    assert receipt.details["n_lines"] == 4
    assert receipt.details["n_drugs"] == 1

    assert "line_key" in norm_df.columns
    norm_df = norm_df.copy()
    norm_df["line_key"] = norm_df["line_key"].map(canon)

    # 若 normalize_gr_df 按原始 Cell_Line 去重，MCF-7 与 MCF7 仍会是 2 行；
    # 若未来改为按 line_key 合并，再把这里改成 == 1 与 -0.30
    mcf = norm_df[norm_df["line_key"] == canon("MCF-7")]
    assert len(mcf) == 2
    assert set(np.round(mcf["GRmax"].to_numpy(float), 2)) == {-0.20, -0.40}

    t47d = norm_df[norm_df["line_key"] == canon("T47D")]
    assert len(t47d) == 1
    assert t47d["GRmax"].iloc[0] == pytest.approx(0.20)
    assert np.all(np.isfinite(norm_df["GRmax"].to_numpy(float)))


# ---------------------------------------------------------------------------
# 3. 符号与方向黄金夹具 & 确定性
# ---------------------------------------------------------------------------

def test_evaluate_drug_direction_and_separation_synthetic():
    rng = np.random.default_rng(123)
    n = 36
    raw_kill = np.concatenate([rng.normal(2.0, 0.3, n // 2), rng.normal(-2.0, 0.3, n // 2)])
    raw_arrest = rng.normal(0.0, 1.0, n)
    gr = np.concatenate([rng.normal(-0.45, 0.08, n // 2), rng.normal(0.25, 0.08, n // 2)])

    X = pd.DataFrame({
        "raw_arrest": raw_arrest,
        "raw_kill": raw_kill,
        "mut_TP53": np.zeros(n),
    })
    specs = hj_cv.make_specs(["mut_TP53"])
    tbl, info = hj_cv.evaluate_drug(
        X, gr, specs,
        mode="abs", cutoff=-0.10, q=0.30,
        n_splits_max=3, repeats=2, n_perm=15, seed=42,
    )

    assert info["status"] == "ok"
    assert not tbl.empty
    kill_row = tbl[tbl["model"] == "kill"]
    assert len(kill_row) == 1
    assert kill_row["auc"].iloc[0] > 0.80
    assert math.isfinite(float(kill_row["perm_p"].iloc[0]))


def test_evaluate_drug_deterministic_given_seed():
    rng = np.random.default_rng(7)
    n = 30
    X = pd.DataFrame({
        "raw_arrest": rng.normal(size=n),
        "raw_kill": rng.normal(size=n),
        "mut_PIK3CA": rng.integers(0, 2, size=n).astype(float),
    })
    gr = -0.3 * X["raw_kill"].to_numpy(float) + rng.normal(0, 0.2, size=n)
    specs = hj_cv.make_specs(["mut_PIK3CA"])

    tbl1, info1 = hj_cv.evaluate_drug(
        X, gr, specs, mode="auto", cutoff=-0.10, q=0.30,
        n_splits_max=3, repeats=2, n_perm=15, seed=2026,
    )
    tbl2, info2 = hj_cv.evaluate_drug(
        X, gr, specs, mode="auto", cutoff=-0.10, q=0.30,
        n_splits_max=3, repeats=2, n_perm=15, seed=2026,
    )

    assert info1["status"] == info2["status"]
    pd.testing.assert_frame_equal(
        tbl1.sort_values("model").reset_index(drop=True),
        tbl2.sort_values("model").reset_index(drop=True),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_scorecard_split_and_fit_deterministic():
    rng = np.random.default_rng(99)
    n = 28
    df = pd.DataFrame({
        "line_key": [f"CL{i}" for i in range(n)],
        "raw_arrest": rng.normal(size=n),
        "raw_kill": rng.normal(size=n),
        "naive_global_shift": rng.uniform(-0.5, 0.5, size=n),
        "GRmax": rng.normal(-0.10, 0.25, size=n),
    })

    cal1, test1 = split_cal_test(df, "GRmax", kill_cutoff=-0.10, cal_fraction=0.6, seed=42)
    cal2, test2 = split_cal_test(df, "GRmax", kill_cutoff=-0.10, cal_fraction=0.6, seed=42)
    assert cal1["line_key"].tolist() == cal2["line_key"].tolist()
    assert test1["line_key"].tolist() == test2["line_key"].tolist()

    card1 = fit_method_x(cal1, gr_col="GRmax", kill_cutoff=-0.10, prob_threshold=0.65, naive_quantile=0.75)
    card2 = fit_method_x(cal2, gr_col="GRmax", kill_cutoff=-0.10, prob_threshold=0.65, naive_quantile=0.75)
    _, m1 = card1.evaluate(test1, gr_col="GRmax")
    _, m2 = card2.evaluate(test2, gr_col="GRmax")

    for k in m1:
        if math.isfinite(m1[k]) or math.isfinite(m2[k]):
            assert m1[k] == pytest.approx(m2[k], rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. canon（scorecard 与 combo 一致性）
# ---------------------------------------------------------------------------

def test_canon_normalization_and_collisions():
    assert hj.canon is hj_data.canon
    assert canon("MDA-MB-231") == "MDAMB231"
    assert canon("MDAMB231") == "MDAMB231"
    assert canon("mda-mb-231") == "MDAMB231"
    assert canon("A B") == "AB"
    assert canon("MDA-MB-231") != canon("MDA-MB-232")
    assert canon("") == ""
    assert canon("---") == ""
    assert canon(None) == "NONE"


# ---------------------------------------------------------------------------
# 5. AxisScaler, _freeze, calibration_diagnostics
# ---------------------------------------------------------------------------

def test_axis_scaler_fit_handcalc():
    cal = pd.DataFrame({
        "raw_arrest": [1.0, 3.0, 5.0],
        "raw_kill": [2.0, 4.0, 6.0],
    })
    s = AxisScaler.fit(cal)
    assert s.arrest_mean == pytest.approx(3.0)
    assert s.arrest_std == pytest.approx(np.std([1.0, 3.0, 5.0], ddof=1))
    assert s.kill_mean == pytest.approx(4.0)
    assert s.kill_std == pytest.approx(np.std([2.0, 4.0, 6.0], ddof=1))

    za, zk = s.transform(cal)
    assert za == pytest.approx([(x - 3.0) / s.arrest_std for x in [1.0, 3.0, 5.0]])
    assert zk == pytest.approx([(x - 4.0) / s.kill_std for x in [2.0, 4.0, 6.0]])


def test_axis_scaler_constant_and_single_row():
    cal_const = pd.DataFrame({
        "raw_arrest": [1.0, 1.0, 1.0],
        "raw_kill": [2.0, 2.0, 2.0],
    })
    s_const = AxisScaler.fit(cal_const)
    assert (s_const.arrest_std, s_const.kill_std) == (1.0, 1.0)
    za, zk = s_const.transform(cal_const)
    assert za == pytest.approx([0.0, 0.0, 0.0])
    assert zk == pytest.approx([0.0, 0.0, 0.0])

    s_one = AxisScaler.fit(pd.DataFrame({"raw_arrest": [5.0], "raw_kill": [7.0]}))
    assert (s_one.arrest_mean, s_one.kill_mean) == (5.0, 7.0)
    assert (s_one.arrest_std, s_one.kill_std) == (1.0, 1.0)


def test_freeze_handles_nested_structures():
    nested = {"a": {"b": 1}, "c": [1, 2, {"d": 3}]}
    frozen = _freeze(nested)
    with pytest.raises(TypeError):
        frozen["a"] = {}
    with pytest.raises(TypeError):
        frozen["a"]["b"] = 2
    assert isinstance(frozen["c"], tuple)
    with pytest.raises(TypeError):
        frozen["c"][0] = 9
    with pytest.raises(TypeError):
        frozen["c"][2]["d"] = 4


def test_calibration_diagnostics_handcalc_and_empty():
    d = calibration_diagnostics(np.array([1, 0]), np.array([0.9, 0.1]), n_bins=10)
    assert d["ece"] == pytest.approx(0.1)
    assert d["n_bins_used"] == pytest.approx(2.0)

    empty = calibration_diagnostics(np.array([]), np.array([]))
    assert np.isnan(empty["ece"])
    assert empty["n_bins_used"] == 0.0


# ---------------------------------------------------------------------------
# 6. FrozenScorecard & fit_method_x
# ---------------------------------------------------------------------------

def test_features_order_and_product():
    scaler = AxisScaler(arrest_mean=1.0, arrest_std=2.0, kill_mean=3.0, kill_std=4.0)
    card = FrozenScorecard(
        model=FixedProbModel([0.5, 0.5]),
        scaler=scaler,
        kill_cutoff=-0.10,
        prob_threshold=0.5,
        naive_threshold=0.5,
        provenance={},
    )
    df = pd.DataFrame({"raw_arrest": [3.0, 1.0], "raw_kill": [11.0, -1.0]})
    expected = np.array([[1.0, 2.0, 2.0], [0.0, -1.0, 0.0]])
    assert card._features(df) == pytest.approx(expected)


def test_predict_threshold_boundary_and_no_input_mutation():
    df = pd.DataFrame({
        "raw_arrest": [0.0, 0.0],
        "raw_kill": [0.0, 0.0],
        "naive_global_shift": [0.5, 0.49],
        "GRmax": [-0.20, 0.10],
    })
    orig = df.copy(deep=True)
    card = _make_card([0.5, 0.499], prob_threshold=0.5, naive_threshold=0.5)
    out = card.predict(df)

    assert df.equals(orig), "predict must not mutate the input frame"
    assert out["scorecard_kill_hit"].tolist() == [True, False]
    assert out["naive_hit"].tolist() == [True, False]
    assert out["z_arrest"].tolist() == [0.0, 0.0]
    assert out["z_kill"].tolist() == [0.0, 0.0]


def test_evaluate_handcalc_and_cal_prevalence_brier_prior():
    df = _scorecard_df()
    card = _make_card([0.9, 0.2, 0.2, 0.1], cal_prev=0.25)
    sc, m = card.evaluate(df, gr_col="GRmax")

    assert sc["true_kill"].tolist() == [True, False, True, False]
    assert sc["naive_hit"].tolist() == [True, True, True, False]
    assert sc["scorecard_kill_hit"].tolist() == [True, False, False, False]
    assert sc["rescued_false_positive"].tolist() == [False, True, False, False]
    assert sc["missed_kill"].tolist() == [False, False, True, False]

    assert m["n_test"] == pytest.approx(4.0)
    assert m["n_test_kill"] == pytest.approx(2.0)
    assert m["naive_fpr"] == pytest.approx(0.5)
    assert m["scorecard_fpr"] == pytest.approx(0.0)
    assert m["naive_tpr"] == pytest.approx(1.0)
    assert m["scorecard_tpr"] == pytest.approx(0.5)
    assert m["rescued_false_positives"] == pytest.approx(1.0)
    assert m["missed_kills_vs_naive"] == pytest.approx(1.0)
    assert m["brier"] == pytest.approx(0.175)
    assert m["brier_prior"] == pytest.approx(0.3125)
    assert m["brier_skill"] == pytest.approx(1.0 - 0.175 / 0.3125)
    assert m["roc_auc"] == pytest.approx(0.875)


def test_evaluate_edge_cases_and_validation():
    df_single = pd.DataFrame({
        "line_key": ["L1", "L2"],
        "raw_arrest": [0.0, 0.0],
        "raw_kill": [0.0, 0.0],
        "naive_global_shift": [0.0, 0.0],
        "GRmax": [0.10, 0.10],
    })
    _, m = _make_card([0.2, 0.3], cal_prev=0.25).evaluate(df_single, gr_col="GRmax")
    assert np.isnan(m["roc_auc"]) and np.isfinite(m["brier"])

    _, m_neg = _make_card([0.0, 0.0, 0.0, 0.0], cal_prev=0.5).evaluate(_scorecard_df(), gr_col="GRmax")
    assert m_neg["brier_skill"] == pytest.approx(-1.0)

    df_eq = pd.DataFrame({
        "line_key": ["L1", "L2", "L3"],
        "raw_arrest": [0.0, 0.0, 0.0],
        "raw_kill": [0.0, 0.0, 0.0],
        "naive_global_shift": [0.0, 0.0, 0.0],
        "GRmax": [-0.10, -0.100001, -0.099999],
    })
    sc_eq, _ = _make_card([0.5, 0.5, 0.5], cal_prev=0.5).evaluate(df_eq, gr_col="GRmax")
    assert sc_eq["true_kill"].tolist() == [True, True, False]

    card_no_prev = FrozenScorecard(
        model=FixedProbModel([0.9, 0.2, 0.2, 0.1]),
        scaler=AxisScaler(0.0, 1.0, 0.0, 1.0),
        kill_cutoff=-0.10,
        prob_threshold=0.5,
        naive_threshold=0.5,
        provenance={},
    )
    _, m_no_prev = card_no_prev.evaluate(_scorecard_df(), gr_col="GRmax")
    assert np.isnan(m_no_prev["brier_prior"]) and np.isnan(m_no_prev["brier_skill"])

    card = _make_card([0.5])
    with pytest.raises(ValueError, match="empty"):
        card.evaluate(pd.DataFrame(columns=["line_key", "raw_arrest", "raw_kill", "naive_global_shift", "GRmax"]))
    with pytest.raises(ValueError, match="missing columns"):
        card.evaluate(_scorecard_df().drop(columns=["raw_kill"]))

    card2 = _make_card([0.5, 0.5])
    bad = _scorecard_df().iloc[:2].copy()
    bad.loc[0, "raw_arrest"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        card2.evaluate(bad)


def test_frozen_scorecard_and_provenance_readonly():
    card = _make_card([0.5])
    with pytest.raises((FrozenInstanceError, AttributeError), match=r"(read only|cannot assign to field)"):
        card.prob_threshold = 0.9
    with pytest.raises(TypeError):
        card.provenance["prob_threshold_source"] = "tampered"
    assert isinstance(card.provenance, Mapping)


def test_fit_method_x_guards_and_provenance():
    with pytest.raises(ValueError, match="missing columns"):
        fit_method_x(_cal_df().drop(columns=["raw_kill"]))
    with pytest.raises(InsufficientDataError, match="single class"):
        fit_method_x(_single_class_df())
    with pytest.raises(InsufficientDataError, match="too small"):
        fit_method_x(_small_two_class_df())
    with pytest.raises(InsufficientDataError, match="single class"):
        fit_method_x(_single_class_df(), allow_small=True)

    card = fit_method_x(_cal_df())
    for k in [
        "n_cal", "n_cal_kill", "cal_prevalence", "kill_cutoff",
        "prob_threshold", "prob_threshold_source",
        "naive_threshold_source", "allow_small",
    ]:
        assert k in card.provenance


@pytest.mark.skipif(
    not _SKLEARN_SUPPORTS_ALPHA,
    reason="LogisticRegression(alpha=...) requires sklearn >= 1.10.0",
)
def test_fit_method_x_alpha_equals_inverse_C_semantics():
    from sklearn.linear_model import LogisticRegression

    X = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 4.0], [3.0, 3.0, 9.0]])
    y = np.array([0, 0, 1, 1])

    for c_value in (0.5, 1.0, 2.0):
        m_alpha = LogisticRegression(alpha=1.0 / c_value, max_iter=1000, random_state=42).fit(X, y)
        m_C = LogisticRegression(C=c_value, max_iter=1000, random_state=42).fit(X, y)
        assert m_alpha.coef_ == pytest.approx(m_C.coef_, rel=1e-6, abs=1e-8)
        assert m_alpha.intercept_ == pytest.approx(m_C.intercept_, rel=1e-6, abs=1e-8)


def test_fit_method_x_c_value_affects_regularisation():
    cal = _cal_df(n_pos=8, n_neg=8)
    cal["raw_arrest"] = np.where(cal["GRmax"] <= -0.10, 1.0, -1.0)
    cal["raw_kill"] = np.where(cal["GRmax"] <= -0.10, 1.0, -1.0)

    norm_small = float(np.linalg.norm(fit_method_x(cal, c_value=0.1).model.coef_))
    norm_large = float(np.linalg.norm(fit_method_x(cal, c_value=10.0).model.coef_))
    assert norm_large >= norm_small


# ---------------------------------------------------------------------------
# 7. split_cal_test & run_method_x
# ---------------------------------------------------------------------------

def test_split_cal_test_reproducible_and_ratio():
    df = pd.DataFrame({
        "line_key": [f"L{i}" for i in range(20)],
        "GRmax": np.array([-0.20] * 10 + [0.10] * 10),
    })
    cal1, test1 = split_cal_test(df, "GRmax", -0.10, 0.5, seed=42)
    cal2, test2 = split_cal_test(df, "GRmax", -0.10, 0.5, seed=42)
    assert set(cal1.index) == set(cal2.index)
    assert set(test1.index) == set(test2.index)
    assert len(cal1) + len(test1) == len(df)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_split_no_leakage_multiple_seeds(seed):
    df = pd.DataFrame({
        "line_key": ["L1", "L1", "L2", "L2", "L3", "L3", "L4", "L4", "L5", "L5"],
        "GRmax": [-0.20, -0.20, 0.10, 0.10, -0.20, -0.20, 0.10, 0.10, -0.20, 0.10],
    })
    cal, test = split_cal_test(df, "GRmax", -0.10, 0.5, seed=seed)
    assert set(cal["line_key"]).isdisjoint(set(test["line_key"]))


def test_run_method_x_end_to_end_and_edge_cases(tmp_path):
    assert run_method_x(
        _single_class_df(), drug="D", kill_cutoff=-0.10, prob_threshold=0.5,
        naive_quantile=0.75, cal_fraction=0.5, seed=0, repeats=0, out_dir=tmp_path,
    ) is None

    df = _cal_df(n_pos=12, n_neg=12)
    df["raw_arrest"] = np.where(df["GRmax"] <= -0.10, 1.0, -1.0)
    df["raw_kill"] = np.where(df["GRmax"] <= -0.10, 1.0, -1.0)

    res = run_method_x(
        df, drug="D", kill_cutoff=-0.10, prob_threshold=0.5,
        naive_quantile=0.75, cal_fraction=0.5, seed=0, repeats=2, out_dir=tmp_path,
    )
    assert res is not None and res["drug"] == "D"
    assert (tmp_path / "method_x_test_D.csv").exists()

    run_method_x(
        df, drug="D2", kill_cutoff=-0.10, prob_threshold=0.5,
        naive_quantile=0.75, cal_fraction=0.5, seed=0, repeats=0, out_dir=tmp_path,
        data_source="prism", gr_source="PRISM_secondary",
    )
    written = pd.read_csv(tmp_path / "method_x_test_D2.csv")
    assert (written["data_source"] == "prism").all()
    assert (written["gr_source"] == "PRISM_secondary").all()

    with pytest.raises(ValueError, match="missing columns"):
        run_method_x(
            df.drop(columns=["line_key"]), drug="D", kill_cutoff=-0.10, prob_threshold=0.5,
            naive_quantile=0.75, cal_fraction=0.5, seed=0, repeats=0, out_dir=tmp_path,
        )

    df_dup_drug = df.copy()
    df_dup_drug["drug"] = "OLD"
    run_method_x(
        df_dup_drug, drug="NEW", kill_cutoff=-0.10, prob_threshold=0.5,
        naive_quantile=0.75, cal_fraction=0.5, seed=0, repeats=0, out_dir=tmp_path,
    )
    assert (pd.read_csv(tmp_path / "method_x_test_NEW.csv")["drug"] == "NEW").all()


# ---------------------------------------------------------------------------
# 8. combo.py: coverage_inclusion_exclusion & run_method_y
# ---------------------------------------------------------------------------

def test_coverage_ie_identities_and_guards():
    hits2 = pd.DataFrame({"A": [True, True, False], "B": [False, True, True]})
    r2 = coverage_inclusion_exclusion(hits2)
    assert r2["union_direct"] == pytest.approx(1.0)
    assert r2["union_ie"] == pytest.approx(1.0)
    assert r2["max_pairwise_overlap"] == pytest.approx(0.5)

    hits3 = pd.DataFrame({
        "A": [True, False, False, False],
        "B": [False, True, False, False],
        "C": [False, False, True, False],
    })
    r3 = coverage_inclusion_exclusion(hits3)
    assert r3["union_direct"] == pytest.approx(0.75)
    assert r3["lift_over_best_single"] == pytest.approx(0.50)

    r_perm = coverage_inclusion_exclusion(hits3[["C", "A", "B"]])
    for key in ["union_ie", "union_direct", "best_single", "lift_over_best_single", "max_pairwise_overlap"]:
        assert r3[key] == pytest.approx(r_perm[key])

    with pytest.raises(ValueError, match=">= 1 line and >= 2 drugs"):
        coverage_inclusion_exclusion(pd.DataFrame({"A": [True]}))
    with pytest.raises(ValueError):
        coverage_inclusion_exclusion(pd.DataFrame({"A": [True, np.nan], "B": [False, True]}))


def test_coverage_ie_identity_under_python_O(tmp_path):
    script = tmp_path / "check_ie.py"
    script.write_text(
        "import pandas as pd\n"
        "from huijun.combo import coverage_inclusion_exclusion\n"
        "h = pd.DataFrame({'A': [True, False], 'B': [False, True]})\n"
        "r = coverage_inclusion_exclusion(h)\n"
        "if abs(r['union_ie'] - r['union_direct']) >= 1e-9:\n"
        "    raise SystemExit(1)\n"
        "raise SystemExit(0)\n"
    )
    p = subprocess.run([sys.executable, "-O", str(script)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_run_method_y_cases():
    gr_df = pd.DataFrame({
        "line_key": ["L1", "L2", "L3", "L1", "L2", "L3"],
        "Drug Name": ["A", "A", "A", "B", "B", "B"],
        "GRmax": [-0.20, 0.10, 0.10, 0.10, -0.20, 0.10],
    })
    res = run_method_y(gr_df, ["A", "B"], cutoff=-0.10)
    assert res is not None and res["union_ie"] == pytest.approx(2.0 / 3.0)

    assert run_method_y(pd.DataFrame({"line_key": ["L1"], "Drug Name": ["A"], "GRmax": [-0.20]}), ["A"], -0.10) is None
    assert run_method_y(pd.DataFrame({"line_key": ["L1", "L2"], "Drug Name": ["A", "A"], "GRmax": [-0.20, 0.10]}), ["A", "A"], -0.10) is None

    res_nan = run_method_y(
        pd.DataFrame({"line_key": ["L1", "L1"], "Drug Name": ["A", "B"], "GRmax": [-0.20, np.nan]}),
        ["A", "B"], -0.10,
    )
    assert res_nan is None or res_nan["n_lines"] == 0

    with pytest.raises(ValueError):
        run_method_y(
            pd.DataFrame({"line_key": ["L1", "L1"], "Drug Name": ["Drug-A", "DrugA"], "GRmax": [-0.20, 0.10]}),
            ["Drug-A", "DrugA"], -0.10,
        )

    res_dedup = run_method_y(
        pd.DataFrame({
            "line_key": ["L1", "L2", "L1", "L2"],
            "Drug Name": ["A", "A", "B", "B"],
            "GRmax": [-0.20, 0.10, 0.10, -0.20],
        }),
        ["A", "A", "B"], -0.10,
    )
    assert res_dedup is not None and res_dedup["union_ie"] == pytest.approx(1.0)
