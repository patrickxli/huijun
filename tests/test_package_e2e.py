import sys

import numpy as np
import pandas as pd
import pytest

import huijun as hj
import huijun.cv as cvmod


def _feats(data):
    gr = hj.load_gr(data["dir"] / "gr.xlsx")
    return gr, hj.load_ccle_features(gr["Cell_Line"].unique(), data["dir"] / "expr.csv", data["dir"] / "Model.csv")


def test_hyphenated_names_all_match(data):
    _, f = _feats(data)
    assert len(f) == len(data["names"])  # strip().upper() alone would lose every 'MDA-MB-xxx' / 'BT-xx'


def test_default_entry_filter_ignores_junk_rows(data):
    _, f = _feats(data)
    assert f["raw_kill"].max() < 20  # junk rows hold 99.0; they must never be used
    assert f["model_id"].is_unique


def test_axes_track_latent_signal(data):
    _, f = _feats(data)
    r = np.corrcoef(f.sort_values("model_id")["raw_kill"], data["latent_kill"])[0, 1]
    assert r > 0.9


def test_load_gr_drops_infinite_and_averages_duplicates(data):
    gr = hj.load_gr(data["dir"] / "gr.xlsx")
    assert np.isfinite(gr["GRmax"]).all()
    assert not gr["Drug Name"].isin(["Bad", "Bad2"]).any()
    assert not gr.duplicated(["Cell_Line", "Drug Name"]).any()


def test_mutation_matrix_ignores_silent_and_drops_models_without_records(data):
    _, f = _feats(data)
    m = hj.load_mutation_matrix(data["dir"] / "mut.csv", f["model_id"], ["PIK3CA", "PTEN"])
    assert not set(m["model_id"]) & data["absent"]
    assert m["mut_PTEN"].sum() == 0  # only SILENT PTEN rows exist
    sub = m.set_index("model_id")["mut_PIK3CA"]
    in_file = set(pd.read_csv(data["dir"] / "mut.csv")["ModelID"]) | set(
        pd.read_csv(data["dir"] / "mut.csv").query("VariantInfo == 'SILENT'")["ModelID"])
    expected = {mid: v for mid, v in zip(data["ids"], data["pik3ca"]) if mid in in_file}
    assert set(sub.index) == in_file and all(sub[k] == v for k, v in expected.items())


def test_axisz_uses_training_statistics_only():
    tr = pd.DataFrame({"raw_arrest": [0.0, 2.0, 4.0], "raw_kill": [1.0, 1.5, 2.0]})
    te = pd.DataFrame({"raw_arrest": [102.0], "raw_kill": [1.75]})
    t = hj.AxisZ(axes=("raw_arrest", "raw_kill"), interaction=True).fit(tr)
    z = t.transform(te)
    assert z[0, 0] == pytest.approx((102 - 2.0) / 2.0)  # not re-centred on the test row
    assert z.shape[1] == 3 and z[0, 2] == pytest.approx(z[0, 0] * z[0, 1])


def test_no_class_weight_and_probabilities_stay_calibrated(data):
    m = hj.build_model(hj.make_specs([])["axes"])
    assert m.named_steps["lr"].class_weight is None
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"raw_arrest": rng.normal(size=3000), "raw_kill": rng.normal(size=3000)})
    y = rng.random(3000) < 1 / (1 + np.exp(-(1.5 * X["raw_kill"] - 2.2)))
    p = m.fit(X, y).predict_proba(X)[:, 1]
    assert p.mean() == pytest.approx(y.mean(), abs=0.02)


def test_quantile_cutoff_is_computed_from_training_folds_only(monkeypatch):
    rng = np.random.default_rng(1)
    n = 30
    X = pd.DataFrame({"raw_arrest": rng.normal(size=n), "raw_kill": rng.normal(size=n)})
    gr = rng.normal(size=n)
    sizes = []
    orig = hj.label_cutoff
    monkeypatch.setattr(cvmod, "label_cutoff", lambda g, *a, **k: (sizes.append(len(g)), orig(g, *a, **k))[1])
    hj.cv_scores(X, gr, {"axes": hj.make_specs([])["axes"]}, "quantile", -0.1, 0.3, n_splits=3, repeats=1, seed=0)
    assert sizes.count(n) == 1  # the single full-data call only assigns folds (stratification)
    assert all(s < n for s in sizes if s != n) and len(sizes) == 1 + 3


def _table(data, drug, n_perm=40, mode="auto"):
    gr, f = _feats(data)
    mut = hj.load_mutation_matrix(data["dir"] / "mut.csv", f["model_id"], ["PIK3CA", "PTEN"])
    f = f.merge(mut, on="model_id")
    cols = [c for c in f.columns if c.startswith("mut_")]
    d = gr[gr["Drug Name"] == drug].merge(f, on="line_key")
    return hj.evaluate_drug(d[["raw_arrest", "raw_kill", *cols]], d["GRmax"].to_numpy(float), hj.make_specs(cols),
                            mode, -0.10, 0.30, 5, 2, n_perm, 0)


def test_kill_axis_signal_is_recovered_for_cisplatin(data):
    t, info = _table(data, "Cisplatin")
    t = t.set_index("model")
    assert info["label_mode"] == "abs" and t.loc["kill", "auc"] > 0.85 and t.loc["kill", "perm_p"] < 0.05
    # Pooled out-of-fold AUC of an intercept-only model is <= 0.5 (training prevalence moves against the held-out
    # fold's prevalence); the permutation null carries the same bias, which is why p-values, not raw AUC, are the test.
    assert t.loc["prior", "auc"] <= 0.55


def test_mutation_signal_is_recovered_and_axes_alone_are_not(data):
    t, info = _table(data, "Alpelisib/BYL719")
    t = t.set_index("model")
    assert t.loc["mut", "auc"] > 0.9 and t.loc["mut", "perm_p"] < 0.05
    assert t.loc["axes", "auc"] < 0.75
    assert info["delta_perm_p"] > 0.05  # adding axes to mutation gives no significant gain over the best baseline


def test_pure_noise_drug_is_not_declared_significant_and_uses_quantile_mode(data):
    t, info = _table(data, "Palbociclib/PD0332991")
    assert info["label_mode"] == "quantile"  # no absolute positives exist
    assert t["auc"].max() < 0.85 and t["perm_p"].dropna().between(0, 1).all()


def test_bh_adjust_matches_hand_calculation_and_ignores_nan():
    q = hj.bh_adjust([0.01, 0.04, 0.03, 0.005, np.nan])
    assert q[:4] == pytest.approx([0.02, 0.04, 0.04, 0.02]) and np.isnan(q[4])
    assert (hj.bh_adjust([0.9, 0.95]) <= 1).all()


def test_null_auc_mean_is_reported(data):
    t, _ = _table(data, "Cisplatin")
    assert t.loc[t["model"] == "kill", "null_auc_mean"].iloc[0] < 0.65  # null sits near/below 0.5, far under observed


def test_insufficient_positives_are_reported_not_crashed():
    X = pd.DataFrame({"raw_arrest": np.arange(10.0), "raw_kill": np.arange(10.0)[::-1]})
    gr = np.array([-0.5, -0.4] + [0.3] * 8)
    t, info = hj.evaluate_drug(X, gr, hj.make_specs([]), "abs", -0.1, 0.3, 5, 2, 5, 0)
    assert t.empty and info["status"].startswith("insufficient")


def test_method_y_warns_about_missing_drugs_and_ie_equals_union(data, capsys):
    gr = hj.load_gr(data["dir"] / "gr.xlsx")
    res = hj.run_method_y(gr, ["Cisplatin", "Everolimus", "Trametinib/GSK1120212", "NotADrug"], -0.10)
    out = capsys.readouterr().out
    assert "NotADrug" in out and res["union_ie"] == pytest.approx(res["union_direct"])
    assert res["union_ie"] >= res["best_single"]


def test_end_to_end_cli(data, tmp_path, monkeypatch, capsys):
    d = data["dir"]
    argv = ["x", "--gr-xlsx", str(d / "gr.xlsx"), "--expr", str(d / "expr.csv"), "--model", str(d / "Model.csv"),
            "--mutations", str(d / "mut.csv"), "--mut-genes", "PIK3CA", "--drugs", "Cisplatin", "Alpelisib/BYL719",
            "--n-perm", "20", "--repeats", "2", "--out-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    hj.main()
    res = pd.read_csv(tmp_path / "cv_results.csv")
    assert {"prior", "arrest", "kill", "axes", "mut", "axes+mut"} <= set(res["model"])
    assert "perm_q" in res.columns and res["perm_q"].dropna().between(0, 1).all()
    assert (tmp_path / "features.csv").exists()
    assert "Benjamini-Hochberg" in capsys.readouterr().out


# ----------------------------------------------------------------------------- Method X (frozen scorecard)
def _xframe(data, drug="Cisplatin"):
    gr, f = _feats(data)
    return gr[gr["Drug Name"] == drug].merge(f, on="line_key").reset_index(drop=True)


def test_features_carry_naive_shift_computed_against_pan_ccle_median(data):
    _, f = _feats(data)
    assert (f["naive_global_shift"] > 0).all() and f["naive_global_shift"].notna().all()


def test_scorecard_is_frozen_on_calibration_rows_only(data):
    df = _xframe(data)
    cal, test = hj.split_cal_test(df, "GRmax", -0.10, 0.6, 1)
    card = hj.fit_method_x(cal)
    assert card.predict(cal)["z_kill"].mean() == pytest.approx(0.0, abs=1e-9)
    shifted = test.copy()
    shifted["raw_kill"] += 100.0
    assert card.predict(shifted)["z_kill"].mean() > 50  # scaled with CAL statistics, not re-standardised on test
    one_by_one = [card.predict(test.iloc[[i]])["implied_kill_prob"].iloc[0] for i in range(len(test))]
    np.testing.assert_allclose(card.predict(test)["implied_kill_prob"], one_by_one)  # no dependence on other test rows


def test_thresholds_come_from_calibration_and_are_recorded(data):
    df = _xframe(data)
    cal, _ = hj.split_cal_test(df, "GRmax", -0.10, 0.6, 1)
    card = hj.fit_method_x(cal, naive_quantile=0.5, prob_threshold=0.7)
    assert card.naive_threshold == pytest.approx(cal["naive_global_shift"].median())
    assert card.provenance["prob_threshold_source"] == "user_chosen" and card.provenance["n_cal"] == len(cal)
    assert card.provenance["cal_prevalence"] == pytest.approx((cal["GRmax"] <= -0.10).mean())


def test_truth_aware_flags_are_consistent(data):
    df = _xframe(data)
    cal, test = hj.split_cal_test(df, "GRmax", -0.10, 0.6, 1)
    scored, m = hj.fit_method_x(cal).evaluate(test)
    assert not (scored["rescued_false_positive"] & scored["true_kill"]).any()
    assert not (scored["missed_kill"] & ~scored["true_kill"]).any()
    assert (scored["rescued_false_positive"] | scored["missed_kill"]).sum() == scored["naive_unconfirmed"].sum()
    assert m["rescued_false_positives"] + m["missed_kills_vs_naive"] == scored["naive_unconfirmed"].sum()


def test_split_is_stratified_disjoint_and_deterministic(data):
    df = _xframe(data)
    cal, test = hj.split_cal_test(df, "GRmax", -0.10, 0.6, 5)
    assert set(cal["line_key"]).isdisjoint(test["line_key"]) and len(cal) + len(test) == len(df)
    assert (test["GRmax"] <= -0.10).sum() >= 1 and (cal["GRmax"] <= -0.10).sum() >= 1
    again = hj.split_cal_test(df, "GRmax", -0.10, 0.6, 5)[1]["line_key"].tolist()
    assert again == test["line_key"].tolist()


def test_fit_refuses_degenerate_or_tiny_calibration_sets(data):
    df = _xframe(data, "Palbociclib/PD0332991")  # no absolute kills exist
    with pytest.raises(hj.InsufficientDataError):
        hj.fit_method_x(df)
    cis = _xframe(data)
    with pytest.raises(hj.InsufficientDataError):
        hj.fit_method_x(cis.iloc[:8])
    assert hj.fit_method_x(cis.iloc[:8], allow_small=True) if (cis.iloc[:8]["GRmax"] <= -0.1).any() else True


def test_kill_signal_is_recovered_and_naive_baseline_has_more_false_positives(data, tmp_path):
    df = _xframe(data)
    out = hj.run_method_x(df, "Cisplatin", -0.10, 0.5, 0.75, 0.6, seed=0, repeats=60, out_dir=tmp_path)
    rep = out["repeated"]
    assert rep["median"]["roc_auc"] > 0.85 and rep["median"]["brier_skill"] > 0.2
    assert rep["median"]["scorecard_fpr"] <= rep["median"]["naive_fpr"]
    written = pd.read_csv(next(tmp_path.glob("method_x_test_*.csv")))
    assert set(written["data_source"]) == {"ccle_baseline_expression"} and "implied_kill_prob" in written.columns


def test_run_method_x_skips_cytostatic_drug_without_crashing(data, tmp_path, capsys):
    assert hj.run_method_x(_xframe(data, "Palbociclib/PD0332991"), "Palbociclib", -0.10, 0.65, 0.75, 0.6, 0, 5, tmp_path) is None
    assert "SKIP" in capsys.readouterr().out


def test_cli_method_x_only(data, tmp_path, monkeypatch, capsys):
    d = data["dir"]
    monkeypatch.setattr(sys, "argv", ["x", "--gr-xlsx", str(d / "gr.xlsx"), "--expr", str(d / "expr.csv"),
                                      "--model", str(d / "Model.csv"), "--mutations", str(d / "mut.csv"), "--drugs", "Cisplatin",
                                      "--analysis", "method_x", "--x-repeats", "20", "--out-dir", str(tmp_path)])
    hj.main()
    assert "Method X: Cisplatin" in capsys.readouterr().out
    assert (tmp_path / "method_x_test_CISPLATIN.csv").exists() and not (tmp_path / "cv_results.csv").exists()


def test_analysis_flag_gates_method_y_and_module_entry_point_works(data, tmp_path):
    import subprocess

    d = data["dir"]
    base = [sys.executable, "-m", "huijun", "--gr-xlsx", str(d / "gr.xlsx"), "--expr", str(d / "expr.csv"),
            "--model", str(d / "Model.csv"), "--mutations", str(d / "mut.csv"), "--drugs", "Cisplatin", "Everolimus",
            "--x-repeats", "5", "--out-dir", str(tmp_path)]
    x_only = subprocess.run(base + ["--analysis", "method_x"], capture_output=True, text=True)
    assert x_only.returncode == 0 and "Method X: Cisplatin" in x_only.stdout and "[Method Y]" not in x_only.stdout
    y_only = subprocess.run(base + ["--analysis", "method_y"], capture_output=True, text=True)
    assert y_only.returncode == 0 and "[Method Y]" in y_only.stdout and "Method X:" not in y_only.stdout
