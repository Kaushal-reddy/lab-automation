"""Tests for metrics, pass/fail evaluation and the report."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from labauto import analysis
from labauto.analysis import (
    MetricResult,
    Run,
    analyze,
    check_max,
    dropout_voltages,
    efficiency,
    line_regulation_mv_per_v,
    load_regulation,
    unit_verdicts,
)
from labauto.sequencer import run_test
from labauto.sim.ldo_model import LDOModel, LDOParams

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS = REPO_ROOT / "configs"


def model_data(model, vins, i_loads, unit_id="unit_01"):
    """Measurement-shaped DataFrame generated straight from the model (no instruments)."""
    rows = []
    for vin in vins:
        for i_load in i_loads:
            rows.append(
                {
                    "unit_id": unit_id,
                    "vin_set": vin,
                    "i_load_set": i_load,
                    "vin_meas": vin,
                    "iin_meas": model.input_current(vin, i_load),
                    "vout_meas": model.vout(vin, i_load),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def quiet_model():
    return LDOModel(LDOParams(noise_rms=0.0))


# --- metrics on noise-free model data ------------------------------------------


def test_line_regulation_matches_model(quiet_model):
    data = model_data(quiet_model, np.arange(3.0, 6.01, 0.1), [0.01])
    # Model line_reg is 0.002 V/V = 2 mV/V; the dropout region below 3.8 V is excluded.
    assert line_regulation_mv_per_v(data, evaluate_above_vin=3.8) == pytest.approx(2.0, abs=1e-6)


def test_line_regulation_dropout_region_would_bias_fit(quiet_model):
    data = model_data(quiet_model, np.arange(3.0, 6.01, 0.1), [0.01])
    # Including dropout points makes the slope far too large: the exclusion matters.
    assert line_regulation_mv_per_v(data, evaluate_above_vin=0.0) > 50


def test_line_regulation_with_noise_is_close(quiet_model):
    noisy = LDOModel(seed=11)
    data = model_data(noisy, np.arange(3.0, 6.01, 0.1), [0.01])
    assert line_regulation_mv_per_v(data, evaluate_above_vin=3.8) == pytest.approx(2.0, abs=0.5)


def test_load_regulation_matches_model(quiet_model):
    data = model_data(quiet_model, [5.0], np.arange(0.0, 0.501, 0.05))
    mv_per_a, pct = load_regulation(data)
    assert mv_per_a == pytest.approx(20.0, abs=1e-6)  # r_out = 20 mohm
    assert pct == pytest.approx(0.02 * 0.5 / 3.3 * 100, rel=1e-6)


def test_dropout_matches_model(quiet_model):
    loads = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    data = model_data(quiet_model, np.round(np.arange(3.0, 4.201, 0.01), 9), loads)
    table = dropout_voltages(data, threshold_mv=100, regulation_fit_above_vin=3.9)
    expected = [quiet_model.dropout_voltage(i) for i in loads]
    assert table["i_load_a"].tolist() == loads
    np.testing.assert_allclose(table["dropout_v"], expected, atol=1e-6)


def test_dropout_not_reached_is_nan(quiet_model):
    data = model_data(quiet_model, np.arange(3.9, 4.21, 0.01), [0.1])  # sweep never low enough
    table = dropout_voltages(data, threshold_mv=100, regulation_fit_above_vin=3.9)
    assert math.isnan(table["dropout_v"].iloc[0])


def test_efficiency_formula():
    data = pd.DataFrame(
        {"vin_meas": [5.0, 5.0], "iin_meas": [0.1, 0.0], "vout_meas": [3.3, 3.3], "i_load_set": [0.1, 0.0]}
    )
    eff = efficiency(data)
    assert eff.iloc[0] == pytest.approx(3.3 / 5.0)
    assert math.isnan(eff.iloc[1])  # no input power


# --- pass/fail helpers ----------------------------------------------------------


def test_check_max_handles_missing_limit_and_nan():
    assert check_max("u", "m", 1.0, "V", None).passed is None
    assert check_max("u", "m", math.nan, "V", 2.0).passed is False
    assert check_max("u", "m", -1.5, "V", 2.0).passed is True  # magnitude is compared
    assert check_max("u", "m", np.float64(3.0), "V", 2.0).passed is False  # plain bool, not numpy


def test_unit_verdicts_ignore_metrics_without_limits():
    results = [
        MetricResult("a", "m1", 1.0, "V", "-", None),
        MetricResult("a", "m2", 1.0, "V", "<= 2", True),
        MetricResult("b", "m2", 3.0, "V", "<= 2", False),
    ]
    assert unit_verdicts(results) == {"a": True, "b": False}


def test_unknown_test_type_rejected(quiet_model):
    run = Run(Path("x.csv"), model_data(quiet_model, [5.0], [0.0]), {"test_config": {"test": "psrr"}})
    with pytest.raises(ValueError, match="psrr"):
        analyze(run)


# --- end to end on the simulated bench -----------------------------------------


@pytest.fixture(scope="module")
def sim_runs(tmp_path_factory):
    """Run all three shipped configs once on the sim backend."""
    out = tmp_path_factory.mktemp("results")
    return {name: run_test(CONFIGS / f"{name}.yaml", out).csv_path for name in analysis.TESTS}


def test_bad_unit_fails_load_regulation_good_units_pass(sim_runs):
    results = analyze(analysis.load_run(sim_runs["load_regulation"]))
    verdicts = unit_verdicts(results)
    assert verdicts == {"unit_01": True, "unit_02": True, "unit_03": True, "unit_04": True, "unit_05": False}
    failing = {r.metric for r in results if r.unit_id == "unit_05" and r.passed is False}
    assert "load regulation" in failing


@pytest.mark.parametrize("test", ["line_regulation", "dropout"])
def test_all_units_pass_tests_the_defect_does_not_affect(sim_runs, test):
    # The bad unit only has high output resistance, which line regulation at light load
    # and dropout do not screen for.
    verdicts = unit_verdicts(analyze(analysis.load_run(sim_runs[test])))
    assert len(verdicts) == 5
    assert all(verdicts.values())


def test_make_report_cli_writes_report_and_plots(sim_runs, tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_report", REPO_ROOT / "scripts" / "make_report.py")
    make_report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make_report)

    csvs = [str(sim_runs[name]) for name in analysis.TESTS]
    assert make_report.main([*csvs, "--out-dir", str(tmp_path)]) == 0

    reports = list(tmp_path.glob("report_*.md"))
    assert len(reports) == 1
    text = reports[0].read_text(encoding="utf-8")
    assert "Simulated data" in text
    # Columns follow the CSV order: line_regulation, load_regulation, dropout.
    assert "| Unit | line_regulation | load_regulation | dropout | Overall |" in text
    assert "| unit_05 | PASS | **FAIL** | PASS | **FAIL** |" in text
    assert "| unit_01 | PASS | PASS | PASS | PASS |" in text

    pngs = sorted(tmp_path.glob("*.png"))
    assert len(pngs) == 5  # 2 line reg + 1 load reg + 2 dropout
    for png in pngs:
        assert png.stat().st_size > 10_000
        assert f"]({png.name})" in text


def test_load_run_requires_sidecar(tmp_path):
    csv_path = tmp_path / "orphan.csv"
    csv_path.write_text("unit_id,vin_set\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="sidecar"):
        analysis.load_run(csv_path)
