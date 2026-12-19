"""Tests for the sequencer: sweep expansion, unit planning and end-to-end runs on the sim backend."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from labauto import backend
from labauto.sequencer import (
    CSV_COLUMNS,
    Sequencer,
    RunAborted,
    plan_units,
    run_test,
    sweep_values,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_SIM = REPO_ROOT / "configs" / "bench_sim.yaml"


def write_config(tmp_path, **overrides):
    """Write a small test config to tmp_path and return its path."""
    config = {
        "test": "line_regulation",
        "bench": str(BENCH_SIM),
        "dut": {"units": 2, "include_bad_unit": True},
        "setup": {"psu_current_limit": 1.0, "settle_s": 0.0},
        "sweep": {"vin": {"start": 4.5, "stop": 5.0, "step": 0.25}, "i_load": [0.0, 0.1]},
        "limits": {"vout_min": 3.25, "vout_max": 3.35},
    }
    config.update(overrides)
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


# --- sweep expansion -----------------------------------------------------------


def test_sweep_range_includes_stop_without_float_error():
    values = sweep_values({"start": 3.0, "stop": 6.0, "step": 0.1})
    assert len(values) == 31
    assert values[0] == 3.0
    assert values[7] == 3.7
    assert values[-1] == 6.0


def test_sweep_range_stop_off_grid():
    assert sweep_values({"start": 0.0, "stop": 0.25, "step": 0.1}) == [0.0, 0.1, 0.2]


def test_sweep_list_and_scalar():
    assert sweep_values([0.01, 0.1]) == [0.01, 0.1]
    assert sweep_values(5) == [5.0]


@pytest.mark.parametrize(
    "spec",
    [
        {"start": 1.0, "stop": 2.0, "step": 0.0},
        {"start": 2.0, "stop": 1.0, "step": 0.1},
        {"start": 1.0, "stop": 2.0},
        [],
        "5V",
    ],
)
def test_sweep_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        sweep_values(spec)


# --- unit planning -------------------------------------------------------------


def test_plan_units_sim_with_bad_unit():
    bench = backend.load_bench_config(BENCH_SIM)
    units = plan_units({"dut": {"units": 3, "include_bad_unit": True}}, bench)
    assert [u.unit_id for u in units] == ["unit_01", "unit_02", "unit_03"]
    assert [u.out_of_spec for u in units] == [False, False, True]
    assert [u.seed for u in units] == [1, 2, 3]


def test_plan_units_visa_is_single_dut():
    bench = {"backend": "visa", "instruments": {"psu": {"type": "power_supply", "address": "X"}}}
    units = plan_units({"dut": {"units": 5, "unit_id": "board_A"}}, bench)
    assert [u.unit_id for u in units] == ["board_A"]
    assert units[0].seed is None


# --- end to end ----------------------------------------------------------------


def test_end_to_end_writes_csv_and_json(tmp_path):
    config_path = write_config(tmp_path)
    result = run_test(config_path, tmp_path / "results")

    df = pd.read_csv(result.csv_path)
    assert list(df.columns) == CSV_COLUMNS
    # 2 units x 3 vin x 2 i_load
    assert len(df) == 12 == result.rows
    assert sorted(df["unit_id"].unique()) == ["unit_01", "unit_02"]
    assert sorted(df["vin_set"].unique()) == [4.5, 4.75, 5.0]
    assert sorted(df["i_load_set"].unique()) == [0.0, 0.1]
    # Readings are physically sensible for a 3.3 V LDO in regulation.
    assert df["vout_meas"].between(3.2, 3.4).all()
    assert (df["vin_meas"] - df["vin_set"]).abs().max() < 1e-9
    assert (df["iin_meas"] >= df["i_load_set"]).all()

    meta = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert meta["status"] == "completed"
    assert meta["backend"] == "sim"
    assert meta["simulated"] is True
    assert meta["rows"] == 12
    assert meta["test_config"]["test"] == "line_regulation"
    assert meta["instruments"]["psu"] == "SIMCO,PSU-1000,SIM0001,1.0"
    assert set(meta["instruments"]) == {"psu", "dmm", "eload"}
    assert meta["start_time"] <= meta["end_time"]
    assert result.csv_path.name.startswith("line_regulation_")
    assert result.json_path.stem == result.csv_path.stem


def test_runs_are_reproducible(tmp_path):
    config_path = write_config(tmp_path)
    first = pd.read_csv(run_test(config_path, tmp_path / "a").csv_path)
    second = pd.read_csv(run_test(config_path, tmp_path / "b").csv_path)
    assert first["vout_meas"].tolist() == second["vout_meas"].tolist()


def test_settle_time_is_waited(tmp_path):
    config_path = write_config(tmp_path, setup={"psu_current_limit": 1.0, "settle_s": 0.2})
    waits = []
    Sequencer(config_path, tmp_path / "results", sleep=waits.append).run()
    assert waits == [0.2] * 12


def test_outputs_turned_off_and_json_written_on_failure(tmp_path, monkeypatch):
    benches = []
    original_create = backend.create_sim_bench

    def capture_bench(*args, **kwargs):
        bench = original_create(*args, **kwargs)
        benches.append(bench)
        return bench

    monkeypatch.setattr(backend, "create_sim_bench", capture_bench)

    calls = {"n": 0}

    def failing_measure(self):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("DMM fell off the bench")
        return 3.3

    monkeypatch.setattr("labauto.instruments.dmm.DMM.measure_dc_voltage", failing_measure)

    config_path = write_config(tmp_path)
    results_dir = tmp_path / "results"
    with pytest.raises(RunAborted, match="DMM fell off the bench"):
        run_test(config_path, results_dir)

    bench = benches[0]
    assert bench.psu.output_on is False
    assert bench.load.input_on is False

    json_path = next(results_dir.glob("*.json"))
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    assert meta["status"] == "aborted"
    assert "DMM fell off the bench" in meta["error"]
    assert meta["rows"] == 0  # failed on the first unit before it finished

    partial = pd.read_csv(json_path.with_suffix(".csv"))
    assert len(partial) == 2  # the two points measured before the failure were flushed


def test_bench_path_resolved_relative_to_repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # run from somewhere other than the repo root
    seq = Sequencer(REPO_ROOT / "configs" / "line_regulation.yaml", tmp_path / "results")
    assert seq.bench_config_path == BENCH_SIM.resolve()
    assert len(seq.vin_points) == 31
    assert len(seq.units) == 5


def test_invalid_test_config_rejected(tmp_path):
    path = write_config(tmp_path, sweep={"vin": [5.0]})  # no i_load
    with pytest.raises(ValueError, match="i_load"):
        Sequencer(path, tmp_path / "results")


@pytest.mark.parametrize(
    "name, n_vin, n_load",
    [("line_regulation", 31, 1), ("load_regulation", 1, 11), ("dropout", 121, 6)],
)
def test_shipped_configs_load(tmp_path, name, n_vin, n_load):
    seq = Sequencer(REPO_ROOT / "configs" / f"{name}.yaml", tmp_path / "results")
    assert seq.test_config["test"] == name
    assert len(seq.vin_points) == n_vin
    assert len(seq.i_load_points) == n_load
    assert [u.out_of_spec for u in seq.units] == [False] * 4 + [True]


def test_sidecar_paths_relative_to_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    result = run_test(REPO_ROOT / "configs" / "load_regulation.yaml", tmp_path / "results")
    meta = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert meta["test_config_path"] == "configs/load_regulation.yaml"
    assert meta["bench_config_path"] == "configs/bench_sim.yaml"
