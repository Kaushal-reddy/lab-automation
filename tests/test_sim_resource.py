"""Tests for SimBench and SimResource, including the drivers running against them."""

import pytest

from labauto.instruments import DMM, ElectronicLoad, PowerSupply
from labauto.sim.bench import SimBench
from labauto.sim.ldo_model import LDOModel, LDOParams
from labauto.sim.sim_resource import (
    DEFAULT_IDN,
    ERROR_QUEUE_SIZE,
    NO_ERROR,
    QUEUE_OVERFLOW,
    UNDEFINED_HEADER,
    ResourceClosedError,
    SimResource,
    SimTimeoutError,
    format_reading,
    parse_command,
)


@pytest.fixture
def bench():
    """A bench with a noise-free nominal LDO, for exact readings."""
    return SimBench(LDOModel(LDOParams(noise_rms=0.0)))


@pytest.fixture
def psu_res(bench):
    return SimResource("power_supply", bench)


@pytest.fixture
def dmm_res(bench):
    return SimResource("dmm", bench)


@pytest.fixture
def load_res(bench):
    return SimResource("eload", bench)


# --- parsing ---------------------------------------------------------------


@pytest.mark.parametrize(
    "command, expected",
    [
        ("VOLT 3.3", ("VOLT", "3.3")),
        ("volt 3.3", ("VOLT", "3.3")),
        ("VOLTage 3.3", ("VOLT", "3.3")),
        (":MEASure:VOLTage:DC?", ("MEAS:VOLT:DC?", None)),
        ("  OUTP ON\n", ("OUTP", "ON")),
        ("*IDN?", ("*IDN?", None)),
        ("SYSTem:ERRor?", ("SYST:ERR?", None)),
    ],
)
def test_parse_command(command, expected):
    assert parse_command(command) == expected


def test_format_reading_round_trips():
    assert format_reading(3.29812) == "+3.298120E+00"
    assert float(format_reading(0.000123)) == pytest.approx(0.000123)


# --- bench state -----------------------------------------------------------


def test_psu_commands_update_bench(bench, psu_res):
    psu_res.write("VOLT 5.0")
    psu_res.write("CURR 1.0")
    psu_res.write("OUTP ON")
    assert bench.psu.voltage_v == 5.0
    assert bench.psu.current_limit_a == 1.0
    assert bench.psu.output_on is True


def test_load_commands_update_bench(bench, load_res):
    load_res.write("CURR 0.25")
    load_res.write("INP ON")
    assert bench.load.current_a == 0.25
    assert bench.load.input_on is True


def test_dmm_reads_model_output(bench, psu_res, dmm_res, load_res):
    psu_res.write("VOLT 5.0")
    psu_res.write("OUTP ON")
    load_res.write("CURR 0.1")
    load_res.write("INP ON")
    # Nominal model at 5 V in, 0.1 A load: 3.3 - 0.02 * 0.1 = 3.298 V
    assert float(dmm_res.query("MEAS:VOLT:DC?")) == pytest.approx(3.298)
    assert float(load_res.query("MEAS:VOLT?")) == pytest.approx(3.298)
    assert float(psu_res.query("MEAS:VOLT?")) == pytest.approx(5.0)
    assert float(psu_res.query("MEAS:CURR?")) == pytest.approx(0.1 + 50e-6)


def test_psu_output_off_leaves_dut_unpowered(psu_res, dmm_res):
    psu_res.write("VOLT 5.0")
    psu_res.write("OUTP OFF")
    assert float(dmm_res.query("MEAS:VOLT:DC?")) == 0.0
    assert float(psu_res.query("MEAS:VOLT?")) == 0.0
    assert float(psu_res.query("MEAS:CURR?")) == 0.0


def test_load_input_off_means_no_load_current(bench, psu_res, load_res, dmm_res):
    psu_res.write("VOLT 5.0")
    psu_res.write("OUTP ON")
    load_res.write("CURR 0.4")
    load_res.write("INP OFF")
    assert bench.dut_i_load_a() == 0.0
    assert float(dmm_res.query("MEAS:VOLT:DC?")) == pytest.approx(3.300)
    assert float(psu_res.query("MEAS:CURR?")) == pytest.approx(50e-6)


def test_rst_resets_only_that_instrument(bench, psu_res, load_res):
    psu_res.write("VOLT 5.0")
    psu_res.write("OUTP ON")
    load_res.write("CURR 0.2")
    load_res.write("INP ON")
    psu_res.write("*RST")
    assert bench.psu.output_on is False
    assert bench.psu.voltage_v == 0.0
    assert bench.load.input_on is True


def test_idn_is_distinct_per_instrument(psu_res, dmm_res, load_res):
    idns = {psu_res.query("*IDN?"), dmm_res.query("*IDN?"), load_res.query("*IDN?")}
    assert idns == set(DEFAULT_IDN.values())
    assert psu_res.query("*IDN?") == "SIMCO,PSU-1000,SIM0001,1.0"


def test_settle_delay_is_applied(bench, monkeypatch):
    delays = []
    monkeypatch.setattr("labauto.sim.sim_resource.time.sleep", delays.append)
    dmm = SimResource("dmm", bench, settle_delay_s=0.05)
    dmm.query("MEAS:VOLT:DC?")
    assert delays == [0.05]


# --- error queue -----------------------------------------------------------


def test_empty_error_queue(psu_res):
    assert psu_res.query("SYST:ERR?") == NO_ERROR


def test_unknown_command_adds_error(psu_res):
    psu_res.write("FOO:BAR 1")
    assert psu_res.query("SYST:ERR?") == UNDEFINED_HEADER
    assert psu_res.query("SYST:ERR?") == NO_ERROR


def test_command_for_another_instrument_is_undefined(dmm_res):
    # A DMM has no output to switch on.
    dmm_res.write("OUTP ON")
    assert dmm_res.query("SYST:ERR?") == UNDEFINED_HEADER


@pytest.mark.parametrize(
    "command, error_code",
    [
        ("VOLT", "-109"),  # missing parameter
        ("VOLT abc", "-104"),  # not a number
        ("VOLT -1", "-222"),  # out of range
        ("VOLT 100", "-222"),  # above instrument range
        ("OUTP MAYBE", "-104"),  # not ON/OFF
        ("*RST 1", "-108"),  # parameter not allowed
    ],
)
def test_bad_parameters_add_errors(bench, psu_res, command, error_code):
    psu_res.write("VOLT 2.0")
    psu_res.write(command)
    assert psu_res.query("SYST:ERR?").startswith(error_code + ",")
    assert bench.psu.voltage_v == 2.0  # setting unchanged


def test_cls_clears_error_queue(psu_res):
    psu_res.write("FOO")
    psu_res.write("*CLS")
    assert psu_res.query("SYST:ERR?") == NO_ERROR


def test_error_queue_overflow(psu_res):
    for _ in range(ERROR_QUEUE_SIZE + 5):
        psu_res.write("FOO")
    errors = [psu_res.query("SYST:ERR?") for _ in range(ERROR_QUEUE_SIZE)]
    assert errors[-1] == QUEUE_OVERFLOW
    assert psu_res.query("SYST:ERR?") == NO_ERROR


def test_query_without_response_times_out(psu_res):
    with pytest.raises(SimTimeoutError):
        psu_res.query("VOLT 3.3")


def test_closed_resource_rejects_commands(psu_res):
    psu_res.close()
    with pytest.raises(ResourceClosedError):
        psu_res.query("*IDN?")


def test_unknown_kind_rejected(bench):
    with pytest.raises(ValueError):
        SimResource("oscilloscope", bench)


# --- drivers against the simulator -----------------------------------------


def test_drivers_run_against_sim_bench(bench):
    psu = PowerSupply(SimResource("power_supply", bench), name="psu")
    dmm = DMM(SimResource("dmm", bench), name="dmm")
    load = ElectronicLoad(SimResource("eload", bench), name="eload")

    psu.set_current_limit(1.0)
    psu.set_voltage(4.0)
    psu.output(True)
    load.set_current(0.2)
    load.input(True)

    # 3.3 + 0.002 * (4 - 5) - 0.02 * 0.2 = 3.294 V
    assert dmm.measure_dc_voltage() == pytest.approx(3.294)
    assert load.measure_voltage() == pytest.approx(3.294)
    assert psu.measure_voltage() == pytest.approx(4.0)
    assert psu.measure_current() == pytest.approx(0.2 + 50e-6)
    for instrument in (psu, dmm, load):
        assert instrument.check_errors() == []


def test_driver_check_errors_reports_sim_errors(bench):
    resource = SimResource("power_supply", bench)
    psu = PowerSupply(resource, name="psu")
    resource.write("BOGUS")
    resource.write("ALSO:BOGUS")
    assert psu.check_errors() == [UNDEFINED_HEADER, UNDEFINED_HEADER]


def test_driver_sees_dropout_on_sim_bench(bench):
    psu = PowerSupply(SimResource("power_supply", bench))
    dmm = DMM(SimResource("dmm", bench))
    load = ElectronicLoad(SimResource("eload", bench))
    psu.set_voltage(3.3)
    psu.output(True)
    load.set_current(0.1)
    load.input(True)
    # Dropout: 3.3 - (0.1 + 0.4 * 0.1) = 3.16 V
    assert dmm.measure_dc_voltage() == pytest.approx(3.16)
