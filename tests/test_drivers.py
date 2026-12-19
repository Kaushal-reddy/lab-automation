"""Tests for the PowerSupply, DMM and ElectronicLoad drivers."""

import math

import pytest

from labauto.instruments import DMM, ElectronicLoad, PowerSupply
from labauto.instruments.base import format_number

# --- SCPI strings sent -------------------------------------------------------


@pytest.mark.parametrize(
    "call, expected",
    [
        (lambda psu: psu.set_voltage(5.0), "VOLT 5"),
        (lambda psu: psu.set_voltage(3.3), "VOLT 3.3"),
        (lambda psu: psu.set_current_limit(1.0), "CURR 1"),
        (lambda psu: psu.output(True), "OUTP ON"),
        (lambda psu: psu.output(False), "OUTP OFF"),
    ],
)
def test_power_supply_commands(mock_resource, call, expected):
    call(PowerSupply(mock_resource))
    assert mock_resource.sent == [expected]


@pytest.mark.parametrize(
    "call, expected",
    [
        (lambda load: load.set_current(0.25), "CURR 0.25"),
        (lambda load: load.set_current(0), "CURR 0"),
        (lambda load: load.input(True), "INP ON"),
        (lambda load: load.input(False), "INP OFF"),
    ],
)
def test_eload_commands(mock_resource, call, expected):
    call(ElectronicLoad(mock_resource))
    assert mock_resource.sent == [expected]


# --- Response parsing ---------------------------------------------------------


def test_power_supply_measurements(mock_resource):
    mock_resource.replies["MEAS:VOLT?"] = "+5.00010E+00\n"
    mock_resource.replies["MEAS:CURR?"] = "1.0050E-02"
    psu = PowerSupply(mock_resource)

    assert psu.measure_voltage() == pytest.approx(5.0001)
    assert psu.measure_current() == pytest.approx(0.01005)
    assert mock_resource.sent == ["MEAS:VOLT?", "MEAS:CURR?"]


def test_dmm_measure_dc_voltage(mock_resource):
    mock_resource.replies["MEAS:VOLT:DC?"] = "3.29987"
    assert DMM(mock_resource).measure_dc_voltage() == pytest.approx(3.29987)
    assert mock_resource.sent == ["MEAS:VOLT:DC?"]


def test_eload_measure_voltage(mock_resource):
    mock_resource.replies["MEAS:VOLT?"] = "3.2950"
    assert ElectronicLoad(mock_resource).measure_voltage() == pytest.approx(3.295)
    assert mock_resource.sent == ["MEAS:VOLT?"]


def test_non_numeric_reading_raises(mock_resource):
    mock_resource.replies["MEAS:VOLT:DC?"] = "OVERLOAD"
    with pytest.raises(ValueError):
        DMM(mock_resource).measure_dc_voltage()


# --- Argument validation ------------------------------------------------------


@pytest.mark.parametrize("bad", [-0.1, math.nan, math.inf])
def test_power_supply_rejects_invalid_numbers(mock_resource, bad):
    psu = PowerSupply(mock_resource)
    with pytest.raises(ValueError):
        psu.set_voltage(bad)
    with pytest.raises(ValueError):
        psu.set_current_limit(bad)
    assert mock_resource.sent == []


@pytest.mark.parametrize("bad", [-0.1, math.nan, math.inf])
def test_eload_rejects_invalid_current(mock_resource, bad):
    with pytest.raises(ValueError):
        ElectronicLoad(mock_resource).set_current(bad)
    assert mock_resource.sent == []


@pytest.mark.parametrize("bad", ["off", 1, 0, None])
def test_on_off_requires_bool(mock_resource, bad):
    with pytest.raises(TypeError):
        PowerSupply(mock_resource).output(bad)
    with pytest.raises(TypeError):
        ElectronicLoad(mock_resource).input(bad)
    assert mock_resource.sent == []


# --- Number formatting --------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [(3.3, "3.3"), (5.0, "5"), (0.00001, "0.00001"), (0.0, "0"), (12.5, "12.5")],
)
def test_format_number_plain_decimal(value, expected):
    assert format_number(value) == expected
