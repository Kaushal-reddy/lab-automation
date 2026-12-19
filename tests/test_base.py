"""Tests for the Instrument base class."""

import logging

import pytest

from labauto.instruments.base import Instrument


def test_identify_sends_idn_and_strips_reply(mock_resource):
    mock_resource.replies["*IDN?"] = "SIMCO,PSU-1000,SIM0001,1.0\n"
    inst = Instrument(mock_resource)

    assert inst.identify() == "SIMCO,PSU-1000,SIM0001,1.0"
    assert mock_resource.sent == ["*IDN?"]


def test_reset_sends_rst(mock_resource):
    Instrument(mock_resource).reset()
    assert mock_resource.sent == ["*RST"]


def test_check_errors_empty_queue(mock_resource):
    mock_resource.replies["SYST:ERR?"] = '0,"No error"'
    assert Instrument(mock_resource).check_errors() == []


def test_check_errors_collects_until_no_error(mock_resource):
    mock_resource.replies["SYST:ERR?"] = [
        '-113,"Undefined header"',
        '-222,"Data out of range"',
        '+0,"No error"',
    ]
    errors = Instrument(mock_resource).check_errors()

    assert errors == ['-113,"Undefined header"', '-222,"Data out of range"']
    assert mock_resource.sent == ["SYST:ERR?"] * 3


def test_check_errors_gives_up_on_endless_queue(mock_resource):
    mock_resource.replies["SYST:ERR?"] = '-113,"Undefined header"'
    with pytest.raises(RuntimeError):
        Instrument(mock_resource).check_errors()


def test_query_float_parses_number(mock_resource):
    mock_resource.replies["MEAS:VOLT?"] = "+3.30012E+00\n"
    assert Instrument(mock_resource)._query_float("MEAS:VOLT?") == pytest.approx(3.30012)


def test_query_float_rejects_non_number(mock_resource):
    mock_resource.replies["MEAS:VOLT?"] = "OVERLOAD"
    with pytest.raises(ValueError):
        Instrument(mock_resource)._query_float("MEAS:VOLT?")


def test_context_manager_closes_resource(mock_resource):
    with Instrument(mock_resource):
        pass
    assert mock_resource.closed


def test_context_manager_closes_on_exception(mock_resource):
    with pytest.raises(ZeroDivisionError):
        with Instrument(mock_resource):
            1 / 0
    assert mock_resource.closed


def test_commands_and_responses_logged_at_debug(mock_resource, caplog):
    mock_resource.replies["*IDN?"] = "SIMCO,DMM-2000,SIM0002,1.0"
    inst = Instrument(mock_resource, name="dmm")

    with caplog.at_level(logging.DEBUG, logger="labauto.instruments.base"):
        inst.identify()

    messages = [record.getMessage() for record in caplog.records]
    assert "dmm <- *IDN?" in messages
    assert "dmm -> SIMCO,DMM-2000,SIM0002,1.0" in messages
