"""Tests for the LDO DUT model."""

import math

import numpy as np
import pytest

from labauto.sim.ldo_model import (
    OUT_OF_SPEC_R_OUT_FACTOR,
    VARIATION_REL,
    LDOModel,
    LDOParams,
)


@pytest.fixture
def quiet_model():
    """Default parameters with noise turned off, for exact checks."""
    return LDOModel(LDOParams(noise_rms=0.0))


# --- regulation region ---


def test_vout_nominal_at_reference_point(quiet_model):
    assert quiet_model.vout_ideal(5.0, 0.0) == pytest.approx(3.300)


def test_line_regulation_term(quiet_model):
    # +1 V of input above vin_ref adds line_reg (2 mV) to the output.
    assert quiet_model.vout_ideal(6.0, 0.0) == pytest.approx(3.302)
    assert quiet_model.vout_ideal(4.0, 0.0) == pytest.approx(3.298)


def test_load_regulation_term(quiet_model):
    # 0.1 A through 20 mohm drops 2 mV.
    assert quiet_model.vout_ideal(5.0, 0.1) == pytest.approx(3.298)


# --- dropout, unpowered, overload ---


def test_dropout_voltage_grows_with_load(quiet_model):
    assert quiet_model.dropout_voltage(0.0) == pytest.approx(0.10)
    assert quiet_model.dropout_voltage(0.25) == pytest.approx(0.20)


def test_enters_dropout_when_headroom_is_too_small(quiet_model):
    # At 0.1 A, vdo = 0.14 V, so with 3.3 V in the output is limited to 3.16 V.
    assert quiet_model.vout_ideal(3.3, 0.1) == pytest.approx(3.16)


def test_dropout_boundary(quiet_model):
    # Regulated value and dropout limit meet where vin - vdo = vout_reg.
    # At zero load: vin - 0.1 = 3.3 + 0.002 * (vin - 5)  ->  vin = 3.39 / 0.998
    vin_edge = 3.39 / 0.998
    assert quiet_model.vout_ideal(vin_edge - 0.05, 0.0) == pytest.approx(vin_edge - 0.05 - 0.10)
    vout_above = quiet_model.vout_ideal(vin_edge + 0.05, 0.0)
    assert vout_above == pytest.approx(3.3 + 0.002 * (vin_edge + 0.05 - 5.0))


def test_unpowered_below_one_volt(quiet_model):
    assert quiet_model.vout_ideal(0.5, 0.0) == 0.0
    assert quiet_model.input_current(0.5, 0.1) == 0.0


def test_output_never_negative(quiet_model):
    # Just above the power-on threshold with a heavy load, vin - vdo would be negative.
    assert quiet_model.vout_ideal(1.0, 0.45) >= 0.0


def test_current_limit_folds_back_output(quiet_model):
    # At 1 A: regulated 3.28 V, then folded back by i_max / i_load = 0.5.
    assert quiet_model.vout_ideal(5.0, 1.0) == pytest.approx(1.64)


def test_input_current_is_load_plus_quiescent(quiet_model):
    assert quiet_model.input_current(5.0, 0.2) == pytest.approx(0.2 + 50e-6)
    assert quiet_model.input_current(5.0, 0.0) == pytest.approx(50e-6)


@pytest.mark.parametrize("vin, i_load", [(-1.0, 0.0), (5.0, -0.1), (math.nan, 0.0), (5.0, math.inf)])
def test_rejects_invalid_operating_point(quiet_model, vin, i_load):
    with pytest.raises(ValueError):
        quiet_model.vout_ideal(vin, i_load)


def test_params_reject_invalid_values():
    with pytest.raises(ValueError):
        LDOParams(r_out=-0.01)
    with pytest.raises(ValueError):
        LDOParams(i_max=0.0)


# --- noise ---


def test_noise_is_reproducible_with_seed():
    a = LDOModel(seed=123)
    b = LDOModel(seed=123)
    readings_a = [a.vout(5.0, 0.1) for _ in range(20)]
    readings_b = [b.vout(5.0, 0.1) for _ in range(20)]
    assert readings_a == readings_b


def test_different_seeds_give_different_noise():
    a = LDOModel(seed=1)
    b = LDOModel(seed=2)
    assert a.vout(5.0, 0.1) != b.vout(5.0, 0.1)


def test_noise_has_expected_rms():
    model = LDOModel(seed=7)
    readings = np.array([model.vout(5.0, 0.0) for _ in range(5000)])
    assert readings.mean() == pytest.approx(3.300, abs=0.05e-3)
    assert readings.std() == pytest.approx(0.5e-3, rel=0.05)


def test_zero_noise_returns_ideal_value(quiet_model):
    assert quiet_model.vout(5.0, 0.1) == quiet_model.vout_ideal(5.0, 0.1)


# --- part-to-part variation ---


def test_variation_is_reproducible():
    assert LDOModel.from_variation(5).params == LDOModel.from_variation(5).params
    a = LDOModel.from_variation(5)
    b = LDOModel.from_variation(5)
    assert a.vout(5.0, 0.1) == b.vout(5.0, 0.1)


def test_different_seeds_give_different_units():
    assert LDOModel.from_variation(1).params != LDOModel.from_variation(2).params


def test_variation_stays_within_bounds():
    nominal = LDOParams()
    for seed in range(50):
        params = LDOModel.from_variation(seed).params
        for name, rel in VARIATION_REL.items():
            ratio = getattr(params, name) / getattr(nominal, name)
            assert 1.0 - rel <= ratio <= 1.0 + rel, (seed, name, ratio)
        assert params.noise_rms == nominal.noise_rms
        assert params.vin_ref == nominal.vin_ref
        assert params.i_max == nominal.i_max


def test_out_of_spec_unit_has_higher_output_resistance():
    good = LDOModel.from_variation(3)
    bad = LDOModel.from_variation(3, out_of_spec=True)
    assert bad.params.r_out == pytest.approx(good.params.r_out * OUT_OF_SPEC_R_OUT_FACTOR)
    # Everything else is the same unit.
    assert bad.params.vout_nom == good.params.vout_nom
    assert bad.params.line_reg == good.params.line_reg
