"""Behavioural model of a linear (LDO) voltage regulator used as the simulated DUT.

The model is static: it returns the steady-state output for a given input voltage and
load current, plus optional Gaussian measurement noise. It covers four regions:

- regulation: output follows vout_nom with small line and load regulation terms
- dropout:    output cannot rise above vin - vdo, where vdo grows with load current
- unpowered:  below 1 V input the output is 0 V
- overload:   above i_max the output folds back in proportion to i_max / i_load

It is a teaching/demo model, not a SPICE-accurate description of any real part.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, fields, replace

import numpy as np

logger = logging.getLogger(__name__)

# Below this input voltage the regulator's internal circuitry is not running.
MIN_OPERATING_VIN_V = 1.0

# Relative (+/-) spread applied by LDOModel.from_variation(), drawn uniformly per parameter.
# vout_nom is kept tight (a typical reference accuracy); a 5-10 % spread on the output
# voltage itself would put every unit outside any sensible vout window.
# noise_rms and vin_ref describe the bench/definition rather than the part, so they are fixed.
# i_max is also fixed: the part is rated to 0.5 A, and a unit whose limit fell below its
# rating would fold back inside the load-regulation sweep and fail for the wrong reason.
VARIATION_REL = {
    "vout_nom": 0.005,
    "line_reg": 0.10,
    "r_out": 0.10,
    "vdo_0": 0.10,
    "vdo_k": 0.10,
    "i_q": 0.10,
}

# The deliberately failing unit has this many times the nominal output resistance,
# so it shows up as a load-regulation failure.
OUT_OF_SPEC_R_OUT_FACTOR = 3.0


@dataclass(frozen=True)
class LDOParams:
    """Electrical parameters of the LDO model. Defaults describe a 3.3 V part."""

    vout_nom: float = 3.300  # V, output at vin_ref and zero load
    line_reg: float = 0.002  # V/V, output change per volt of input change
    r_out: float = 0.02  # ohm, output drop per amp of load
    vdo_0: float = 0.10  # V, dropout voltage at zero load
    vdo_k: float = 0.40  # V/A, extra dropout per amp of load
    i_q: float = 50e-6  # A, quiescent (ground) current
    i_max: float = 0.5  # A, current limit
    noise_rms: float = 0.5e-3  # V, Gaussian noise added to each output reading
    vin_ref: float = 5.0  # V, input voltage at which vout = vout_nom with no load

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field.name} must be a finite non-negative number, got {value}")
        if self.i_max == 0:
            raise ValueError("i_max must be greater than zero")


class LDOModel:
    """A single LDO unit.

    Args:
        params: electrical parameters; defaults to LDOParams().
        seed: seed for the noise generator. The same seed and the same sequence of calls
            give the same readings. None gives a non-reproducible generator.
    """

    def __init__(
        self,
        params: LDOParams | None = None,
        seed: int | np.random.SeedSequence | None = None,
    ) -> None:
        self.params = params if params is not None else LDOParams()
        self._rng = np.random.default_rng(seed)

    @classmethod
    def from_variation(cls, seed: int, out_of_spec: bool = False) -> LDOModel:
        """Make a unit whose parameters are randomly spread around the defaults.

        Each parameter in VARIATION_REL is multiplied by a factor drawn uniformly from
        [1 - rel, 1 + rel]. The same seed always gives the same unit (parameters and noise).

        Args:
            seed: identifies the unit; different seeds give different units.
            out_of_spec: if True, multiply r_out by OUT_OF_SPEC_R_OUT_FACTOR after the
                variation, giving a unit that fails load regulation.
        """
        # Separate streams for the parameter draw and the noise, both derived from one seed.
        variation_seed, noise_seed = np.random.SeedSequence(seed).spawn(2)
        variation_rng = np.random.default_rng(variation_seed)

        nominal = LDOParams()
        varied = {}
        for name, rel in VARIATION_REL.items():
            factor = variation_rng.uniform(1.0 - rel, 1.0 + rel)
            varied[name] = getattr(nominal, name) * factor
        params = replace(nominal, **varied)

        if out_of_spec:
            params = replace(params, r_out=params.r_out * OUT_OF_SPEC_R_OUT_FACTOR)

        logger.debug("Created unit seed=%s out_of_spec=%s params=%s", seed, out_of_spec, params)
        return cls(params, seed=noise_seed)

    def dropout_voltage(self, i_load_a: float) -> float:
        """Return the dropout voltage (V) at the given load current."""
        _check_input(i_load_a, "i_load_a")
        return self.params.vdo_0 + self.params.vdo_k * i_load_a

    def vout_ideal(self, vin_v: float, i_load_a: float) -> float:
        """Return the noise-free output voltage (V) for the given input and load."""
        _check_input(vin_v, "vin_v")
        _check_input(i_load_a, "i_load_a")
        p = self.params

        if vin_v < MIN_OPERATING_VIN_V:
            return 0.0

        vout_regulated = p.vout_nom + p.line_reg * (vin_v - p.vin_ref) - p.r_out * i_load_a
        vout_dropout_limit = vin_v - self.dropout_voltage(i_load_a)
        vout = max(0.0, min(vout_regulated, vout_dropout_limit))

        if i_load_a > p.i_max:
            vout *= p.i_max / i_load_a
        return vout

    def vout(self, vin_v: float, i_load_a: float) -> float:
        """Return one output voltage reading (V): vout_ideal plus Gaussian noise."""
        vout = self.vout_ideal(vin_v, i_load_a)
        if self.params.noise_rms > 0:
            vout += float(self._rng.normal(0.0, self.params.noise_rms))
        return vout

    def input_current(self, vin_v: float, i_load_a: float) -> float:
        """Return the input current (A): load current plus quiescent current.

        Returns 0 when the input is below the operating threshold. The load current is
        taken as set (the electronic load is assumed to hold it), including in overload.
        """
        _check_input(vin_v, "vin_v")
        _check_input(i_load_a, "i_load_a")
        if vin_v < MIN_OPERATING_VIN_V:
            return 0.0
        return i_load_a + self.params.i_q


def _check_input(value: float, name: str) -> None:
    """Raise ValueError unless value is a finite, non-negative number."""
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value}")
