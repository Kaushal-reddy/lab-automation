"""Shared state of the simulated bench: the DUT and the instruments wired to it.

On a real bench the PSU, electronic load and DMM are all connected to one DUT, so
changing the PSU voltage changes what the DMM reads. SimBench plays the part of that
wiring: every SimResource on the bench reads and writes the same SimBench.

Wiring assumed:
    PSU output  -> DUT input
    DUT output  -> electronic load input and DMM input
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from labauto.sim.ldo_model import LDOModel

logger = logging.getLogger(__name__)


@dataclass
class PsuState:
    """Settings of the simulated power supply. Defaults are the *RST state."""

    voltage_v: float = 0.0
    current_limit_a: float = 0.1
    output_on: bool = False


@dataclass
class LoadState:
    """Settings of the simulated electronic load (constant-current mode). Defaults are the *RST state."""

    current_a: float = 0.0
    input_on: bool = False


class SimBench:
    """The DUT model plus the state of every simulated instrument connected to it.

    Readings are computed from the current state each time they are requested, so the
    bench always reflects the latest settings.

    Simplification: the PSU current limit is stored but not modelled. If the DUT draws
    more than the limit, a warning is logged and the PSU keeps regulating its voltage.
    """

    def __init__(self, dut: LDOModel) -> None:
        self.dut = dut
        self.psu = PsuState()
        self.load = LoadState()

    def reset_psu(self) -> None:
        """Return the PSU to its power-on state (output off)."""
        self.psu = PsuState()

    def reset_load(self) -> None:
        """Return the electronic load to its power-on state (input off)."""
        self.load = LoadState()

    def dut_vin_v(self) -> float:
        """Voltage at the DUT input (V): the PSU setpoint if its output is on, else 0."""
        return self.psu.voltage_v if self.psu.output_on else 0.0

    def dut_i_load_a(self) -> float:
        """Current drawn from the DUT output (A): the load setpoint if its input is on, else 0."""
        return self.load.current_a if self.load.input_on else 0.0

    def read_vout_v(self) -> float:
        """One reading of the DUT output voltage (V), including model noise."""
        return self.dut.vout(self.dut_vin_v(), self.dut_i_load_a())

    def read_iin_a(self) -> float:
        """The current the PSU supplies to the DUT (A)."""
        if not self.psu.output_on:
            return 0.0
        iin_a = self.dut.input_current(self.dut_vin_v(), self.dut_i_load_a())
        if iin_a > self.psu.current_limit_a:
            logger.warning(
                "DUT draws %.4f A, above the PSU current limit of %.4f A "
                "(current limiting is not modelled)",
                iin_a,
                self.psu.current_limit_a,
            )
        return iin_a

    def read_psu_voltage_v(self) -> float:
        """The PSU output voltage (V). The simulated PSU has an ideal, noise-free readback."""
        return self.dut_vin_v()
