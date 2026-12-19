"""Driver for a digital multimeter."""

from __future__ import annotations

from labauto.instruments.base import Instrument


class DMM(Instrument):
    """Digital multimeter using standard SCPI commands."""

    def measure_dc_voltage(self) -> float:
        """Return a DC voltage reading in volts."""
        return self._query_float("MEAS:VOLT:DC?")
