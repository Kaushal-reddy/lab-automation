"""Driver for a DC electronic load in constant-current mode."""

from __future__ import annotations

from labauto.instruments.base import Instrument, check_bool, check_non_negative, format_number


class ElectronicLoad(Instrument):
    """DC electronic load operated in constant-current (CC) mode."""

    def set_current(self, current_a: float) -> None:
        """Set the load current in amps."""
        current_a = check_non_negative(current_a, "current_a")
        self._write(f"CURR {format_number(current_a)}")

    # Named `input` to match the SCPI INPut subsystem. It shadows the built-in only
    # inside this class, which is harmless for a method.
    def input(self, on: bool) -> None:
        """Switch the load input on (True, sinking current) or off (False)."""
        on = check_bool(on, "on")
        self._write("INP ON" if on else "INP OFF")

    def measure_voltage(self) -> float:
        """Return the voltage measured at the load terminals in volts."""
        return self._query_float("MEAS:VOLT?")
