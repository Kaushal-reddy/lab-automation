"""Driver for a single-channel DC power supply."""

from __future__ import annotations

from labauto.instruments.base import Instrument, check_bool, check_non_negative, format_number


class PowerSupply(Instrument):
    """Single-channel bench power supply using standard SCPI commands."""

    def set_voltage(self, voltage_v: float) -> None:
        """Set the output voltage setpoint in volts."""
        voltage_v = check_non_negative(voltage_v, "voltage_v")
        self._write(f"VOLT {format_number(voltage_v)}")

    def set_current_limit(self, current_a: float) -> None:
        """Set the output current limit in amps."""
        current_a = check_non_negative(current_a, "current_a")
        self._write(f"CURR {format_number(current_a)}")

    def output(self, on: bool) -> None:
        """Switch the output on (True) or off (False)."""
        on = check_bool(on, "on")
        self._write("OUTP ON" if on else "OUTP OFF")

    def measure_voltage(self) -> float:
        """Return the measured output voltage in volts."""
        return self._query_float("MEAS:VOLT?")

    def measure_current(self) -> float:
        """Return the measured output current in amps."""
        return self._query_float("MEAS:CURR?")
