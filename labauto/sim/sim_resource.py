"""A fake VISA resource: one simulated instrument on a SimBench.

SimResource has the same write() / query() / close() interface as a pyvisa resource,
so the instrument drivers cannot tell it from a real connection. It parses the SCPI
commands the drivers send, updates the shared SimBench, and answers queries from the
DUT model.

SCPI handling follows real instruments where it matters to the drivers:
- headers are case-insensitive and accept long or short forms (VOLTage, MEASure, ...)
- a leading colon is allowed (":MEAS:VOLT?")
- errors go onto a queue read with SYST:ERR?, e.g. -113,"Undefined header"
- a query that produces no response makes query() fail, as a VISA read timeout would
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from typing import Callable

from labauto.sim.bench import SimBench

logger = logging.getLogger(__name__)

POWER_SUPPLY = "power_supply"
DMM = "dmm"
ELOAD = "eload"
INSTRUMENT_KINDS = (POWER_SUPPLY, DMM, ELOAD)

DEFAULT_IDN = {
    POWER_SUPPLY: "SIMCO,PSU-1000,SIM0001,1.0",
    DMM: "SIMCO,DMM-2000,SIM0002,1.0",
    ELOAD: "SIMCO,LOAD-3000,SIM0003,1.0",
}

# Ranges of the simulated instruments. These describe the (fake) hardware, not test
# limits; a setting outside them is rejected with -222 like a real instrument would.
PSU_MAX_VOLTAGE_V = 30.0
PSU_MAX_CURRENT_A = 5.0
LOAD_MAX_CURRENT_A = 5.0

# SCPI error strings as returned by SYST:ERR?
NO_ERROR = '0,"No error"'
DATA_TYPE_ERROR = '-104,"Data type error"'
PARAMETER_NOT_ALLOWED = '-108,"Parameter not allowed"'
MISSING_PARAMETER = '-109,"Missing parameter"'
UNDEFINED_HEADER = '-113,"Undefined header"'
DATA_OUT_OF_RANGE = '-222,"Data out of range"'
QUEUE_OVERFLOW = '-350,"Queue overflow"'

ERROR_QUEUE_SIZE = 20

# Long-form SCPI mnemonics mapped to the short forms used internally.
_SHORT_FORMS = {
    "VOLTAGE": "VOLT",
    "CURRENT": "CURR",
    "OUTPUT": "OUTP",
    "INPUT": "INP",
    "MEASURE": "MEAS",
    "SYSTEM": "SYST",
    "ERROR": "ERR",
}

_ON_VALUES = ("ON", "1")
_OFF_VALUES = ("OFF", "0")


class SimTimeoutError(TimeoutError):
    """Raised by query() when the command produces no response (a VISA timeout on real hardware)."""


class ResourceClosedError(RuntimeError):
    """Raised when a closed SimResource is used."""


Handler = Callable[[str | None], str | None]


class SimResource:
    """One simulated instrument attached to a SimBench.

    Args:
        kind: one of INSTRUMENT_KINDS ("power_supply", "dmm", "eload").
        bench: the shared bench this instrument is wired to.
        settle_delay_s: delay before each measurement query, to mimic instrument
            measurement time. Keep at 0 in tests.
        idn: response to *IDN?; defaults to a fixed fake ID per kind.
    """

    def __init__(
        self,
        kind: str,
        bench: SimBench,
        settle_delay_s: float = 0.0,
        idn: str | None = None,
    ) -> None:
        if kind not in INSTRUMENT_KINDS:
            raise ValueError(f"Unknown instrument kind {kind!r}; expected one of {INSTRUMENT_KINDS}")
        if not math.isfinite(settle_delay_s) or settle_delay_s < 0:
            raise ValueError(f"settle_delay_s must be a finite non-negative number, got {settle_delay_s}")
        self.kind = kind
        self.bench = bench
        self.settle_delay_s = settle_delay_s
        self.idn = idn if idn is not None else DEFAULT_IDN[kind]
        self._errors: deque[str] = deque()
        self._closed = False
        # Each entry: canonical header -> (handler, whether it takes an argument)
        self._commands: dict[str, tuple[Handler, bool]] = {
            "*IDN?": (self._idn, False),
            "*RST": (self._rst, False),
            "*CLS": (self._cls, False),
            "SYST:ERR?": (self._next_error, False),
        }
        self._commands.update(self._kind_commands())

    # --- VISA-like interface -------------------------------------------------

    def write(self, command: str) -> None:
        """Execute a command. Any response it produces is discarded."""
        response = self._execute(command)
        if response is not None:
            logger.debug("%s: response to %r discarded (sent with write)", self.kind, command)

    def query(self, command: str) -> str:
        """Execute a command and return its response.

        Raises:
            SimTimeoutError: if the command produces no response.
        """
        response = self._execute(command)
        if response is None:
            raise SimTimeoutError(f"{self.kind}: no response to {command!r}")
        return response

    def close(self) -> None:
        """Close the resource. Further use raises ResourceClosedError."""
        self._closed = True

    # --- Command dispatch ----------------------------------------------------

    def _execute(self, command: str) -> str | None:
        if self._closed:
            raise ResourceClosedError(f"{self.kind}: resource is closed")
        header, argument = parse_command(command)
        entry = self._commands.get(header)
        if entry is None:
            self._push_error(UNDEFINED_HEADER)
            return None
        handler, takes_argument = entry
        if takes_argument and argument is None:
            self._push_error(MISSING_PARAMETER)
            return None
        if not takes_argument and argument is not None:
            self._push_error(PARAMETER_NOT_ALLOWED)
            return None
        return handler(argument)

    def _kind_commands(self) -> dict[str, tuple[Handler, bool]]:
        if self.kind == POWER_SUPPLY:
            return {
                "VOLT": (self._psu_set_voltage, True),
                "CURR": (self._psu_set_current_limit, True),
                "OUTP": (self._psu_set_output, True),
                "MEAS:VOLT?": (self._psu_measure_voltage, False),
                "MEAS:CURR?": (self._psu_measure_current, False),
            }
        if self.kind == DMM:
            return {
                "MEAS:VOLT:DC?": (self._dmm_measure_dc_voltage, False),
            }
        return {
            "CURR": (self._load_set_current, True),
            "INP": (self._load_set_input, True),
            "MEAS:VOLT?": (self._load_measure_voltage, False),
        }

    # --- Common commands -----------------------------------------------------

    def _idn(self, _argument: str | None) -> str:
        return self.idn

    def _rst(self, _argument: str | None) -> None:
        if self.kind == POWER_SUPPLY:
            self.bench.reset_psu()
        elif self.kind == ELOAD:
            self.bench.reset_load()
        return None

    def _cls(self, _argument: str | None) -> None:
        self._errors.clear()
        return None

    def _next_error(self, _argument: str | None) -> str:
        if self._errors:
            return self._errors.popleft()
        return NO_ERROR

    def _push_error(self, error: str) -> None:
        logger.debug("%s: error %s", self.kind, error)
        if len(self._errors) >= ERROR_QUEUE_SIZE:
            # Real instruments replace the newest entry with a queue-overflow error.
            self._errors[-1] = QUEUE_OVERFLOW
            return
        self._errors.append(error)

    # --- Power supply --------------------------------------------------------

    def _psu_set_voltage(self, argument: str | None) -> None:
        value = self._parse_number(argument, PSU_MAX_VOLTAGE_V)
        if value is not None:
            self.bench.psu.voltage_v = value
        return None

    def _psu_set_current_limit(self, argument: str | None) -> None:
        value = self._parse_number(argument, PSU_MAX_CURRENT_A)
        if value is not None:
            self.bench.psu.current_limit_a = value
        return None

    def _psu_set_output(self, argument: str | None) -> None:
        state = self._parse_on_off(argument)
        if state is not None:
            self.bench.psu.output_on = state
        return None

    def _psu_measure_voltage(self, _argument: str | None) -> str:
        self._settle()
        return format_reading(self.bench.read_psu_voltage_v())

    def _psu_measure_current(self, _argument: str | None) -> str:
        self._settle()
        return format_reading(self.bench.read_iin_a())

    # --- DMM -----------------------------------------------------------------

    def _dmm_measure_dc_voltage(self, _argument: str | None) -> str:
        self._settle()
        return format_reading(self.bench.read_vout_v())

    # --- Electronic load -----------------------------------------------------

    def _load_set_current(self, argument: str | None) -> None:
        value = self._parse_number(argument, LOAD_MAX_CURRENT_A)
        if value is not None:
            self.bench.load.current_a = value
        return None

    def _load_set_input(self, argument: str | None) -> None:
        state = self._parse_on_off(argument)
        if state is not None:
            self.bench.load.input_on = state
        return None

    def _load_measure_voltage(self, _argument: str | None) -> str:
        self._settle()
        return format_reading(self.bench.read_vout_v())

    # --- Helpers -------------------------------------------------------------

    def _settle(self) -> None:
        if self.settle_delay_s > 0:
            time.sleep(self.settle_delay_s)

    def _parse_number(self, argument: str | None, maximum: float) -> float | None:
        """Parse a numeric argument in [0, maximum]. Queues an error and returns None if invalid."""
        try:
            value = float(argument)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            self._push_error(DATA_TYPE_ERROR)
            return None
        if not math.isfinite(value) or value < 0 or value > maximum:
            self._push_error(DATA_OUT_OF_RANGE)
            return None
        return value

    def _parse_on_off(self, argument: str | None) -> bool | None:
        """Parse ON/OFF/1/0. Queues an error and returns None if invalid."""
        text = (argument or "").upper()
        if text in _ON_VALUES:
            return True
        if text in _OFF_VALUES:
            return False
        self._push_error(DATA_TYPE_ERROR)
        return None


def parse_command(command: str) -> tuple[str, str | None]:
    """Split a SCPI command into a canonical header and an optional argument.

    Example: ":meas:voltage:dc?" -> ("MEAS:VOLT:DC?", None); "VOLT 3.3" -> ("VOLT", "3.3")
    """
    text = command.strip()
    header, _, argument = text.partition(" ")
    header = header.upper().lstrip(":")
    is_query = header.endswith("?")
    mnemonics = header.rstrip("?").split(":")
    canonical = ":".join(_SHORT_FORMS.get(m, m) for m in mnemonics)
    if is_query:
        canonical += "?"
    argument = argument.strip()
    return canonical, (argument if argument else None)


def format_reading(value: float) -> str:
    """Format a reading the way many instruments do, e.g. 3.29812 -> '+3.298120E+00'."""
    return f"{value:+.6E}"
