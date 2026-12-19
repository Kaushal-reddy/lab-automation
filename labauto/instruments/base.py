"""Base class for SCPI instruments.

The driver talks to a "resource": any object with write(), query() and close().
That can be a pyvisa resource or a simulated one; the driver does not know or care
which, so the same code runs on a real or simulated bench.
"""

from __future__ import annotations

import logging
import math
from types import TracebackType
from typing import Protocol

logger = logging.getLogger(__name__)


class Resource(Protocol):
    """The minimal interface a driver needs from its connection."""

    def write(self, command: str) -> object: ...

    def query(self, command: str) -> str: ...

    def close(self) -> None: ...


class Instrument:
    """Common SCPI behaviour shared by every instrument driver.

    Subclasses add instrument-specific commands and should send them through
    _write(), _query() and _query_float() so every exchange is logged.
    """

    # Safety cap so a misbehaving instrument cannot keep check_errors() looping forever.
    MAX_ERROR_READS = 50

    def __init__(self, resource: Resource, name: str = "instrument") -> None:
        """Wrap an open resource. `name` is used only to label log messages."""
        self._resource = resource
        self.name = name

    # --- Low-level I/O -------------------------------------------------------

    def _write(self, command: str) -> None:
        """Send a command that has no response."""
        logger.debug("%s <- %s", self.name, command)
        self._resource.write(command)

    def _query(self, command: str) -> str:
        """Send a query and return the response with surrounding whitespace removed."""
        logger.debug("%s <- %s", self.name, command)
        response = self._resource.query(command).strip()
        logger.debug("%s -> %s", self.name, response)
        return response

    def _query_float(self, command: str) -> float:
        """Send a query and parse the response as a float.

        Raises:
            ValueError: if the response is not a number.
        """
        response = self._query(command)
        try:
            return float(response)
        except ValueError:
            raise ValueError(
                f"{self.name}: expected a number from {command!r}, got {response!r}"
            ) from None

    # --- Common SCPI commands -----------------------------------------------

    def identify(self) -> str:
        """Return the instrument's identification string (*IDN?)."""
        return self._query("*IDN?")

    def reset(self) -> None:
        """Reset the instrument to its default state (*RST)."""
        self._write("*RST")

    def check_errors(self) -> list[str]:
        """Read the instrument error queue until it is empty.

        Returns:
            The error strings in the order the instrument reported them,
            e.g. ['-113,"Undefined header"']. Empty if there were no errors.

        Raises:
            RuntimeError: if the queue does not empty within MAX_ERROR_READS reads.
        """
        errors: list[str] = []
        for _ in range(self.MAX_ERROR_READS):
            response = self._query("SYST:ERR?")
            if _error_code(response) == 0:
                if errors:
                    logger.warning("%s reported errors: %s", self.name, errors)
                return errors
            errors.append(response)
        raise RuntimeError(
            f"{self.name}: error queue not empty after {self.MAX_ERROR_READS} reads"
        )

    def close(self) -> None:
        """Close the connection to the instrument."""
        logger.debug("%s closing", self.name)
        self._resource.close()

    # --- Context manager -----------------------------------------------------

    def __enter__(self) -> Instrument:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def check_non_negative(value: float, label: str) -> float:
    """Return `value` as a float, or raise ValueError if it is negative, NaN or infinite."""
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"{label} must be a finite number, got {value}")
    if value < 0:
        raise ValueError(f"{label} must not be negative, got {value}")
    return value


def check_bool(value: bool, label: str) -> bool:
    """Return `value`, or raise TypeError if it is not a bool.

    Strict on purpose: a string such as "off" is truthy and would switch an output on.
    """
    if not isinstance(value, bool):
        raise TypeError(f"{label} must be True or False, got {value!r}")
    return value


def format_number(value: float) -> str:
    """Format a number in plain decimal for a SCPI command, e.g. 3.3 -> '3.3', 5.0 -> '5'.

    Avoids scientific notation (Python writes 0.00001 as '1e-05'), which some
    instruments reject. Resolution is 1e-6, which is finer than bench settings need.
    """
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    if text == "-0":
        return "0"
    return text


def _error_code(response: str) -> int:
    """Return the numeric code from a SYST:ERR? response such as '-113,"Undefined header"'."""
    code_text = response.split(",", 1)[0]
    try:
        return int(code_text)
    except ValueError:
        raise ValueError(f"Unexpected SYST:ERR? response: {response!r}") from None
