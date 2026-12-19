"""Base class for SCPI instruments.

The driver talks to a "resource": any object with write(), query() and close().
That can be a pyvisa resource or a simulated one; the driver does not know or care
which, so the same code runs on a real or simulated bench.
"""

from __future__ import annotations

import logging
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


def _error_code(response: str) -> int:
    """Return the numeric code from a SYST:ERR? response such as '-113,"Undefined header"'."""
    code_text = response.split(",", 1)[0]
    try:
        return int(code_text)
    except ValueError:
        raise ValueError(f"Unexpected SYST:ERR? response: {response!r}") from None
