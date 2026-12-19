"""Runs a test described by a YAML config and logs the measurements to CSV.

The sequencer is backend-agnostic: it opens instruments through backend.open_instrument()
and only uses the drivers' public methods. It finds the PSU, DMM and electronic load by
their `type` in the bench config, so instrument names and addresses stay in YAML.

Flow for each DUT unit:
    open instruments -> *IDN? -> *RST -> drain error queues -> apply setup
    -> PSU output on, load input on -> nested sweep (vin outer, i_load inner)
    -> load input off, PSU output off (always, via try/finally) -> close

Outputs:
    results/<test>_<YYYYmmdd_HHMMSS>.csv   one row per measurement point
    results/<test>_<YYYYmmdd_HHMMSS>.json  config, instrument IDs, times, backend, status
"""

from __future__ import annotations

import csv
import json
import logging
import math
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from labauto import backend
from labauto.instruments import DMM, ElectronicLoad, Instrument, PowerSupply

logger = logging.getLogger(__name__)

CSV_COLUMNS = ["timestamp", "unit_id", "vin_set", "i_load_set", "vin_meas", "iin_meas", "vout_meas"]

DRIVER_FOR_TYPE: dict[str, type[Instrument]] = {
    "power_supply": PowerSupply,
    "dmm": DMM,
    "eload": ElectronicLoad,
}

# Decimal places kept on generated sweep points; removes float accumulation error
# (e.g. 3.0 + 7 * 0.1 = 3.7000000000000006) without affecting any realistic setting.
SWEEP_DECIMALS = 9


@dataclass(frozen=True)
class UnitSpec:
    """One DUT unit to test. seed/out_of_spec are only used by the sim backend."""

    unit_id: str
    seed: int | None = None
    out_of_spec: bool = False


@dataclass(frozen=True)
class RunResult:
    """Paths of the files written by a run."""

    csv_path: Path
    json_path: Path
    rows: int


class RunAborted(RuntimeError):
    """Raised when a run stops early; the partial CSV and the JSON sidecar are still written."""


# --- Config handling -----------------------------------------------------------


def load_test_config(path: str | Path) -> dict[str, Any]:
    """Read and validate a test config YAML file."""
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    validate_test_config(config)
    return config


def validate_test_config(config: dict[str, Any]) -> None:
    """Raise ValueError if required keys are missing or values are invalid."""
    if not isinstance(config, dict):
        raise ValueError("Test config must be a mapping")
    for key in ("test", "bench", "sweep"):
        if key not in config:
            raise ValueError(f"Test config is missing '{key}'")
    sweep = config["sweep"]
    for key in ("vin", "i_load"):
        if key not in sweep:
            raise ValueError(f"Test config sweep is missing '{key}'")
        sweep_values(sweep[key])  # raises if malformed
    setup = config.get("setup") or {}
    settle_s = float(setup.get("settle_s", 0.0))
    if not math.isfinite(settle_s) or settle_s < 0:
        raise ValueError(f"setup.settle_s must be a non-negative number, got {settle_s}")
    dut = config.get("dut") or {}
    units = int(dut.get("units", 1))
    if units < 1:
        raise ValueError(f"dut.units must be at least 1, got {units}")


def sweep_values(spec: Any) -> list[float]:
    """Expand a sweep spec into a list of setpoints.

    Accepts a single number, a list of numbers, or {start, stop, step}. The range form
    includes `stop` when it lies on the step grid. Step must be positive and stop >= start.
    """
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        return [float(spec)]
    if isinstance(spec, list):
        if not spec:
            raise ValueError("Sweep list must not be empty")
        return [float(v) for v in spec]
    if isinstance(spec, dict):
        try:
            start = float(spec["start"])
            stop = float(spec["stop"])
            step = float(spec["step"])
        except KeyError as missing:
            raise ValueError(f"Sweep range is missing {missing}") from None
        if step <= 0:
            raise ValueError(f"Sweep step must be positive, got {step}")
        if stop < start:
            raise ValueError(f"Sweep stop ({stop}) must not be below start ({start})")
        # Small tolerance so that e.g. (6.0 - 3.0) / 0.1 = 29.999999 still gives 31 points.
        count = int(math.floor((stop - start) / step + 1e-9)) + 1
        points = start + step * np.arange(count)
        return [round(float(v), SWEEP_DECIMALS) for v in points]
    raise ValueError(f"Unsupported sweep spec: {spec!r}")


def resolve_config_path(reference: str | Path, config_path: Path) -> Path:
    """Find a file referenced from a config: as given, then next to the config, then one level up.

    This lets `bench: configs/bench_sim.yaml` work whether the command is run from the repo
    root or elsewhere.
    """
    reference = Path(reference)
    if reference.is_absolute():
        return reference
    candidates = [Path.cwd() / reference, config_path.parent / reference, config_path.parent.parent / reference]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot find {reference} (looked in: {', '.join(str(c) for c in candidates)})")


def plan_units(test_config: dict[str, Any], bench_config: dict[str, Any]) -> list[UnitSpec]:
    """List the DUT units to test.

    Sim backend: `dut.units` units with seeds 1..N; with `include_bad_unit: true` the last
    unit is the deliberately out-of-spec one. Real backend: one unit (the DUT on the bench),
    labelled `dut.unit_id` if given.
    """
    dut = test_config.get("dut") or {}
    if backend.is_simulated(bench_config):
        count = int(dut.get("units", 1))
        include_bad = bool(dut.get("include_bad_unit", False))
        units = []
        for number in range(1, count + 1):
            out_of_spec = include_bad and number == count
            units.append(UnitSpec(unit_id=f"unit_{number:02d}", seed=number, out_of_spec=out_of_spec))
        return units
    if int(dut.get("units", 1)) > 1:
        logger.warning("dut.units > 1 is only supported on the sim backend; testing the one DUT on the bench")
    return [UnitSpec(unit_id=str(dut.get("unit_id", "dut_01")))]


def find_instrument(bench_config: dict[str, Any], instrument_type: str) -> str:
    """Return the name of the single instrument of the given type in the bench config."""
    names = [name for name, entry in bench_config["instruments"].items() if entry["type"] == instrument_type]
    if len(names) != 1:
        raise ValueError(f"Bench config needs exactly one instrument of type {instrument_type!r}, found {names}")
    return names[0]


# --- Running -------------------------------------------------------------------


class Sequencer:
    """Runs one test config on the bench described by its bench config.

    Args:
        test_config_path: path to the test YAML.
        results_dir: where the CSV and JSON are written (created if missing).
        sleep: function used for settle waits; replaceable in tests.
    """

    def __init__(
        self,
        test_config_path: str | Path,
        results_dir: str | Path = "results",
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.test_config_path = Path(test_config_path).resolve()
        self.test_config = load_test_config(self.test_config_path)
        self.bench_config_path = resolve_config_path(self.test_config["bench"], self.test_config_path)
        self.bench_config = backend.load_bench_config(self.bench_config_path)
        self.results_dir = Path(results_dir)
        self._sleep = sleep

        setup = self.test_config.get("setup") or {}
        self.settle_s = float(setup.get("settle_s", 0.0))
        self.psu_current_limit_a = setup.get("psu_current_limit")
        self.vin_points = sweep_values(self.test_config["sweep"]["vin"])
        self.i_load_points = sweep_values(self.test_config["sweep"]["i_load"])
        self.units = plan_units(self.test_config, self.bench_config)
        self.instrument_names = {
            kind: find_instrument(self.bench_config, kind) for kind in DRIVER_FOR_TYPE
        }

    def run(self) -> RunResult:
        """Run the test on every unit and write the CSV and JSON sidecar.

        Raises:
            RunAborted: if any unit fails to complete. The files written so far are kept.
        """
        self.results_dir.mkdir(parents=True, exist_ok=True)
        start = datetime.now()
        csv_path = _unique_path(self.results_dir / f"{self.test_config['test']}_{start:%Y%m%d_%H%M%S}.csv")
        json_path = csv_path.with_suffix(".json")

        metadata: dict[str, Any] = {
            "test": self.test_config["test"],
            "test_config_path": _display_path(self.test_config_path),
            "test_config": self.test_config,
            "bench_config_path": _display_path(self.bench_config_path),
            "bench_config": self.bench_config,
            "backend": self.bench_config["backend"],
            "simulated": backend.is_simulated(self.bench_config),
            "csv_file": csv_path.name,
            "units": [asdict(unit) for unit in self.units],
            "instruments": {},
            "instrument_errors": {},
            "start_time": start.isoformat(timespec="seconds"),
        }
        logger.info(
            "Running %s on %d unit(s): %d vin x %d i_load points, backend=%s",
            self.test_config["test"],
            len(self.units),
            len(self.vin_points),
            len(self.i_load_points),
            metadata["backend"],
        )

        rows = 0
        error: BaseException | None = None
        try:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                for unit in self.units:
                    rows += self._run_unit(unit, writer, f, metadata)
        except Exception as exc:
            error = exc
            raise RunAborted(f"Test stopped on {type(exc).__name__}: {exc}") from exc
        except BaseException as exc:  # e.g. Ctrl+C: record it, but let it propagate unchanged
            error = exc
            raise
        finally:
            metadata["end_time"] = datetime.now().isoformat(timespec="seconds")
            metadata["rows"] = rows
            metadata["status"] = "completed" if error is None else "aborted"
            if error is not None:
                metadata["error"] = f"{type(error).__name__}: {error}"
            _write_json(json_path, metadata)
            logger.info("Wrote %d rows to %s (status: %s)", rows, csv_path, metadata["status"])

        return RunResult(csv_path=csv_path, json_path=json_path, rows=rows)

    def _run_unit(self, unit: UnitSpec, writer: csv.DictWriter, f: Any, metadata: dict[str, Any]) -> int:
        """Test one unit. Returns the number of rows written."""
        logger.info("Testing %s", unit.unit_id)
        sim_bench = None
        if backend.is_simulated(self.bench_config):
            sim_bench = backend.create_sim_bench(self.bench_config, unit.seed, unit.out_of_spec)

        with ExitStack() as stack:
            instruments = self._open_instruments(sim_bench, stack)
            psu = instruments["power_supply"]
            dmm = instruments["dmm"]
            load = instruments["eload"]
            try:
                self._prepare(instruments, metadata)
                psu.output(True)
                load.input(True)
                rows = self._sweep(unit, psu, dmm, load, writer, f)
                self._record_errors(instruments, metadata, unit)
                return rows
            finally:
                _safe_shutdown(psu, load)

    def _open_instruments(self, sim_bench: Any, stack: ExitStack) -> dict[str, Instrument]:
        instruments: dict[str, Instrument] = {}
        for kind, driver_class in DRIVER_FOR_TYPE.items():
            name = self.instrument_names[kind]
            resource = backend.open_instrument(name, self.bench_config, sim_bench=sim_bench)
            instruments[kind] = stack.enter_context(driver_class(resource, name=name))
        return instruments

    def _prepare(self, instruments: dict[str, Instrument], metadata: dict[str, Any]) -> None:
        """Identify and reset every instrument, clear stale errors, then apply the setup."""
        for instrument in instruments.values():
            idn = instrument.identify()
            metadata["instruments"][instrument.name] = idn
            logger.info("%s: %s", instrument.name, idn)
            instrument.reset()
            stale = instrument.check_errors()
            if stale:
                logger.warning("%s: cleared errors left from before the run: %s", instrument.name, stale)

        psu = instruments["power_supply"]
        load = instruments["eload"]
        if self.psu_current_limit_a is not None:
            psu.set_current_limit(float(self.psu_current_limit_a))
        psu.set_voltage(self.vin_points[0])
        load.set_current(self.i_load_points[0])

        for instrument in instruments.values():
            errors = instrument.check_errors()
            if errors:
                raise RuntimeError(f"{instrument.name} reported errors during setup: {errors}")

    def _sweep(
        self,
        unit: UnitSpec,
        psu: PowerSupply,
        dmm: DMM,
        load: ElectronicLoad,
        writer: csv.DictWriter,
        f: Any,
    ) -> int:
        rows = 0
        for vin_v in self.vin_points:
            psu.set_voltage(vin_v)
            for i_load_a in self.i_load_points:
                load.set_current(i_load_a)
                if self.settle_s > 0:
                    self._sleep(self.settle_s)
                writer.writerow(
                    {
                        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                        "unit_id": unit.unit_id,
                        "vin_set": vin_v,
                        "i_load_set": i_load_a,
                        "vout_meas": dmm.measure_dc_voltage(),
                        "vin_meas": psu.measure_voltage(),
                        "iin_meas": psu.measure_current(),
                    }
                )
                rows += 1
            # Flush per vin step so a crash leaves the data collected so far on disk.
            f.flush()
        return rows

    def _record_errors(self, instruments: dict[str, Instrument], metadata: dict[str, Any], unit: UnitSpec) -> None:
        for instrument in instruments.values():
            errors = instrument.check_errors()
            if errors:
                metadata["instrument_errors"].setdefault(unit.unit_id, {})[instrument.name] = errors


def run_test(test_config_path: str | Path, results_dir: str | Path = "results") -> RunResult:
    """Run a test config and return the paths of the files written."""
    return Sequencer(test_config_path, results_dir).run()


def _safe_shutdown(psu: PowerSupply, load: ElectronicLoad) -> None:
    """Turn the load off, then the supply. Each step runs even if the other fails."""
    for label, action in (("load input off", lambda: load.input(False)), ("PSU output off", lambda: psu.output(False))):
        try:
            action()
        except Exception:  # noqa: BLE001 - shutdown must try every step
            logger.exception("Safe shutdown: %s failed", label)


def _unique_path(path: Path) -> Path:
    """Return `path`, or path with _1, _2, ... appended if it already exists."""
    candidate = path
    counter = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}_{counter}{path.suffix}")
        counter += 1
    return candidate


def _write_json(path: Path, data: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def _display_path(path: Path) -> str:
    """Path relative to the working directory if it lies below it, else absolute (POSIX style).

    Keeps sidecars portable and free of user-specific directories when run from the repo.
    """
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()
