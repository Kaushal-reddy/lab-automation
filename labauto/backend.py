"""Opens instrument connections from a bench config, for the simulated or a real bench.

This is the only module outside sim/ that knows the simulator exists. The sequencer
calls open_instrument() and passes the result to a driver; whether that is a pyvisa
resource or a SimResource is decided by the bench config's `backend` key.

Bench config layout (see configs/bench_sim.yaml):

    backend: sim            # or: visa
    timeout_ms: 5000        # VISA I/O timeout (visa backend only)
    sim:
      settle_delay_s: 0.0   # simulated measurement time (sim backend only)
    instruments:
      psu:
        type: power_supply  # power_supply | dmm | eload
        address: "TCPIP0::192.168.1.10::INSTR"
      ...
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from labauto.instruments.base import Resource

if TYPE_CHECKING:
    from labauto.sim.bench import SimBench

logger = logging.getLogger(__name__)

SIM = "sim"
VISA = "visa"
BACKENDS = (SIM, VISA)
INSTRUMENT_TYPES = ("power_supply", "dmm", "eload")
DEFAULT_TIMEOUT_MS = 5000


def load_bench_config(path: str | Path) -> dict[str, Any]:
    """Read and validate a bench config YAML file."""
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    validate_bench_config(config)
    return config


def validate_bench_config(config: dict[str, Any]) -> None:
    """Raise ValueError if the bench config is missing required keys or has unknown values."""
    if not isinstance(config, dict):
        raise ValueError("Bench config must be a mapping")
    backend = config.get("backend")
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    instruments = config.get("instruments")
    if not isinstance(instruments, dict) or not instruments:
        raise ValueError("Bench config needs a non-empty 'instruments' mapping")
    for name, entry in instruments.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Instrument {name!r}: entry must be a mapping")
        if entry.get("type") not in INSTRUMENT_TYPES:
            raise ValueError(
                f"Instrument {name!r}: type must be one of {INSTRUMENT_TYPES}, got {entry.get('type')!r}"
            )
        if backend == VISA and not entry.get("address"):
            raise ValueError(f"Instrument {name!r}: 'address' is required for the visa backend")


def is_simulated(bench_config: dict[str, Any]) -> bool:
    """Return True if the bench config uses the simulated backend."""
    return bench_config.get("backend") == SIM


def create_sim_bench(
    bench_config: dict[str, Any],
    unit_seed: int | None = None,
    out_of_spec: bool = False,
) -> SimBench:
    """Create a simulated bench with one DUT unit on it.

    Args:
        bench_config: must use the sim backend.
        unit_seed: None gives a unit with nominal parameters; an int gives a unit with
            part-to-part variation (see LDOModel.from_variation), reproducible per seed.
        out_of_spec: make the deliberately failing unit. Requires unit_seed.
    """
    if not is_simulated(bench_config):
        raise ValueError("create_sim_bench() needs a bench config with backend: sim")
    # Imported here so that using the visa backend never loads the simulator.
    from labauto.sim.bench import SimBench
    from labauto.sim.ldo_model import LDOModel

    if unit_seed is None:
        if out_of_spec:
            raise ValueError("out_of_spec requires a unit_seed")
        dut = LDOModel()
    else:
        dut = LDOModel.from_variation(unit_seed, out_of_spec=out_of_spec)
    return SimBench(dut)


def open_instrument(
    name: str,
    bench_config: dict[str, Any],
    sim_bench: SimBench | None = None,
) -> Resource:
    """Open the connection to the instrument called `name` in the bench config.

    Args:
        name: key under `instruments` in the bench config, e.g. "psu".
        bench_config: parsed bench config (see load_bench_config).
        sim_bench: sim backend only. Instruments opened with the same SimBench are
            wired to the same DUT. Required for the sim backend; ignored for visa.

    Returns:
        An object with write(), query() and close(), ready to pass to a driver.
    """
    validate_bench_config(bench_config)
    instruments = bench_config["instruments"]
    if name not in instruments:
        raise KeyError(f"No instrument named {name!r} in bench config (have: {sorted(instruments)})")
    entry = instruments[name]

    if is_simulated(bench_config):
        return _open_sim(name, entry, bench_config, sim_bench)
    return _open_visa(name, entry, bench_config)


def _open_sim(
    name: str,
    entry: dict[str, Any],
    bench_config: dict[str, Any],
    sim_bench: SimBench | None,
) -> Resource:
    if sim_bench is None:
        raise ValueError(
            "The sim backend needs a sim_bench so instruments share one DUT; "
            "create one with create_sim_bench()"
        )
    from labauto.sim.sim_resource import SimResource

    sim_settings = bench_config.get("sim") or {}
    settle_delay_s = float(sim_settings.get("settle_delay_s", 0.0))
    logger.debug("Opening %s (%s) on the simulated bench", name, entry["type"])
    return SimResource(entry["type"], sim_bench, settle_delay_s=settle_delay_s)


def _open_visa(name: str, entry: dict[str, Any], bench_config: dict[str, Any]) -> Resource:
    import pyvisa

    address = entry["address"]
    timeout_ms = int(entry.get("timeout_ms", bench_config.get("timeout_ms", DEFAULT_TIMEOUT_MS)))
    visa_library = bench_config.get("visa_library", "")
    logger.info("Opening %s at %s (timeout %d ms)", name, address, timeout_ms)

    resource_manager = pyvisa.ResourceManager(visa_library)
    resource = resource_manager.open_resource(address)
    resource.timeout = timeout_ms
    for option in ("read_termination", "write_termination"):
        if option in entry:
            setattr(resource, option, entry[option])
    return resource
