"""Tests for backend.open_instrument() and the bench config helpers."""

from pathlib import Path

import pytest

from labauto import backend
from labauto.instruments import DMM, PowerSupply
from labauto.sim.bench import SimBench
from labauto.sim.sim_resource import SimResource

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


@pytest.fixture
def sim_config():
    return backend.load_bench_config(CONFIG_DIR / "bench_sim.yaml")


@pytest.fixture
def visa_config():
    return {
        "backend": "visa",
        "timeout_ms": 3000,
        "instruments": {
            "psu": {"type": "power_supply", "address": "TCPIP0::10.0.0.1::INSTR"},
            "dmm": {
                "type": "dmm",
                "address": "USB0::0x1234::0x5678::SN1::INSTR",
                "timeout_ms": 10000,
                "read_termination": "\n",
            },
        },
    }


def test_bench_sim_yaml_is_valid(sim_config):
    assert backend.is_simulated(sim_config)
    assert set(sim_config["instruments"]) == {"psu", "dmm", "eload"}


def test_open_instrument_returns_sim_resource(sim_config):
    bench = backend.create_sim_bench(sim_config)
    resource = backend.open_instrument("psu", sim_config, sim_bench=bench)
    assert isinstance(resource, SimResource)
    assert resource.kind == "power_supply"
    assert resource.query("*IDN?").startswith("SIMCO,PSU")


def test_instruments_share_one_bench(sim_config):
    bench = backend.create_sim_bench(sim_config)
    psu = PowerSupply(backend.open_instrument("psu", sim_config, sim_bench=bench))
    dmm = DMM(backend.open_instrument("dmm", sim_config, sim_bench=bench))
    psu.set_voltage(5.0)
    psu.output(True)
    assert dmm.measure_dc_voltage() == pytest.approx(3.3, abs=0.01)


def test_sim_settle_delay_comes_from_config(sim_config):
    sim_config["sim"]["settle_delay_s"] = 0.25
    bench = backend.create_sim_bench(sim_config)
    resource = backend.open_instrument("dmm", sim_config, sim_bench=bench)
    assert resource.settle_delay_s == 0.25


def test_sim_backend_requires_bench(sim_config):
    with pytest.raises(ValueError, match="sim_bench"):
        backend.open_instrument("psu", sim_config)


def test_create_sim_bench_units(sim_config):
    nominal = backend.create_sim_bench(sim_config)
    unit = backend.create_sim_bench(sim_config, unit_seed=4)
    bad = backend.create_sim_bench(sim_config, unit_seed=4, out_of_spec=True)
    assert isinstance(nominal, SimBench)
    assert nominal.dut.params.r_out == pytest.approx(0.02)
    assert unit.dut.params != nominal.dut.params
    assert bad.dut.params.r_out == pytest.approx(3 * unit.dut.params.r_out)


def test_create_sim_bench_rejects_visa_config(visa_config):
    with pytest.raises(ValueError):
        backend.create_sim_bench(visa_config)


def test_unknown_instrument_name(sim_config):
    bench = backend.create_sim_bench(sim_config)
    with pytest.raises(KeyError):
        backend.open_instrument("scope", sim_config, sim_bench=bench)


@pytest.mark.parametrize(
    "bad_config",
    [
        {"backend": "gpib", "instruments": {"psu": {"type": "power_supply"}}},
        {"backend": "sim", "instruments": {}},
        {"backend": "sim", "instruments": {"psu": {"type": "scope"}}},
        {"backend": "visa", "instruments": {"psu": {"type": "power_supply"}}},  # no address
    ],
)
def test_invalid_bench_config(bad_config):
    with pytest.raises(ValueError):
        backend.validate_bench_config(bad_config)


class FakeVisaResource:
    def __init__(self, address):
        self.address = address
        self.timeout = None


class FakeResourceManager:
    instances = []

    def __init__(self, visa_library=""):
        self.visa_library = visa_library
        self.opened = []
        FakeResourceManager.instances.append(self)

    def open_resource(self, address):
        resource = FakeVisaResource(address)
        self.opened.append(resource)
        return resource


@pytest.fixture
def fake_pyvisa(monkeypatch):
    import pyvisa

    FakeResourceManager.instances = []
    monkeypatch.setattr(pyvisa, "ResourceManager", FakeResourceManager)
    return FakeResourceManager


def test_visa_backend_opens_address_with_timeout(visa_config, fake_pyvisa):
    resource = backend.open_instrument("psu", visa_config)
    assert isinstance(resource, FakeVisaResource)
    assert resource.address == "TCPIP0::10.0.0.1::INSTR"
    assert resource.timeout == 3000


def test_visa_per_instrument_overrides(visa_config, fake_pyvisa):
    resource = backend.open_instrument("dmm", visa_config)
    assert resource.timeout == 10000
    assert resource.read_termination == "\n"


def test_drivers_do_not_import_sim():
    """Drivers must not depend on the simulator (backend.py is the only bridge)."""
    package_dir = Path(backend.__file__).resolve().parent
    for path in (package_dir / "instruments").glob("*.py"):
        assert "labauto.sim" not in path.read_text(encoding="utf-8"), path.name
