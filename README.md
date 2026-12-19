# lab-automation

A small Python framework for automated bench characterisation of a voltage regulator.
It controls a power supply, DMM and electronic load over SCPI, runs parameter sweeps
defined in YAML, logs every point to CSV with a JSON record of how the run was done,
evaluates the data against limits, and writes a markdown report with plots and a
PASS/FAIL table per unit. The device under test (DUT) is a 3.3 V LDO regulator, and the
framework measures line regulation, load regulation, dropout voltage and efficiency
across several units.

> **All results in this repository come from a simulated DUT.** There is no hardware.
> The LDO is a Python model (`labauto/sim/ldo_model.py`) and the instruments are simulated
> objects that answer SCPI commands using that model. The instrument drivers send standard
> SCPI and do not know whether they talk to the simulator or a real instrument. They are
> intended to work with real instruments by changing the bench config (`backend: visa`
> plus the instrument addresses), with the caveats listed under
> [What changes on real hardware](#what-changes-on-real-hardware).

## Architecture

```mermaid
flowchart LR
    CFG["YAML configs<br/>test + bench"] --> SEQ["sequencer.py<br/>sweeps, CSV + JSON"]
    SEQ --> DRV["Drivers<br/>PowerSupply, DMM, ElectronicLoad"]
    DRV -- "SCPI strings<br/>write / query" --> BE["backend.open_instrument()"]
    BE -- "backend: sim" --> SIMRES["SimResource<br/>SCPI parser, error queue"]
    SIMRES --> BENCH["SimBench<br/>PSU / load state"]
    BENCH --> LDO["LDOModel<br/>simulated DUT"]
    BE -- "backend: visa" --> VISA["pyvisa resource"]
    VISA --> HW["Real instruments<br/>LAN / USB / GPIB"]
    SEQ --> CSV[("results/*.csv<br/>+ .json")]
    CSV --> AN["analysis.py<br/>metrics, limits, plots"]
    AN --> REP["report_*.md"]
```

The same diagram as plain text:

```
test.yaml + bench.yaml
        │
   sequencer.py ──► results/<test>_<time>.csv + .json ──► analysis.py ──► report_<time>.md + PNGs
        │
   drivers (PowerSupply, DMM, ElectronicLoad)        ← only send/parse SCPI text
        │  write() / query()
   backend.open_instrument()                          ← the only place that knows sim vs real
        ├── backend: sim  → SimResource → SimBench → LDOModel
        └── backend: visa → pyvisa.ResourceManager().open_resource(address)
```

Design rules the code follows:

- Drivers depend only on an object with `write()`, `query()` and `close()`, so a pyvisa
  resource and a `SimResource` are interchangeable. A test checks that no driver imports `sim/`.
- The sequencer never imports `sim/`. Simulated units are created through `backend`.
- Instrument addresses, sweep ranges and limits live in YAML, not in Python.
- The sequencer finds instruments by `type` in the bench config, not by name.

## Repository layout

```
labauto/
  instruments/   base.py (Instrument), power_supply.py, dmm.py, eload.py
  sim/           ldo_model.py, bench.py (SimBench), sim_resource.py (SimResource)
  backend.py     open_instrument(), create_sim_bench(), bench config validation
  sequencer.py   runs a test config, writes CSV + JSON sidecar
  analysis.py    metrics, pass/fail, plots, markdown report
configs/         bench_sim.yaml, line_regulation.yaml, load_regulation.yaml, dropout.yaml
scripts/         run_test.py, make_report.py
tests/           pytest suite (144 tests)
results/sample/  one committed run of all three tests, with its report
```

## Setup

Python 3.10 or later.

```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# Linux / macOS:         source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Running the tests and the report

Each test is one YAML file. On the sim backend each run tests five units; the fifth is
deliberately out of spec (three times the nominal output resistance).

```bash
python scripts/run_test.py configs/line_regulation.yaml   # vin 3.0–6.0 V at 10 mA, 155 points
python scripts/run_test.py configs/load_regulation.yaml   # 0–0.5 A at 5 V, 55 points
python scripts/run_test.py configs/dropout.yaml           # vin 3.0–4.2 V in 10 mV steps at 6 loads, 3630 points
```

Each run writes `results/<test>_<YYYYmmdd_HHMMSS>.csv` with the columns
`timestamp, unit_id, vin_set, i_load_set, vin_meas, iin_meas, vout_meas`, and a JSON
sidecar with the same name. The sidecar holds the test and bench configs, the
instruments' `*IDN?` strings, the start and end times, the backend, and whether the run
completed or was aborted. Add `-v` to log every SCPI command and response.

Build the report from one or more result files:

```bash
python scripts/make_report.py results/line_regulation_<time>.csv results/load_regulation_<time>.csv results/dropout_<time>.csv
```

This writes `report_<time>.md` and the PNG plots next to the first CSV (or to `--out-dir`).
The limits come from the test config stored in each CSV's sidecar.

### Metrics

| Test | Metric | Method |
|---|---|---|
| line_regulation | line regulation (mV/V) | slope of a linear fit of vout vs vin, using only points above `evaluate_above_vin` so the dropout region is excluded |
| line_regulation | efficiency (%) | (vout · i_load) / (vin · iin), per point |
| load_regulation | load regulation (mV/A, %) | slope of vout vs load current; the % figure is the fitted change from min to max load relative to the no-load output |
| dropout | dropout voltage (V) vs load | per load, fit the regulated vout over `vin >= regulation_fit_above_vin`, find where vout falls `dropout_threshold_mv` (100 mV) below it by interpolating between sweep points, and report vin − vout there |
| line / load | vout min / max | every reading in the evaluated region must lie within `vout_min`–`vout_max` |

## Sample results

From [`results/sample/report_20261219_233445.md`](results/sample/report_20261219_233445.md)
(simulated data):

| Unit | line_regulation | load_regulation | dropout | Overall |
|---|---|---|---|---|
| unit_01 | PASS | PASS | PASS | PASS |
| unit_02 | PASS | PASS | PASS | PASS |
| unit_03 | PASS | PASS | PASS | PASS |
| unit_04 | PASS | PASS | PASS | PASS |
| unit_05 | PASS | **FAIL** | PASS | **FAIL** |

| Unit | Line reg. (limit ≤ 5 mV/V) | Load reg. (limit ≤ 40 mV/A) | Load reg. full range (limit ≤ 0.6 %) | Dropout at 0.5 A (limit ≤ 0.40 V) |
|---|---|---|---|---|
| unit_01 | 2.135 mV/V | 21.63 mV/A | 0.327 % | 0.280 V |
| unit_02 | 2.024 mV/V | 18.75 mV/A | 0.283 % | 0.303 V |
| unit_03 | 1.801 mV/V | 21.29 mV/A | 0.322 % | 0.292 V |
| unit_04 | 1.880 mV/V | 22.07 mV/A | 0.333 % | 0.318 V |
| unit_05 | 2.110 mV/V | **54.15 mV/A** | **0.821 %** | 0.275 V |

The out-of-spec unit fails only load regulation. Its defect is high output resistance,
which shows under load but not in a light-load vin sweep or in dropout. The nominal
model values are 2 mV/V, 20 mV/A and 0.30 V of dropout at 0.5 A, and the good units
scatter around them by the ±10 % part-to-part variation built into the model.

![Output voltage vs load current](results/sample/load_regulation_20261219_233441_vout_vs_iload.png)

![Output voltage vs input voltage](results/sample/line_regulation_20261219_233440_vout_vs_vin.png)

![Dropout voltage vs load current](results/sample/dropout_20261219_233441_dropout_vs_iload.png)

![Output voltage vs input voltage at 0.5 A](results/sample/dropout_20261219_233441_vout_vs_vin_full_load.png)

![Efficiency vs input voltage](results/sample/line_regulation_20261219_233440_efficiency_vs_vin.png)

Efficiency follows roughly vout/vin. That is expected for a linear regulator: the voltage
difference is dissipated as heat, so efficiency is highest just above dropout.

## The simulated DUT

`LDOModel` uses these default parameters:

| Parameter | Default | Meaning |
|---|---|---|
| vout_nom | 3.300 V | output at vin_ref and no load |
| line_reg | 2 mV/V | output change per volt of input change |
| r_out | 20 mΩ | output drop per amp of load |
| vdo_0, vdo_k | 0.10 V, 0.40 V/A | dropout = vdo_0 + vdo_k · i_load |
| i_q | 50 µA | quiescent current |
| i_max | 0.5 A | current limit (output folds back above it) |
| noise_rms | 0.5 mV | Gaussian noise on each reading, seeded for reproducibility |

`LDOModel.from_variation(seed)` makes a unit whose parameters are spread uniformly around
these values (vout_nom ±0.5 %, the rest ±10 %; i_max and noise are fixed), so several
units can be compared. The same seed always gives the same unit and the same readings.

The simulated instruments accept long or short SCPI headers in any case, answer `*IDN?`
with a fake ID (`SIMCO,PSU-1000,SIM0001,1.0`), and queue errors for `SYST:ERR?` the way
real instruments do: `-113,"Undefined header"`, `-104` data type, `-109` missing
parameter, `-222` out of range, `-350` queue overflow.

Known simplifications in the simulation:

- The PSU current limit is stored but not modelled. Exceeding it logs a warning.
- PSU voltage readback is ideal; only the DUT output has noise.
- The model is static: no transients, temperature dependence, PSRR or start-up behaviour.
- The load current is not measured; analysis uses the load setpoint.

## Adding a new instrument

A driver subclasses `Instrument` and sends commands through `_write`, `_query` and
`_query_float`, which log every exchange and parse numbers. Example for a temperature
chamber (check the exact SCPI in the instrument's programming manual; it varies by vendor):

```python
# labauto/instruments/chamber.py
from labauto.instruments.base import Instrument, format_number


class TemperatureChamber(Instrument):
    """Thermal chamber with a SCPI temperature setpoint."""

    MIN_TEMP_C = -40.0
    MAX_TEMP_C = 150.0

    def set_temperature(self, temp_c: float) -> None:
        """Set the chamber setpoint in °C."""
        if not self.MIN_TEMP_C <= temp_c <= self.MAX_TEMP_C:
            raise ValueError(f"temp_c must be within {self.MIN_TEMP_C}..{self.MAX_TEMP_C}, got {temp_c}")
        self._write(f"TEMP {format_number(temp_c)}")

    def measure_temperature(self) -> float:
        """Return the measured chamber temperature in °C."""
        return self._query_float("MEAS:TEMP?")
```

Then:

1. Export it from `labauto/instruments/__init__.py`.
2. Add its type (e.g. `chamber`) to `INSTRUMENT_TYPES` in `backend.py`, and add an entry
   under `instruments:` in the bench config with that type and its VISA address.
3. Use it from the sequencer, e.g. an outer temperature loop around the existing sweep.
4. Optional, to use it on the sim backend: add a kind to `SimResource` with handlers for
   its commands, and the bench state it affects.
5. Add tests with the `mock_resource` fixture in `tests/conftest.py`, which records the
   SCPI strings sent, the same way `tests/test_drivers.py` does.

## What changes on real hardware

Switching the bench config to `backend: visa` with real addresses is enough to run the
code, but a real bench needs more care than the simulator:

- **VISA library.** pyvisa needs a VISA implementation: NI-VISA, Keysight IO Libraries,
  or the pure-Python `pyvisa-py` (`pip install pyvisa-py`, then `visa_library: "@py"` in the
  bench config).
- **Timeouts and terminations.** `timeout_ms` is set globally or per instrument. Some
  instruments need `read_termination` / `write_termination` set per instrument, which
  the bench config supports. Slow measurements (long DMM integration times) need
  longer timeouts.
- **Settling time.** `settle_s` is 0 in the sim configs. Real supplies, loads and the DUT
  need time after each step, often tens to hundreds of ms. Waiting on `*OPC?` or checking
  readings for stability is more robust than a fixed delay.
- **Instrument-specific SCPI.** The drivers use generic commands (`VOLT`, `CURR`, `OUTP`,
  `INP`, `MEAS:VOLT:DC?`). Real instruments differ: channel selection on multi-output
  supplies (`INST:NSEL`, `(@1)`), the load mode (`FUNC CURR` / `MODE CC`), and range and
  NPLC settings on the DMM. Expect a driver subclass per instrument family.
- **Error checking.** The sequencer reads `SYST:ERR?` after reset, after setup and after
  each unit. On hardware it may also be worth checking after each setpoint change, and
  reading status registers for protection trips (OVP, OCP, OTP).
- **Safety limits.** Set PSU OVP/OCP and load protection before enabling outputs, ramp
  voltages rather than stepping them, and add a software limit on maximum vin and
  i_load per DUT. The sequencer already turns the load off and then the supply off in a
  `finally` block, including after errors.
- **Measurement setup.** Use Kelvin (4-wire) sensing at the DUT pins for both the PSU
  sense and the DMM, since 20 mΩ of output resistance is comparable to cable and contact
  resistance. Keep a single ground point to avoid ground loops, add the DUT's required
  input and output capacitors, and measure the load current rather than relying on the
  setpoint.
- **Thermal effects.** At 0.5 A and 6 V in, the LDO dissipates about 1.35 W. Self-heating
  shifts the results, so dwell time and board thermal design matter.

## Possible next steps

- Hardware-specific driver subclasses (e.g. a particular PSU and load family) and a real
  bench config.
- More tests: PSRR and load transient response (needs an oscilloscope driver),
  quiescent current, start-up time, current limit.
- Temperature sweeps with a chamber driver, and statistics across units (mean, sigma, Cpk).
- Settling by stability check instead of a fixed delay.
- Export the report to HTML or PDF, and store results in a database rather than flat files.
- A transient model of the LDO, so the simulator can exercise time-domain tests.
