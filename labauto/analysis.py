"""Metrics, pass/fail evaluation, plots and a markdown report for sequencer results.

Input is the CSV written by the sequencer plus its JSON sidecar, which carries the test
config (and so the test type and limits). Nothing here knows whether the data came from
the simulator or real instruments; the report says which, based on the sidecar.

Metrics:
    line_regulation   slope of vout vs vin above the dropout region (mV/V)
    load_regulation   slope of vout vs load current (mV/A) and total change over the load range (%)
    dropout           vin - vout where vout has fallen a set amount below its regulated value
    efficiency        vout * i_load / (vin * iin), per measurement point
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)

TESTS = ("line_regulation", "load_regulation", "dropout")


# --- Loading -------------------------------------------------------------------


@dataclass
class Run:
    """One sequencer run: measurements plus the sidecar metadata."""

    csv_path: Path
    data: pd.DataFrame
    metadata: dict[str, Any]

    @property
    def test(self) -> str:
        return self.metadata["test_config"]["test"]

    @property
    def limits(self) -> dict[str, Any]:
        return self.metadata["test_config"].get("limits") or {}


def load_run(csv_path: str | Path) -> Run:
    """Read a results CSV and the JSON sidecar next to it."""
    csv_path = Path(csv_path)
    json_path = csv_path.with_suffix(".json")
    if not json_path.exists():
        raise FileNotFoundError(f"No JSON sidecar for {csv_path} (expected {json_path}); it holds the limits")
    data = pd.read_csv(csv_path)
    with open(json_path, encoding="utf-8") as f:
        metadata = json.load(f)
    if metadata.get("status") != "completed":
        logger.warning("%s: run status is %r; results may be partial", csv_path.name, metadata.get("status"))
    return Run(csv_path=csv_path, data=data, metadata=metadata)


# --- Metrics -------------------------------------------------------------------


def linear_fit(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> tuple[float, float]:
    """Least-squares straight line through (x, y). Returns (slope, intercept)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or np.ptp(x) == 0:
        raise ValueError("Need at least two distinct x values for a linear fit")
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def line_regulation_mv_per_v(unit_data: pd.DataFrame, evaluate_above_vin: float) -> float:
    """Line regulation of one unit in mV/V: slope of vout vs measured vin above the dropout region.

    If the unit was measured at several load currents, the slope with the largest magnitude
    is returned (worst case).
    """
    worst = 0.0
    for _, group in unit_data.groupby("i_load_set"):
        regulated = group[group["vin_set"] > evaluate_above_vin]
        slope_v_per_v, _ = linear_fit(regulated["vin_meas"], regulated["vout_meas"])
        slope_mv_per_v = slope_v_per_v * 1000.0
        if abs(slope_mv_per_v) > abs(worst):
            worst = slope_mv_per_v
    return worst


def load_regulation(unit_data: pd.DataFrame) -> tuple[float, float]:
    """Load regulation of one unit.

    Returns:
        (mv_per_a, percent): the output drop per amp of load (positive when vout falls with
        load), and the fitted output change from the lowest to the highest load as a
        percentage of the fitted output at the lowest load. Uses the worst case if the
        unit was measured at several input voltages.
    """
    worst_mv_per_a = 0.0
    worst_pct = 0.0
    for _, group in unit_data.groupby("vin_set"):
        slope_v_per_a, intercept_v = linear_fit(group["i_load_set"], group["vout_meas"])
        i_min = group["i_load_set"].min()
        i_max = group["i_load_set"].max()
        vout_at_min = intercept_v + slope_v_per_a * i_min
        mv_per_a = -slope_v_per_a * 1000.0
        pct = -slope_v_per_a * (i_max - i_min) / vout_at_min * 100.0
        if abs(mv_per_a) > abs(worst_mv_per_a):
            worst_mv_per_a = mv_per_a
            worst_pct = pct
    return worst_mv_per_a, worst_pct


def dropout_voltages(unit_data: pd.DataFrame, threshold_mv: float, regulation_fit_above_vin: float) -> pd.DataFrame:
    """Dropout voltage of one unit at each load current.

    For each load: fit vout vs vin over the regulated points (vin_set >= regulation_fit_above_vin)
    to get the regulated value as a function of vin. Walking down from the highest vin, find
    where vout first falls threshold_mv below that line, interpolating between the two points
    either side. Dropout = vin - vout at that point.

    Returns:
        DataFrame with columns i_load_a, vin_dropout_v, vout_dropout_v, dropout_v
        (NaN where the sweep never reached dropout).
    """
    threshold_v = threshold_mv / 1000.0
    records = []
    for i_load_a, group in unit_data.groupby("i_load_set"):
        group = group.sort_values("vin_meas")
        vin = group["vin_meas"].to_numpy()
        vout = group["vout_meas"].to_numpy()

        regulated = group[group["vin_set"] >= regulation_fit_above_vin]
        slope, intercept = linear_fit(regulated["vin_meas"], regulated["vout_meas"])
        deficit = (intercept + slope * vin) - vout

        vin_do = vout_do = math.nan
        # Walk from the highest vin down; index k+1 is the point just above k.
        for k in range(len(vin) - 2, -1, -1):
            if deficit[k] >= threshold_v > deficit[k + 1]:
                fraction = (threshold_v - deficit[k + 1]) / (deficit[k] - deficit[k + 1])
                vin_do = vin[k + 1] + fraction * (vin[k] - vin[k + 1])
                vout_do = vout[k + 1] + fraction * (vout[k] - vout[k + 1])
                break
        if math.isnan(vin_do):
            logger.warning("No dropout found at %.3f A: sweep may not go low enough", i_load_a)
        records.append(
            {
                "i_load_a": float(i_load_a),
                "vin_dropout_v": vin_do,
                "vout_dropout_v": vout_do,
                "dropout_v": vin_do - vout_do,
            }
        )
    return pd.DataFrame.from_records(records)


def efficiency(data: pd.DataFrame) -> pd.Series:
    """Efficiency per row: (vout * i_load) / (vin * iin). NaN where input power is zero."""
    input_power_w = data["vin_meas"] * data["iin_meas"]
    output_power_w = data["vout_meas"] * data["i_load_set"]
    return (output_power_w / input_power_w.where(input_power_w > 0)).rename("efficiency")


# --- Pass/fail -----------------------------------------------------------------


@dataclass
class MetricResult:
    """One metric for one unit, with its limit and verdict (None if no limit was given)."""

    unit_id: str
    metric: str
    value: float
    units: str
    limit_text: str
    passed: bool | None
    decimals: int = 3

    @property
    def result_text(self) -> str:
        if self.passed is None:
            return "-"
        return "PASS" if self.passed else "FAIL"

    @property
    def value_text(self) -> str:
        if math.isnan(self.value):
            return "n/a"
        return f"{self.value:.{self.decimals}f} {self.units}"


def check_max(unit_id: str, metric: str, value: float, units: str, limit: Any, decimals: int = 3) -> MetricResult:
    """Compare |value| with an upper limit. A missing limit gives passed=None; NaN fails."""
    if limit is None:
        return MetricResult(unit_id, metric, value, units, "-", None, decimals)
    passed = bool((not math.isnan(value)) and abs(value) <= float(limit))
    return MetricResult(unit_id, metric, value, units, f"<= {float(limit):g} {units}", passed, decimals)


def check_min(unit_id: str, metric: str, value: float, units: str, limit: Any, decimals: int = 3) -> MetricResult:
    """Compare value with a lower limit. A missing limit gives passed=None; NaN fails."""
    if limit is None:
        return MetricResult(unit_id, metric, value, units, "-", None, decimals)
    passed = bool((not math.isnan(value)) and value >= float(limit))
    return MetricResult(unit_id, metric, value, units, f">= {float(limit):g} {units}", passed, decimals)


def vout_window(unit_id: str, data: pd.DataFrame, limits: dict[str, Any]) -> list[MetricResult]:
    """Check the lowest and highest vout reading against vout_min / vout_max."""
    return [
        check_min(unit_id, "vout min", float(data["vout_meas"].min()), "V", limits.get("vout_min"), 4),
        check_max(unit_id, "vout max", float(data["vout_meas"].max()), "V", limits.get("vout_max"), 4),
    ]


def analyze(run: Run) -> list[MetricResult]:
    """Compute every metric for every unit in the run and check it against the limits."""
    if run.test not in TESTS:
        raise ValueError(f"Unknown test type {run.test!r}; expected one of {TESTS}")
    limits = run.limits
    results: list[MetricResult] = []
    for unit_id, unit_data in sorted(run.data.groupby("unit_id"), key=lambda item: item[0]):
        if run.test == "line_regulation":
            results.extend(_analyze_line_regulation(unit_id, unit_data, limits))
        elif run.test == "load_regulation":
            results.extend(_analyze_load_regulation(unit_id, unit_data, limits))
        else:
            results.extend(_analyze_dropout(unit_id, unit_data, limits))
    return results


def _analyze_line_regulation(unit_id: str, data: pd.DataFrame, limits: dict[str, Any]) -> list[MetricResult]:
    above_vin = float(limits.get("evaluate_above_vin", data["vin_set"].min()))
    regulated = data[data["vin_set"] > above_vin]
    line_reg = line_regulation_mv_per_v(data, above_vin)
    return [
        check_max(unit_id, "line regulation", line_reg, "mV/V", limits.get("line_reg_max_mv_per_v")),
        *vout_window(unit_id, regulated, limits),
    ]


def _analyze_load_regulation(unit_id: str, data: pd.DataFrame, limits: dict[str, Any]) -> list[MetricResult]:
    mv_per_a, pct = load_regulation(data)
    return [
        check_max(unit_id, "load regulation", mv_per_a, "mV/A", limits.get("load_reg_max_mv_per_a"), 2),
        check_max(unit_id, "load regulation (full range)", pct, "%", limits.get("load_reg_max_pct")),
        *vout_window(unit_id, data, limits),
    ]


def _analyze_dropout(unit_id: str, data: pd.DataFrame, limits: dict[str, Any]) -> list[MetricResult]:
    table = dropout_voltages(
        data,
        threshold_mv=float(limits.get("dropout_threshold_mv", 100.0)),
        regulation_fit_above_vin=float(limits.get("regulation_fit_above_vin", data["vin_set"].max())),
    )
    return [
        check_max(unit_id, f"dropout @ {row.i_load_a:.2f} A", row.dropout_v, "V", limits.get("dropout_max_v"))
        for row in table.itertuples()
    ]


def unit_verdicts(results: list[MetricResult]) -> dict[str, bool]:
    """Overall PASS (True) / FAIL (False) per unit. Metrics without a limit are ignored."""
    verdicts: dict[str, bool] = {}
    for result in results:
        verdicts.setdefault(result.unit_id, True)
        if result.passed is False:
            verdicts[result.unit_id] = False
    return verdicts


# --- Plots ---------------------------------------------------------------------

# Categorical series colours in fixed order (one per unit), plus a marker per unit so
# units stay distinguishable without relying on colour alone.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
LIMIT_COLOR = "#666666"
FIG_SIZE_IN = (7.0, 4.2)
FIG_DPI = 150


def _new_axes(title: str, xlabel: str, ylabel: str) -> tuple[Figure, Axes]:
    figure = Figure(figsize=FIG_SIZE_IN, dpi=FIG_DPI, layout="constrained")
    ax = figure.add_subplot()
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=INK_SECONDARY, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=9)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    return figure, ax


def _series_style(index: int, n_points: int) -> dict[str, Any]:
    cycle = index // len(SERIES_COLORS)
    return {
        "color": SERIES_COLORS[index % len(SERIES_COLORS)],
        "marker": SERIES_MARKERS[index % len(SERIES_MARKERS)],
        "linestyle": ["-", "--", ":"][cycle % 3],
        "linewidth": 1.2,
        "markersize": 4,
        "markevery": max(1, n_points // 12),
    }


def _limit_line(ax: Axes, value: float | None, label: str, horizontal: bool = True) -> None:
    if value is None:
        return
    if horizontal:
        ax.axhline(value, color=LIMIT_COLOR, linestyle="--", linewidth=0.9)
        ax.annotate(label, xy=(1.0, value), xycoords=("axes fraction", "data"), xytext=(-4, 3),
                    textcoords="offset points", ha="right", va="bottom", fontsize=7.5, color=INK_SECONDARY)
    else:
        ax.axvline(value, color=LIMIT_COLOR, linestyle=":", linewidth=0.9)
        ax.annotate(label, xy=(value, 0.02), xycoords=("data", "axes fraction"), xytext=(3, 0),
                    textcoords="offset points", ha="left", va="bottom", fontsize=7.5, color=INK_SECONDARY)


def _plot_units(ax: Axes, data: pd.DataFrame, x: str, y: pd.Series | str) -> None:
    y_values = data[y] if isinstance(y, str) else y
    for index, (unit_id, unit_data) in enumerate(sorted(data.groupby("unit_id"), key=lambda item: item[0])):
        unit_data = unit_data.sort_values(x)
        ax.plot(unit_data[x], y_values.loc[unit_data.index], label=unit_id, **_series_style(index, len(unit_data)))
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="center left", bbox_to_anchor=(1.01, 0.5))


def plot_vout_vs_vin(run: Run, path: Path) -> Path:
    """vout vs vin, one line per unit, with vout limits and the line-regulation fit boundary."""
    limits = run.limits
    figure, ax = _new_axes("Output voltage vs input voltage", "Input voltage, vin (V)", "Output voltage, vout (V)")
    _plot_units(ax, run.data, "vin_meas", "vout_meas")
    _limit_line(ax, limits.get("vout_min"), f"vout min {limits.get('vout_min')} V")
    _limit_line(ax, limits.get("vout_max"), f"vout max {limits.get('vout_max')} V")
    _limit_line(ax, limits.get("evaluate_above_vin"), "line-reg fit region ->", horizontal=False)
    figure.savefig(path)
    return path


def plot_vout_vs_iload(run: Run, path: Path) -> Path:
    """vout vs load current, one line per unit, with vout limits."""
    limits = run.limits
    figure, ax = _new_axes("Output voltage vs load current", "Load current, i_load (A)", "Output voltage, vout (V)")
    _plot_units(ax, run.data, "i_load_set", "vout_meas")
    _limit_line(ax, limits.get("vout_min"), f"vout min {limits.get('vout_min')} V")
    _limit_line(ax, limits.get("vout_max"), f"vout max {limits.get('vout_max')} V")
    figure.savefig(path)
    return path


def plot_efficiency_vs_vin(run: Run, path: Path) -> Path:
    """Efficiency (%) vs vin, one line per unit."""
    figure, ax = _new_axes("Efficiency vs input voltage", "Input voltage, vin (V)", "Efficiency (%)")
    _plot_units(ax, run.data, "vin_meas", efficiency(run.data) * 100.0)
    figure.savefig(path)
    return path


def plot_dropout_vs_iload(run: Run, path: Path) -> Path:
    """Dropout voltage vs load current, one line per unit, with the dropout limit."""
    limits = run.limits
    rows = []
    for unit_id, unit_data in run.data.groupby("unit_id"):
        table = dropout_voltages(
            unit_data,
            threshold_mv=float(limits.get("dropout_threshold_mv", 100.0)),
            regulation_fit_above_vin=float(limits.get("regulation_fit_above_vin", unit_data["vin_set"].max())),
        )
        table["unit_id"] = unit_id
        rows.append(table)
    table = pd.concat(rows, ignore_index=True)
    figure, ax = _new_axes("Dropout voltage vs load current", "Load current, i_load (A)", "Dropout voltage (V)")
    _plot_units(ax, table, "i_load_a", "dropout_v")
    _limit_line(ax, limits.get("dropout_max_v"), f"dropout max {limits.get('dropout_max_v')} V")
    ax.set_ylim(bottom=0)
    figure.savefig(path)
    return path


def plot_dropout_curves(run: Run, path: Path) -> Path:
    """vout vs vin at the highest tested load, one line per unit: shows the dropout knee."""
    i_load_max = run.data["i_load_set"].max()
    subset = run.data[run.data["i_load_set"] == i_load_max]
    figure, ax = _new_axes(
        f"Output voltage vs input voltage at {i_load_max:.2f} A",
        "Input voltage, vin (V)",
        "Output voltage, vout (V)",
    )
    _plot_units(ax, subset, "vin_meas", "vout_meas")
    figure.savefig(path)
    return path


PLOTS_FOR_TEST = {
    "line_regulation": [("vout_vs_vin", plot_vout_vs_vin), ("efficiency_vs_vin", plot_efficiency_vs_vin)],
    "load_regulation": [("vout_vs_iload", plot_vout_vs_iload)],
    "dropout": [("dropout_vs_iload", plot_dropout_vs_iload), ("vout_vs_vin_full_load", plot_dropout_curves)],
}


def make_plots(run: Run, out_dir: Path) -> list[Path]:
    """Save the plots that apply to this run's test type. Returns the PNG paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, plot in PLOTS_FOR_TEST[run.test]:
        path = out_dir / f"{run.csv_path.stem}_{name}.png"
        paths.append(plot(run, path))
        logger.info("Saved %s", path)
    return paths


# --- Report --------------------------------------------------------------------


@dataclass
class RunReport:
    """Analysis output for one run, ready to be written into the report."""

    run: Run
    results: list[MetricResult]
    plots: list[Path] = field(default_factory=list)

    @property
    def verdicts(self) -> dict[str, bool]:
        return unit_verdicts(self.results)


def analyze_run(csv_path: str | Path, out_dir: Path) -> RunReport:
    """Load a run, compute its metrics and save its plots."""
    run = load_run(csv_path)
    return RunReport(run=run, results=analyze(run), plots=make_plots(run, out_dir))


def render_report(reports: list[RunReport], report_path: Path, generated: datetime | None = None) -> str:
    """Return the markdown report for one or more runs. Plot links are relative to report_path."""
    generated = generated or datetime.now()
    lines = ["# LDO characterisation report", ""]
    if any(r.run.metadata.get("simulated") for r in reports):
        lines += [
            "> **Simulated data.** These results come from a simulated LDO model (`labauto/sim`), "
            "driven through the same SCPI drivers that would control real instruments. "
            "They are not hardware measurements.",
            "",
        ]
    lines += [f"Generated: {generated:%Y-%m-%d %H:%M:%S}", ""]
    lines += _overall_section(reports)
    for report in reports:
        lines += _run_section(report, report_path.parent)
    return "\n".join(lines) + "\n"


def write_report(reports: list[RunReport], out_dir: Path) -> Path:
    """Write results/report_<timestamp>.md and return its path."""
    generated = datetime.now()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"report_{generated:%Y%m%d_%H%M%S}.md"
    counter = 1
    while path.exists():
        path = out_dir / f"report_{generated:%Y%m%d_%H%M%S}_{counter}.md"
        counter += 1
    path.write_text(render_report(reports, path, generated), encoding="utf-8")
    logger.info("Wrote report %s", path)
    return path


def _overall_section(reports: list[RunReport]) -> list[str]:
    tests = [r.run.test for r in reports]
    units = sorted({unit for r in reports for unit in r.verdicts})
    lines = ["## Summary", "", "| Unit | " + " | ".join(tests) + " | Overall |", "|---" * (len(tests) + 2) + "|"]
    for unit in units:
        cells = []
        overall = True
        for report in reports:
            verdict = report.verdicts.get(unit)
            if verdict is None:
                cells.append("-")
                continue
            cells.append("PASS" if verdict else "**FAIL**")
            overall = overall and verdict
        lines.append(f"| {unit} | " + " | ".join(cells) + f" | {'PASS' if overall else '**FAIL**'} |")
    return lines + [""]


def _run_section(report: RunReport, report_dir: Path) -> list[str]:
    meta = report.run.metadata
    lines = [
        f"## {report.run.test}",
        "",
        f"- Data: `{report.run.csv_path.name}` ({meta.get('rows', len(report.run.data))} rows, status: {meta.get('status')})",
        f"- Run: {meta.get('start_time')} to {meta.get('end_time')}, backend: `{meta.get('backend')}`",
    ]
    for name, idn in (meta.get("instruments") or {}).items():
        lines.append(f"- {name}: `{idn}`")
    lines += ["", "| Unit | Metric | Value | Limit | Result |", "|---|---|---|---|---|"]
    for r in report.results:
        result = r.result_text if r.passed is not False else f"**{r.result_text}**"
        lines.append(f"| {r.unit_id} | {r.metric} | {r.value_text} | {r.limit_text} | {result} |")
    lines.append("")
    for plot in report.plots:
        relative = Path(_relative_to(plot, report_dir)).as_posix()
        lines += [f"![{plot.stem}]({relative})", ""]
    return lines


def _relative_to(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path.resolve())
