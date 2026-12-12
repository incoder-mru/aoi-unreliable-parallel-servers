#!/usr/bin/env python3
"""Generate the complementary three-panel IEEE-style AoI figure.

The analytical curves use the exact matrix expressions in ``aoi_matrices.py``.
Monte Carlo markers are produced by the independent packet-level simulator in
``aoi_simulator.cpp``. Confidence intervals are Student-t intervals over
independent replication means.

Panels
------
(a) AAoI versus delta/mu, where delta=beta+gamma, at fixed availability
    a=gamma/delta=0.7 and normalized load rho=0.5, for c in {1,2,3}.
(b) AAoI versus c in {1,...,6} at fixed lambda=0.3 and delta=1, for
    a in {0.5,0.7,0.9}.
(c) Informative-departure probability versus rho for c in {1,2,3}, with
    beta=0.3 and gamma=0.7.

The fully reliable beta=0 common-buffer M/M/c baseline is included in every
panel: at matched rho in (a) and (c), and at matched lambda in (b).

Every analytical and simulated point satisfies
    rho = lambda * (beta + gamma) / (c * mu * gamma) < 1.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import t as student_t

from aoi_matrices import Parameters, exact
from simulation_backend import build_simulator, simulator_path


HERE = Path(__file__).resolve().parent
SIM_SOURCE = HERE / "aoi_simulator.cpp"
SIM_BINARY = simulator_path()
CACHE_FILE = HERE / "data" / "fig3_mc_results.json"
VALIDATION_FILE = HERE / "outputs" / "fig3_validation_report.json"

MU = 1.0
SERVER_COUNTS = (1, 2, 3)

# Panel (a): fixed availability and load, with both failure and repair rates
# scaled by delta. This changes temporal correlation without changing rho.
SWITCH_AVAILABILITY = 0.7
SWITCH_RHO = 0.5
DELTA_CURVE = np.logspace(-1.0, 1.0, 33)
DELTA_MC = np.array([0.1, 0.3, 1.0, 3.0, 10.0])

# Panel (b): add servers at the same offered traffic and switching time scale.
REDUNDANCY_LAMBDA = 0.3
REDUNDANCY_DELTA = 1.0
AVAILABILITIES = (0.5, 0.7, 0.9)
REDUNDANCY_COUNTS = tuple(range(1, 7))

# The reliable common-buffer M/M/c baseline uses beta=0. Gamma is immaterial
# in this limit but is set to one to retain a well-defined availability CTMC.
RELIABLE_GAMMA = 1.0
RELIABLE_STYLE = (0, (4.0, 2.2))

# Panel (c): quantify the out-of-order effect through p_I.
ORDER_BETA = 0.3
ORDER_GAMMA = 0.7
RHO_CURVE = np.linspace(0.10, 0.90, 33)
RHO_MC = np.array([0.10, 0.30, 0.50, 0.70, 0.90])

# Okabe-Ito palette: distinguishable under common forms of color blindness.
COLORS = {1: "#0072B2", 2: "#D55E00", 3: "#009E73"}
MARKERS = {1: "o", 2: "s", 3: "D"}
AVAILABILITY_COLORS = {0.5: "#0072B2", 0.7: "#D55E00", 0.9: "#009E73"}
AVAILABILITY_MARKERS = {0.5: "o", 0.7: "s", 0.9: "D"}


def checked_parameters(
    c: int,
    lam: float,
    beta: float,
    gamma: float,
    expected_rho: float | None = None,
) -> Parameters:
    """Construct a stable parameter set and verify its normalized load."""
    p = Parameters(c=c, lam=lam, mu=MU, beta=beta, gamma=gamma)
    if not 0.0 < p.rho < 1.0:
        raise ValueError(f"Unstable parameters: {p}")
    if expected_rho is not None and not np.isclose(
        p.rho, expected_rho, rtol=0.0, atol=3e-14
    ):
        raise ArithmeticError(
            f"Load parameterization is inconsistent: {p.rho} != {expected_rho}"
        )
    return p


def switching_parameters(c: int, delta: float) -> Parameters:
    """Panel (a): fixed availability and load while varying switching speed."""
    beta = (1.0 - SWITCH_AVAILABILITY) * delta
    gamma = SWITCH_AVAILABILITY * delta
    lam = SWITCH_RHO * c * MU * SWITCH_AVAILABILITY
    return checked_parameters(c, lam, beta, gamma, SWITCH_RHO)


def redundancy_parameters(c: int, availability: float) -> Parameters:
    """Panel (b): fixed arrival rate and switching speed while varying c."""
    beta = (1.0 - availability) * REDUNDANCY_DELTA
    gamma = availability * REDUNDANCY_DELTA
    return checked_parameters(c, REDUNDANCY_LAMBDA, beta, gamma)


def ordering_parameters(c: int, rho: float) -> Parameters:
    """Panel (c): fixed failure/repair rates at the requested load."""
    availability = ORDER_GAMMA / (ORDER_BETA + ORDER_GAMMA)
    lam = rho * c * MU * availability
    return checked_parameters(c, lam, ORDER_BETA, ORDER_GAMMA, rho)


def reliable_matched_rho_parameters(c: int, rho: float) -> Parameters:
    """Reliable baseline at the same normalized load rho."""
    lam = rho * c * MU
    return checked_parameters(c, lam, 0.0, RELIABLE_GAMMA, rho)


def reliable_fixed_lambda_parameters(c: int) -> Parameters:
    """Reliable baseline at panel (b)'s fixed offered arrival rate."""
    return checked_parameters(c, REDUNDANCY_LAMBDA, 0.0, RELIABLE_GAMMA)


def case_key(p: Parameters) -> str:
    """Stable cache key shared by overlapping points across panels."""
    return (
        f"c={p.c}|lambda={p.lam:.12g}|mu={p.mu:.12g}|"
        f"beta={p.beta:.12g}|gamma={p.gamma:.12g}"
    )


def required_simulation_parameters() -> list[Parameters]:
    """Return all unique Monte Carlo cases in deterministic order."""
    cases = {}
    for delta in DELTA_MC:
        for c in SERVER_COUNTS:
            p = switching_parameters(c, float(delta))
            cases[case_key(p)] = p
    for c in SERVER_COUNTS:
        p = reliable_matched_rho_parameters(c, SWITCH_RHO)
        cases[case_key(p)] = p
    for availability in AVAILABILITIES:
        for c in REDUNDANCY_COUNTS:
            p = redundancy_parameters(c, availability)
            cases[case_key(p)] = p
    for c in REDUNDANCY_COUNTS:
        p = reliable_fixed_lambda_parameters(c)
        cases[case_key(p)] = p
    for rho in RHO_MC:
        for c in SERVER_COUNTS:
            p = ordering_parameters(c, float(rho))
            cases[case_key(p)] = p
            baseline = reliable_matched_rho_parameters(c, float(rho))
            cases[case_key(baseline)] = baseline
    return [cases[key] for key in sorted(cases)]


def compile_simulator() -> None:
    """Compile the independent event-driven simulator when needed."""
    build_simulator()


def cache_metadata(args: argparse.Namespace) -> dict:
    return {
        "cases": [case_key(p) for p in required_simulation_parameters()],
        "replications": args.replications,
        "duration": args.duration,
        "warmup": args.warmup,
        "seed_base": args.seed_base,
    }


def simulate_confidence_intervals(args: argparse.Namespace) -> dict:
    """Run or load Monte Carlo estimates and 95% confidence intervals."""
    expected_meta = cache_metadata(args)
    output_cache = Path(args.output).resolve().parent / "fig3_mc_results.json"
    if output_cache == CACHE_FILE.resolve():
        raise ValueError("Choose an output directory outside data/ to preserve reference results")
    if not args.recompute:
        for candidate in (output_cache, CACHE_FILE):
            if candidate.exists():
                cached = json.loads(candidate.read_text())
                if cached.get("metadata") == expected_meta:
                    print(f"Using saved Monte Carlo data: {candidate}")
                    return cached["cases"]

    compile_simulator()
    case_specs = required_simulation_parameters()
    tasks = []
    for case_index, p in enumerate(case_specs):
        for replication in range(args.replications):
            seed = args.seed_base + 1_000_003 * case_index + 7_919 * replication
            tasks.append((case_index, replication, p, seed))

    def run_one(task):
        case_index, replication, p, seed = task
        command = [
            str(SIM_BINARY),
            str(p.c),
            f"{p.lam:.17g}",
            f"{p.mu:.17g}",
            f"{p.beta:.17g}",
            f"{p.gamma:.17g}",
            f"{args.warmup:.17g}",
            f"{args.duration:.17g}",
            str(seed),
        ]
        result = json.loads(subprocess.check_output(command, text=True))
        return case_index, replication, seed, result

    grouped = {index: [] for index in range(len(case_specs))}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for case_index, replication, seed, result in pool.map(run_one, tasks):
            grouped[case_index].append((replication, seed, result))

    metrics = ("average_aoi", "mean_paoi", "informative_probability")
    diagnostics = ("mean_available", "throughput", "arrival_rate")
    critical = float(student_t.ppf(0.975, args.replications - 1))
    cases = {}
    for case_index, p in enumerate(case_specs):
        trials = sorted(grouped[case_index])
        record = {
            "c": p.c,
            "lambda": p.lam,
            "mu": p.mu,
            "beta": p.beta,
            "gamma": p.gamma,
            "rho": p.rho,
            "availability": p.gamma / (p.beta + p.gamma),
            "delta": p.beta + p.gamma,
            "replications": [],
        }
        for replication, seed, result in trials:
            record["replications"].append(
                {
                    "replication": replication,
                    "seed": seed,
                    **{
                        field: result[field]
                        for field in metrics + diagnostics
                    },
                }
            )
        for metric in metrics:
            values = np.array([x[metric] for x in record["replications"]])
            estimate = float(values.mean())
            half_width = float(
                critical * values.std(ddof=1) / np.sqrt(args.replications)
            )
            record[metric] = {
                "estimate": estimate,
                "half_width_95": half_width,
            }
        cases[case_key(p)] = record

    output_cache.parent.mkdir(parents=True, exist_ok=True)
    output_cache.write_text(
        json.dumps({"metadata": expected_meta, "cases": cases}, indent=2) + "\n"
    )
    return cases


def update_residuals(summary: dict, result: dict) -> None:
    """Accumulate the largest numerical residual from an exact evaluation."""
    checks = result["checks"]
    names = (
        "R_residual",
        "boundary_residual",
        "normalization_error",
        "environment_error",
        "throughput_error",
        "K_stochastic_error",
        "C_Stein_residual",
        "W_Stein_residual",
    )
    for name in names:
        summary[name] = max(summary.get(name, 0.0), abs(float(checks[name])))
    summary["max_spectral_radius_R"] = max(
        summary.get("max_spectral_radius_R", 0.0),
        float(checks["spectral_radius_R"]),
    )
    summary["max_rho"] = max(summary.get("max_rho", 0.0), result["rho"])


def analytical_curves() -> tuple[dict, dict]:
    """Evaluate every exact curve and collect matrix-equation residuals."""
    curves = {
        "switching": {},
        "switching_baseline": {},
        "redundancy": {},
        "redundancy_baseline": None,
        "ordering": {},
        "ordering_baseline": {},
    }
    residuals = {}

    for c in SERVER_COUNTS:
        values = []
        for delta in DELTA_CURVE:
            result = exact(switching_parameters(c, float(delta)), direct_check=False)
            update_residuals(residuals, result)
            values.append(result["average_aoi"])
        curves["switching"][str(c)] = np.asarray(values)
        baseline = exact(
            reliable_matched_rho_parameters(c, SWITCH_RHO), direct_check=False
        )
        update_residuals(residuals, baseline)
        curves["switching_baseline"][str(c)] = np.full_like(
            DELTA_CURVE, baseline["average_aoi"]
        )

    for availability in AVAILABILITIES:
        values = []
        for c in REDUNDANCY_COUNTS:
            result = exact(redundancy_parameters(c, availability), direct_check=False)
            update_residuals(residuals, result)
            values.append(result["average_aoi"])
        curves["redundancy"][f"{availability:.1f}"] = np.asarray(values)

    baseline_values = []
    for c in REDUNDANCY_COUNTS:
        result = exact(reliable_fixed_lambda_parameters(c), direct_check=False)
        update_residuals(residuals, result)
        baseline_values.append(result["average_aoi"])
    curves["redundancy_baseline"] = np.asarray(baseline_values)

    for c in SERVER_COUNTS:
        values = []
        baseline_values = []
        for rho in RHO_CURVE:
            result = exact(ordering_parameters(c, float(rho)), direct_check=False)
            update_residuals(residuals, result)
            values.append(result["informative_probability"])
            baseline = exact(
                reliable_matched_rho_parameters(c, float(rho)), direct_check=False
            )
            update_residuals(residuals, baseline)
            baseline_values.append(baseline["informative_probability"])
        curves["ordering"][str(c)] = np.asarray(values)
        curves["ordering_baseline"][str(c)] = np.asarray(baseline_values)

    return curves, residuals


def exact_value(p: Parameters, metric: str) -> float:
    return float(exact(p, direct_check=False)[metric])


def validation_report(curves: dict, residuals: dict, simulations: dict) -> dict:
    """Check the plotted formulas, direct tail sums, limits, and MC agreement."""
    direct_cases = [
        switching_parameters(1, 0.1),
        switching_parameters(2, 1.0),
        switching_parameters(3, 10.0),
        redundancy_parameters(1, 0.5),
        redundancy_parameters(3, 0.7),
        redundancy_parameters(6, 0.9),
        ordering_parameters(1, 0.9),
        ordering_parameters(2, 0.5),
        ordering_parameters(3, 0.9),
        reliable_matched_rho_parameters(2, SWITCH_RHO),
        reliable_fixed_lambda_parameters(1),
        reliable_matched_rho_parameters(3, 0.9),
    ]
    direct_tail_error = 0.0
    for p in direct_cases:
        result = exact(p, direct_check=True)
        direct_tail_error = max(
            direct_tail_error, abs(float(result["checks"]["direct_tail_error"]))
        )

    c1 = redundancy_parameters(1, 0.5)
    c1_result = exact(c1, direct_check=True)
    delta = c1.beta + c1.gamma
    c1_peak_formula = 1.0 / c1.lam + (
        delta**2 + c1.mu * c1.beta
    ) / (delta * (c1.mu * c1.gamma - c1.lam * delta))
    c1_peak_formula_error = abs(c1_result["mean_paoi"] - c1_peak_formula)

    c1_reliable = reliable_fixed_lambda_parameters(1)
    c1_reliable_result = exact(c1_reliable, direct_check=True)
    c1_reliable_aoi = (
        1.0 / c1_reliable.lam
        + 1.0 / c1_reliable.mu
        + c1_reliable.lam**2
        / (c1_reliable.mu**2 * (c1_reliable.mu - c1_reliable.lam))
    )
    c1_reliable_paoi = 1.0 / c1_reliable.lam + 1.0 / (
        c1_reliable.mu - c1_reliable.lam
    )
    c1_reliable_aoi_error = abs(
        c1_reliable_result["average_aoi"] - c1_reliable_aoi
    )
    c1_reliable_paoi_error = abs(
        c1_reliable_result["mean_paoi"] - c1_reliable_paoi
    )

    c2_boundary = exact(switching_parameters(2, 1.0), direct_check=False)["checks"]
    if c2_boundary["boundary_states_A"] != 22:
        raise AssertionError("The c=2 AAoI boundary must contain 22 states")
    if c2_boundary["boundary_states_P"] != 28:
        raise AssertionError("The c=2 PAoI boundary must contain 28 states")

    pinfo_c1_error = max(
        max(abs(value - 1.0) for value in curves["ordering"]["1"]),
        max(abs(value - 1.0) for value in curves["ordering_baseline"]["1"]),
    )
    comparisons = []

    def compare(panel: str, xvalue: float, p: Parameters, metric: str) -> None:
        exact_metric = exact_value(p, metric)
        if metric == "informative_probability" and p.c == 1:
            # Generation order is preserved with one server: this is exactly 1.
            exact_metric = 1.0
        observed = simulations[case_key(p)][metric]
        estimate = observed["estimate"]
        half_width = observed["half_width_95"]
        comparisons.append(
            {
                "panel": panel,
                "x": xvalue,
                "case": case_key(p),
                "metric": metric,
                "exact": exact_metric,
                "estimate": estimate,
                "half_width_95": half_width,
                "relative_error": abs(estimate - exact_metric) / abs(exact_metric),
                "ci_contains_exact": abs(estimate - exact_metric) <= half_width,
            }
        )

    for delta in DELTA_MC:
        for c in SERVER_COUNTS:
            compare(
                "a-unreliable",
                float(delta),
                switching_parameters(c, float(delta)),
                "average_aoi",
            )
    for c in SERVER_COUNTS:
        compare(
            "a-reliable",
            1.0,
            reliable_matched_rho_parameters(c, SWITCH_RHO),
            "average_aoi",
        )
    for availability in AVAILABILITIES:
        for c in REDUNDANCY_COUNTS:
            compare(
                "b-unreliable",
                float(c),
                redundancy_parameters(c, availability),
                "average_aoi",
            )
    for c in REDUNDANCY_COUNTS:
        compare(
            "b-reliable",
            float(c),
            reliable_fixed_lambda_parameters(c),
            "average_aoi",
        )
    for rho in RHO_MC:
        for c in SERVER_COUNTS:
            compare(
                "c-unreliable",
                float(rho),
                ordering_parameters(c, float(rho)),
                "informative_probability",
            )
            compare(
                "c-reliable",
                float(rho),
                reliable_matched_rho_parameters(c, float(rho)),
                "informative_probability",
            )

    max_comparison = max(comparisons, key=lambda item: item["relative_error"])
    max_throughput_relative_error = 0.0
    max_arrival_rate_relative_error = 0.0
    max_availability_absolute_error = 0.0
    max_simulated_c1_pI_error = 0.0
    for case in simulations.values():
        replications = case["replications"]
        mean_throughput = float(np.mean([x["throughput"] for x in replications]))
        mean_arrival_rate = float(np.mean([x["arrival_rate"] for x in replications]))
        mean_available = float(np.mean([x["mean_available"] for x in replications]))
        expected_available = case["c"] * case["availability"]
        max_throughput_relative_error = max(
            max_throughput_relative_error,
            abs(mean_throughput - case["lambda"]) / case["lambda"],
        )
        max_arrival_rate_relative_error = max(
            max_arrival_rate_relative_error,
            abs(mean_arrival_rate - case["lambda"]) / case["lambda"],
        )
        max_availability_absolute_error = max(
            max_availability_absolute_error,
            abs(mean_available - expected_available),
        )
        if case["c"] == 1:
            max_simulated_c1_pI_error = max(
                max_simulated_c1_pI_error,
                abs(case["informative_probability"]["estimate"] - 1.0),
            )
    report = {
        "parameterization": {
            "all_points_stable": residuals["max_rho"] < 1.0,
            "maximum_rho": residuals["max_rho"],
            "panel_a_fixed_availability": SWITCH_AVAILABILITY,
            "panel_a_fixed_rho": SWITCH_RHO,
            "panel_b_fixed_lambda": REDUNDANCY_LAMBDA,
            "panel_b_fixed_delta": REDUNDANCY_DELTA,
            "reliable_baseline": {
                "definition": "beta=0 common-buffer M/M/c",
                "panels_a_and_c": "matched normalized load rho",
                "panel_b": "matched fixed arrival rate lambda",
            },
        },
        "draft_consistency": {
            "c2_boundary_states_A": c2_boundary["boundary_states_A"],
            "c2_boundary_states_P": c2_boundary["boundary_states_P"],
            "maximum_c1_pI_error_from_one": pinfo_c1_error,
            "c1_unreliable_peak_formula_error": c1_peak_formula_error,
            "c1_reliable_aoi_formula_error": c1_reliable_aoi_error,
            "c1_reliable_paoi_formula_error": c1_reliable_paoi_error,
            "maximum_direct_tail_sum_error": direct_tail_error,
            "matrix_residual_maxima": residuals,
        },
        "monte_carlo": {
            "number_of_plotted_comparisons": len(comparisons),
            "ci_contains_exact_count": sum(
                item["ci_contains_exact"] for item in comparisons
            ),
            "maximum_relative_error": max_comparison["relative_error"],
            "maximum_relative_error_case": max_comparison,
            "simulator_process_checks": {
                "maximum_throughput_relative_error": max_throughput_relative_error,
                "maximum_arrival_rate_relative_error": max_arrival_rate_relative_error,
                "maximum_mean_availability_absolute_error": (
                    max_availability_absolute_error
                ),
                "maximum_simulated_c1_pI_error_from_one": (
                    max_simulated_c1_pI_error
                ),
            },
            "comparisons": comparisons,
        },
    }
    VALIDATION_FILE.parent.mkdir(parents=True, exist_ok=True)
    VALIDATION_FILE.write_text(json.dumps(report, indent=2) + "\n")
    return report


def configure_style() -> None:
    """Match the compact serif style of the supplied IEEE sample figure."""
    mpl.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 8.2,
            "axes.labelsize": 9.0,
            "axes.linewidth": 0.75,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.fontsize": 7.0,
            "legend.framealpha": 0.92,
            "legend.borderpad": 0.25,
            "legend.handlelength": 1.75,
            "legend.handletextpad": 0.45,
            "legend.columnspacing": 0.70,
            "grid.color": "#B0B0B0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.45,
            "grid.alpha": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def add_mc_marker(
    ax,
    cases: dict,
    metric: str,
    xvalues,
    parameters,
    color: str,
    marker: str,
) -> None:
    means = []
    half_widths = []
    for p in parameters:
        item = cases[case_key(p)][metric]
        means.append(item["estimate"])
        half_widths.append(item["half_width_95"])
    ax.errorbar(
        xvalues,
        means,
        yerr=half_widths,
        linestyle="none",
        marker=marker,
        markersize=3.6,
        markerfacecolor="white",
        markeredgecolor=color,
        markeredgewidth=0.85,
        ecolor=color,
        elinewidth=0.70,
        capsize=1.6,
        capthick=0.70,
        zorder=5,
    )


def compact_legend(ax, handles: list, location: str, anchor: tuple) -> None:
    """Place exactly six entries in a three-row, two-column panel legend."""
    if len(handles) != 6:
        raise ValueError("Each compact legend must contain exactly six entries")
    ax.legend(
        handles=handles,
        loc=location,
        bbox_to_anchor=anchor,
        ncol=2,
        fontsize=7.0,
        columnspacing=0.70,
        handlelength=1.75,
        handletextpad=0.45,
        labelspacing=0.25,
        borderpad=0.22,
        borderaxespad=0.0,
        frameon=True,
    )


def format_common_axis(ax) -> None:
    ax.grid(True, which="major")
    ax.set_axisbelow(True)


def generate_figure(args: argparse.Namespace) -> tuple[Path, Path, dict]:
    global VALIDATION_FILE
    VALIDATION_FILE = Path(args.output).resolve().parent / "fig3_validation_report.json"
    configure_style()
    curves, residuals = analytical_curves()
    simulations = simulate_confidence_intervals(args)
    report = validation_report(curves, residuals, simulations)

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.15))
    fig.subplots_adjust(
        left=0.064, right=0.995, bottom=0.225, top=0.975, wspace=0.30
    )

    # Panel (a): temporal correlation at fixed availability and load.
    ax = axes[0]
    for c in SERVER_COUNTS:
        ax.plot(
            DELTA_CURVE,
            curves["switching_baseline"][str(c)],
            color=COLORS[c],
            linewidth=1.25,
            linestyle=RELIABLE_STYLE,
            zorder=2,
        )
        ax.plot(
            DELTA_CURVE,
            curves["switching"][str(c)],
            color=COLORS[c],
            linewidth=1.45,
            linestyle="-",
            zorder=3,
        )
        add_mc_marker(
            ax,
            simulations,
            "average_aoi",
            DELTA_MC,
            [switching_parameters(c, float(delta)) for delta in DELTA_MC],
            COLORS[c],
            MARKERS[c],
        )
        add_mc_marker(
            ax,
            simulations,
            "average_aoi",
            [1.0],
            [reliable_matched_rho_parameters(c, SWITCH_RHO)],
            COLORS[c],
            MARKERS[c],
        )
    ax.set_xscale("log")
    ax.set_xlim(0.09, 11.0)
    ax.set_xticks([0.1, 0.3, 1.0, 3.0, 10.0])
    ax.set_xticklabels(["0.1", "0.3", "1", "3", "10"])
    ax.set_ylim(1.2, 14.5)
    ax.set_yticks(np.arange(2.0, 15.0, 2.0))
    ax.set_xlabel(r"(a) Switching rate $(\delta/\mu)$")
    ax.set_ylabel(r"AAoI ($\overline{\Delta}$)")
    format_common_axis(ax)
    server_handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[c],
            linewidth=1.35,
            marker=MARKERS[c],
            markersize=3.8,
            markerfacecolor="white",
            markeredgewidth=0.85,
            label=rf"$c={c}$",
        )
        for c in SERVER_COUNTS
    ]
    unreliable_handle = Line2D(
        [0], [0], color="black", linewidth=1.35, linestyle="-", label="Unreliable"
    )
    reliable_handle = Line2D(
        [0],
        [0],
        color="black",
        linewidth=1.25,
        linestyle=RELIABLE_STYLE,
        label="Reliable",
    )
    mc_handle = Line2D(
        [0],
        [0],
        color="0.2",
        linestyle="none",
        marker="o",
        markersize=3.8,
        markerfacecolor="white",
        label="MC (95% CI)",
    )
    compact_legend(
        ax,
        server_handles + [unreliable_handle, reliable_handle, mc_handle],
        "upper right",
        (0.985, 0.985),
    )

    # Panel (b): diminishing returns from adding servers at fixed lambda.
    ax = axes[1]
    for availability in AVAILABILITIES:
        color = AVAILABILITY_COLORS[availability]
        marker = AVAILABILITY_MARKERS[availability]
        ax.plot(
            REDUNDANCY_COUNTS,
            curves["redundancy"][f"{availability:.1f}"],
            color=color,
            linewidth=1.45,
            linestyle="-",
            zorder=3,
        )
        add_mc_marker(
            ax,
            simulations,
            "average_aoi",
            REDUNDANCY_COUNTS,
            [redundancy_parameters(c, availability) for c in REDUNDANCY_COUNTS],
            color,
            marker,
        )
    ax.plot(
        REDUNDANCY_COUNTS,
        curves["redundancy_baseline"],
        color="black",
        linewidth=1.25,
        linestyle=RELIABLE_STYLE,
        zorder=4,
    )
    add_mc_marker(
        ax,
        simulations,
        "average_aoi",
        REDUNDANCY_COUNTS,
        [reliable_fixed_lambda_parameters(c) for c in REDUNDANCY_COUNTS],
        "black",
        "^",
    )
    ax.set_xlim(0.8, 6.2)
    ax.set_xticks(REDUNDANCY_COUNTS)
    ax.set_ylim(3.8, 10.2)
    ax.set_yticks(np.arange(4.0, 10.1, 1.0))
    ax.set_xlabel(r"(b) Number of servers $(c)$")
    ax.set_ylabel(r"AAoI ($\overline{\Delta}$)")
    format_common_axis(ax)
    availability_handles = [
        Line2D(
            [0],
            [0],
            color=AVAILABILITY_COLORS[availability],
            linewidth=1.35,
            marker=AVAILABILITY_MARKERS[availability],
            markersize=3.8,
            markerfacecolor="white",
            markeredgewidth=0.85,
            label=rf"$a={availability:.1f}$",
        )
        for availability in AVAILABILITIES
    ]
    compact_legend(
        ax,
        availability_handles + [unreliable_handle, reliable_handle, mc_handle],
        "upper right",
        (0.985, 0.985),
    )

    # Panel (c): fraction of packets that generate informative departures.
    ax = axes[2]
    for c in SERVER_COUNTS:
        ax.plot(
            RHO_CURVE,
            curves["ordering_baseline"][str(c)],
            color=COLORS[c],
            linewidth=1.25,
            linestyle=RELIABLE_STYLE,
            zorder=2,
        )
        ax.plot(
            RHO_CURVE,
            curves["ordering"][str(c)],
            color=COLORS[c],
            linewidth=1.45,
            linestyle="-",
            zorder=3,
        )
        add_mc_marker(
            ax,
            simulations,
            "informative_probability",
            RHO_MC,
            [ordering_parameters(c, float(rho)) for rho in RHO_MC],
            COLORS[c],
            MARKERS[c],
        )
        add_mc_marker(
            ax,
            simulations,
            "informative_probability",
            RHO_MC,
            [reliable_matched_rho_parameters(c, float(rho)) for rho in RHO_MC],
            COLORS[c],
            MARKERS[c],
        )
    ax.set_xlim(0.085, 0.915)
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    # Retain a narrow lower margin so the in-panel legend does not obscure
    # the low-lying reliable c=3 curve.
    ax.set_ylim(0.52, 1.015)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel(r"(c) Traffic intensity $(\rho)$")
    ax.set_ylabel(r"Informative probability $(p_{\mathrm{I}})$")
    format_common_axis(ax)
    compact_legend(
        ax,
        server_handles + [unreliable_handle, reliable_handle, mc_handle],
        "lower left",
        (0.015, 0.005),
    )

    output_pdf = Path(args.output).resolve()
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    output_png = output_pdf.with_suffix(".png")
    fig.savefig(output_pdf, format="pdf", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(output_png, dpi=600, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    return output_pdf, output_png, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, default=8)
    parser.add_argument("--duration", type=float, default=150_000.0)
    parser.add_argument("--warmup", type=float, default=1_000.0)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--seed-base", type=int, default=20_260_830)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--output", default=str(HERE / "outputs" / "fig3_complementary.pdf"))
    args = parser.parse_args()
    if args.replications < 2:
        parser.error("At least two replications are required for a confidence interval")
    if not np.isfinite(args.duration) or not np.isfinite(args.warmup) or args.duration <= 0 or args.warmup < 0:
        parser.error("duration must be positive and warmup nonnegative")
    if args.workers < 1:
        parser.error("workers must be positive")
    last_seed = args.seed_base + 1_000_003*(len(required_simulation_parameters())-1) + 7_919*(args.replications-1)
    if args.seed_base < 0 or last_seed >= 2**64:
        parser.error("All generated seeds must fit in an unsigned 64-bit integer")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    pdf_path, png_path, validation = generate_figure(arguments)
    print(pdf_path)
    print(png_path)
    print(VALIDATION_FILE)
    print(
        "maximum plotted MC relative error: "
        f"{100.0 * validation['monte_carlo']['maximum_relative_error']:.3f}%"
    )
