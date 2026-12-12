#!/usr/bin/env python3
"""Generate the three-panel IEEE-style AoI validation figure.

The analytical curves use the exact matrix expressions in ``aoi_matrices.py``.
Monte Carlo markers are produced by the independent packet-level simulator in
``aoi_simulator.cpp``.  Confidence intervals are Student-t intervals over
independent replication means.

Default model parameters
------------------------
mu = 1, gamma = 0.7
Panels (a)-(b): beta = 0.3, plus beta = 0 reliable baselines.
Panel (c): beta in {0.1, 0.3, 0.7}.

For each curve, lambda is chosen from
    lambda = rho * c * mu * gamma / (beta + gamma),
so every displayed point satisfies rho < 1.  For beta = 0, this reduces to
lambda = rho * c * mu.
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
CACHE_FILE = HERE / "data" / "fig2_mc_results.json"

MU = 1.0
GAMMA = 0.7
BETA_MAIN = 0.3
BETAS_PANEL_C = (0.1, 0.3, 0.7)
BETAS_MC = (0.0,) + BETAS_PANEL_C

# Smooth analytical curves and a sparse set of independent simulation points.
RHO_CURVE = np.linspace(0.10, 0.90, 33)
RHO_MC = np.array([0.10, 0.30, 0.50, 0.70, 0.90])

# Okabe-Ito palette: distinguishable under common forms of color blindness.
COLORS = {1: "#0072B2", 2: "#D55E00", 3: "#009E73"}
MARKERS = {1: "o", 2: "s", 3: "D"}
BETA_STYLES = {0.1: "-", 0.3: "--", 0.7: ":"}
COMMON_Y_LIM = (0.0, 31.0)
COMMON_Y_TICKS = np.arange(0.0, 31.0, 5.0)


def model_parameters(c: int, beta: float, rho: float) -> Parameters:
    """Return stable parameters having the requested normalized load."""
    if not 0.0 < rho < 1.0:
        raise ValueError(f"rho must lie in (0,1); received {rho}")
    availability = GAMMA / (beta + GAMMA)
    lam = rho * c * MU * availability
    p = Parameters(c=c, lam=lam, mu=MU, beta=beta, gamma=GAMMA)
    if not np.isclose(p.rho, rho, rtol=0.0, atol=2e-14):
        raise ArithmeticError("Load parameterization is inconsistent")
    return p


def compile_simulator() -> None:
    """Compile the independent event-driven simulator when needed."""
    build_simulator()


def cache_metadata(args: argparse.Namespace) -> dict:
    return {
        "mu": MU,
        "gamma": GAMMA,
        "betas_mc": list(BETAS_MC),
        "rho_mc": RHO_MC.tolist(),
        "replications": args.replications,
        "duration": args.duration,
        "warmup": args.warmup,
        "seed_base": args.seed_base,
    }


def case_key(c: int, beta: float, rho: float) -> str:
    return f"c={c}|beta={beta:.3f}|rho={rho:.3f}"


def simulate_confidence_intervals(args: argparse.Namespace) -> dict:
    """Run or load the Monte Carlo estimates and 95% confidence intervals."""
    expected_meta = cache_metadata(args)
    output_cache = Path(args.output).resolve().parent / "fig2_mc_results.json"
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
    case_specs = []
    for beta in BETAS_MC:
        for c in (1, 2, 3):
            for rho in RHO_MC:
                case_specs.append((c, beta, float(rho)))

    tasks = []
    for case_index, (c, beta, rho) in enumerate(case_specs):
        p = model_parameters(c, beta, rho)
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

    cases = {}
    critical = float(student_t.ppf(0.975, args.replications - 1))
    for case_index, (c, beta, rho) in enumerate(case_specs):
        trials = sorted(grouped[case_index])
        record = {
            "c": c,
            "beta": beta,
            "rho": rho,
            "lambda": model_parameters(c, beta, rho).lam,
            "replications": [],
        }
        for replication, seed, result in trials:
            record["replications"].append(
                {
                    "replication": replication,
                    "seed": seed,
                    "average_aoi": result["average_aoi"],
                    "mean_paoi": result["mean_paoi"],
                }
            )
        for metric in ("average_aoi", "mean_paoi"):
            values = np.array([x[metric] for x in record["replications"]])
            estimate = float(values.mean())
            half_width = float(
                critical * values.std(ddof=1) / np.sqrt(args.replications)
            )
            record[metric] = {
                "estimate": estimate,
                "half_width_95": half_width,
            }
        cases[case_key(c, beta, rho)] = record

    output_cache.parent.mkdir(parents=True, exist_ok=True)
    output_cache.write_text(
        json.dumps({"metadata": expected_meta, "cases": cases}, indent=2) + "\n"
    )
    return cases


def analytical_curves() -> dict:
    """Evaluate all exact curves required by the three panels."""
    curves = {}
    for beta in (0.0,) + BETAS_PANEL_C:
        for c in (1, 2, 3):
            aaoi = []
            paoi = []
            for rho in RHO_CURVE:
                result = exact(model_parameters(c, beta, float(rho)), direct_check=False)
                aaoi.append(result["average_aoi"])
                paoi.append(result["mean_paoi"])
            curves[(c, beta)] = {
                "average_aoi": np.asarray(aaoi),
                "mean_paoi": np.asarray(paoi),
            }
    return curves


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
            "legend.handlelength": 2.1,
            "legend.handletextpad": 0.45,
            "legend.columnspacing": 0.9,
            "grid.color": "#B0B0B0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.45,
            "grid.alpha": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def add_mc_markers(ax, cases: dict, metric: str, c: int, beta: float) -> None:
    means = []
    half_widths = []
    for rho in RHO_MC:
        item = cases[case_key(c, beta, float(rho))][metric]
        means.append(item["estimate"])
        half_widths.append(item["half_width_95"])
    ax.errorbar(
        RHO_MC,
        means,
        yerr=half_widths,
        linestyle="none",
        marker=MARKERS[c],
        markersize=3.6,
        markerfacecolor="white",
        markeredgecolor=COLORS[c],
        markeredgewidth=0.85,
        ecolor=COLORS[c],
        elinewidth=0.70,
        capsize=1.6,
        capthick=0.70,
        zorder=5,
    )


def format_axis(ax, panel: str, ylabel: str) -> None:
    ax.set_xlim(0.085, 0.915)
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    ax.set_xlabel(rf"({panel}) Traffic intensity $(\rho)$")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major")
    ax.set_axisbelow(True)
    ax.set_ylim(*COMMON_Y_LIM)
    ax.set_yticks(COMMON_Y_TICKS)


def generate_figure(args: argparse.Namespace) -> tuple[Path, Path]:
    configure_style()
    curves = analytical_curves()
    simulations = simulate_confidence_intervals(args)

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.15))
    fig.subplots_adjust(left=0.064, right=0.995, bottom=0.225, top=0.975, wspace=0.30)

    # Panels (a) and (b): unreliable system and its reliable-server baseline.
    for ax, metric, panel, ylabel in (
        (axes[0], "average_aoi", "a", r"AAoI ($\overline{\Delta}$)"),
        (axes[1], "mean_paoi", "b", r"Mean PAoI (${\overline{\Delta}}^{\mathrm{p}}$)"),
    ):
        for c in (1, 2, 3):
            ax.plot(
                RHO_CURVE,
                curves[(c, BETA_MAIN)][metric],
                color=COLORS[c],
                linewidth=1.45,
                linestyle="-",
                zorder=3,
            )
            ax.plot(
                RHO_CURVE,
                curves[(c, 0.0)][metric],
                color=COLORS[c],
                linewidth=1.15,
                linestyle=(0, (4.0, 2.2)),
                zorder=2,
            )
            add_mc_markers(ax, simulations, metric, c, BETA_MAIN)
            add_mc_markers(ax, simulations, metric, c, 0.0)
        format_axis(ax, panel, ylabel)

    reliability_handles = [
        Line2D(
            [0],
            [0],
            color="black",
            linewidth=1.4,
            linestyle="-",
            label="Unreliable",
        ),
        Line2D(
            [0],
            [0],
            color="black",
            linewidth=1.15,
            linestyle=(0, (4.0, 2.2)),
            label="Reliable",
        ),
    ]

    # Panel (c): failure-rate sensitivity at equal normalized load.
    ax = axes[2]
    for beta in BETAS_PANEL_C:
        for c in (1, 2, 3):
            ax.plot(
                RHO_CURVE,
                curves[(c, beta)]["average_aoi"],
                color=COLORS[c],
                linewidth=1.35,
                linestyle=BETA_STYLES[beta],
                zorder=3,
            )
            add_mc_markers(ax, simulations, "average_aoi", c, beta)
    format_axis(ax, "c", r"AAoI ($\overline{\Delta}$)")
    beta_handles = [
        Line2D(
            [0],
            [0],
            color="black",
            linewidth=1.35,
            linestyle=BETA_STYLES[beta],
            label=rf"$\beta={beta:g}$",
        )
        for beta in BETAS_PANEL_C
    ]
    # Repeat the server-count and Monte Carlo legend inside every panel.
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
        for c in (1, 2, 3)
    ]
    mc_handle = Line2D(
        [0],
        [0],
        color="0.2",
        linestyle="none",
        marker="o",
        markersize=3.8,
        markerfacecolor="white",
        label="MC",
    )
    # One compact legend in each panel identifies server count, line style,
    # and the independent Monte Carlo estimates.
    for panel_ax in axes[:2]:
        panel_ax.legend(
            handles=[
                server_handles[0],
                reliability_handles[0],
                server_handles[1],
                reliability_handles[1],
                server_handles[2],
                mc_handle,
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, 0.985),
            ncol=3,
            fontsize=7.0,
            columnspacing=0.70,
            handlelength=1.75,
            frameon=True,
        )
    blank_handle = Line2D(
        [0],
        [0],
        color="none",
        linestyle="none",
        label=" ",
    )
    axes[2].legend(
        handles=[
            server_handles[0],
            beta_handles[0],
            blank_handle,
            server_handles[1],
            beta_handles[1],
            mc_handle,
            server_handles[2],
            beta_handles[2],
            blank_handle,
        ],
        loc="upper left",
        #bbox_to_anchor=(0.012, 0.985, 0.976, 0.0),
        bbox_to_anchor=(0.035, 0.985),
        #mode="expand",
        ncol=3,
        fontsize=7.0,
        columnspacing=0.70,
        handlelength=1.75,
        handletextpad=0.45,
        labelspacing=0.25,
        borderpad=0.22,
        borderaxespad=0.0,
        frameon=True,
    )

    output_pdf = Path(args.output).resolve()
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    output_png = output_pdf.with_suffix(".png")
    fig.savefig(output_pdf, format="pdf", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(output_png, dpi=600, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    return output_pdf, output_png


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, default=8)
    parser.add_argument("--duration", type=float, default=150_000.0)
    parser.add_argument("--warmup", type=float, default=1_000.0)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--seed-base", type=int, default=20_260_829)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--output", default=str(HERE / "outputs" / "fig2_three_panel.pdf"))
    args = parser.parse_args()
    if args.replications < 2:
        parser.error("At least two replications are required for a confidence interval")
    if not np.isfinite(args.duration) or not np.isfinite(args.warmup) or args.duration <= 0 or args.warmup < 0:
        parser.error("duration must be positive and warmup nonnegative")
    if args.workers < 1:
        parser.error("workers must be positive")
    last_seed = args.seed_base + 1_000_003*(len(BETAS_MC)*3*len(RHO_MC)-1) + 7_919*(args.replications-1)
    if args.seed_base < 0 or last_seed >= 2**64:
        parser.error("All generated seeds must fit in an unsigned 64-bit integer")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    pdf_path, png_path = generate_figure(arguments)
    print(pdf_path)
    print(png_path)
