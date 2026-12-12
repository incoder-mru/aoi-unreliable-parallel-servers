#!/usr/bin/env python3
"""Run an independently replicated stationary M/M/c AoI experiment."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.stats import t

from aoi_matrices import Parameters, exact
from simulation_backend import build_simulator, run_replication, validate_parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c", type=int, default=2, help="Number of parallel servers")
    parser.add_argument("--lambda", dest="lam", type=float, default=.7, help="Poisson arrival rate")
    parser.add_argument("--mu", type=float, default=1., help="Service rate per busy server")
    parser.add_argument("--beta", type=float, default=.3, help="Failure rate per operational server")
    parser.add_argument("--gamma", type=float, default=.7, help="Repair rate per failed server")
    parser.add_argument("--duration", type=float, default=150000., help="Measurement time per run, in simulation time units")
    parser.add_argument("--warmup", type=float, default=1000., help="Discarded initial time, in simulation time units")
    parser.add_argument("--replications", type=int, default=8)
    parser.add_argument("--seed-base", type=int, default=20260829)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-analysis", action="store_true", help="Do not compute exact matrices")
    parser.add_argument("--output", type=Path, default=Path("outputs/single_case.json"))
    args = parser.parse_args()
    if args.replications < 2 or args.workers < 1:
        parser.error("Require at least two replications and one worker")
    last_seed = args.seed_base + 7919*(args.replications-1)
    try:
        validate_parameters(args.c,args.lam,args.mu,args.beta,args.gamma,args.warmup,args.duration,args.seed_base)
        validate_parameters(args.c,args.lam,args.mu,args.beta,args.gamma,args.warmup,args.duration,last_seed)
    except ValueError as exc:
        parser.error(str(exc))
    start = time.perf_counter()
    exe = build_simulator()

    def trial(index):
        seed = args.seed_base + 7919*index
        result = run_replication(args.c,args.lam,args.mu,args.beta,args.gamma,
                                 args.warmup,args.duration,seed,binary=exe)
        return dict(replication=index,seed=seed,**result)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        replications = list(pool.map(trial,range(args.replications)))
    metrics = ("average_aoi","mean_paoi","informative_probability",
               "mean_number","mean_sojourn","mean_available","throughput")
    critical = float(t.ppf(.975,args.replications-1))
    estimates = {}
    for metric in metrics:
        values = np.array([r[metric] for r in replications])
        mean = float(values.mean())
        half = float(critical*values.std(ddof=1)/np.sqrt(args.replications))
        estimates[metric] = dict(estimate=mean,half_width_95=half,
                                 low=mean-half,high=mean+half)
    parameters = Parameters(args.c,args.lam,args.mu,args.beta,args.gamma)
    report = dict(parameters=dict(c=args.c,lam=args.lam,mu=args.mu,beta=args.beta,
                                  gamma=args.gamma,rho=parameters.rho),
                  protocol=dict(replications=args.replications,duration=args.duration,
                                warmup=args.warmup,seed_base=args.seed_base,
                                seed_rule="seed_base + 7919*replication_index",
                                confidence="95% Student-t over independent run estimates",
                                initialization="Empty queue, all servers operational, monitor timestamp 0"),
                  environment=dict(python=sys.version.split()[0],platform=platform.platform()),
                  replications=replications,estimates=estimates)
    if not args.skip_analysis:
        report["analytical"] = exact(parameters)
        for metric in ("average_aoi","mean_paoi","informative_probability"):
            truth = report["analytical"][metric]
            if metric=="informative_probability" and args.c==1:
                truth=1.0
            estimates[metric]["exact"] = truth
            estimates[metric]["relative_discrepancy_percent"] = 100*abs(estimates[metric]["estimate"]-truth)/abs(truth)
            estimates[metric]["ci_contains_exact"] = estimates[metric]["low"] <= truth <= estimates[metric]["high"]
    report["elapsed_seconds"] = time.perf_counter()-start
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:estimates[k] for k in ("average_aoi","mean_paoi","informative_probability")},indent=2))
    print(f"Saved {args.output.resolve()}")


if __name__=="__main__":
    main()
