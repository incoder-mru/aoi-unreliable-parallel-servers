#!/usr/bin/env python3
"""Validate exact formulas, reference statistics, paper claims and optional MC replays."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
from scipy.stats import t

from aoi_matrices import Parameters, exact, test_limits
import generate_fig2 as f2
import generate_fig3 as f3
from simulation_backend import build_simulator, run_replication

ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parameters(case,cache,figure):
    return Parameters(case['c'],case['lambda'],case.get('mu',cache['metadata'].get('mu',1.)),
                      case['beta'],case.get('gamma',cache['metadata'].get('gamma',.7)))


@lru_cache(None)
def analytical(p):
    return exact(p,direct_check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',action='store_true',help='Rerun all 992 reference runs; requires a compiler')
    parser.add_argument('--compare-recomputed',type=Path,help='Compare fresh fig2/fig3 cache files in this folder with reference data')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/validation_report.json')
    args=parser.parse_args()
    if args.workers<1:parser.error('workers must be positive')
    started=time.perf_counter()
    caches={'fig2':read(ROOT/'data/fig2_mc_results.json'),'fig3':read(ROOT/'data/fig3_mc_results.json')}
    comparisons=[];max_ci_error=0.;max_residuals={}
    for figure,cache in caches.items():
        for key,case in cache['cases'].items():
            p=parameters(case,cache,figure)
            truth=analytical(p)
            for name,value in truth['checks'].items():
                if 'error' in name or 'residual' in name:
                    max_residuals[name]=max(max_residuals.get(name,0.),abs(value))
            for metric in ('average_aoi','mean_paoi','informative_probability'):
                if metric not in case:continue
                values=np.array([r[metric] for r in case['replications']])
                mean=float(values.mean());half=float(t.ppf(.975,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)))
                max_ci_error=max(max_ci_error,abs(mean-case[metric]['estimate']),abs(half-case[metric]['half_width_95']))
                value=1. if p.c==1 and metric=='informative_probability' else truth[metric]
                comparisons.append(dict(figure=figure,case=key,metric=metric,exact=value,
                                        estimate=mean,half_width_95=half,
                                        relative_discrepancy_percent=100*abs(mean-value)/abs(value),
                                        ci_contains_exact=bool(abs(mean-value)<=half)))
    if max_ci_error>1e-12:raise AssertionError(f'Reference summary/CI error {max_ci_error}')
    by_case={(r['figure'],r['case'],r['metric']):r for r in comparisons}
    plotted={'fig2':[],'fig3':[]}
    for c in (1,2,3):
        for rho in f2.RHO_MC:
            for beta in (.3,0.):
                for metric in ('average_aoi','mean_paoi'):
                    plotted['fig2'].append(by_case['fig2',f2.case_key(c,beta,float(rho)),metric])
            for beta in f2.BETAS_PANEL_C:
                plotted['fig2'].append(by_case['fig2',f2.case_key(c,beta,float(rho)),'average_aoi'])
    def add3(p,metric):plotted['fig3'].append(by_case['fig3',f3.case_key(p),metric])
    for c in (1,2,3):
        for delta in f3.DELTA_MC:add3(f3.switching_parameters(c,float(delta)),'average_aoi')
        add3(f3.reliable_matched_rho_parameters(c,.5),'average_aoi')
    for c in f3.REDUNDANCY_COUNTS:
        for availability in f3.AVAILABILITIES:add3(f3.redundancy_parameters(c,availability),'average_aoi')
        add3(f3.reliable_fixed_lambda_parameters(c),'average_aoi')
    for c in (1,2,3):
        for rho in f3.RHO_MC:
            add3(f3.ordering_parameters(c,float(rho)),'informative_probability')
            add3(f3.reliable_matched_rho_parameters(c,float(rho)),'informative_probability')
    claims=[]
    def claim(label,expected,value,decimals):
        valid=round(float(value),decimals)==expected
        claims.append(dict(claim=label,reported=expected,recomputed=float(value),matches=valid))
        if not valid:raise AssertionError(f'{label}: {value} does not round to {expected}')
    def gain(before,after):return 100*(before-after)/before
    two=analytical(f2.model_parameters(2,.3,.5));three=analytical(f2.model_parameters(3,.3,.5))
    claim('AAoI gain c=2 to 3 (%)',30.5,gain(two['average_aoi'],three['average_aoi']),1)
    claim('PAoI gain c=2 to 3 (%)',29.4,gain(two['mean_paoi'],three['mean_paoi']),1)
    for c,aa,pa in ((2,51.8,49.9),(3,44.2,42.5)):
        bad=analytical(f2.model_parameters(c,.3,.5));base=analytical(f2.model_parameters(c,0,.5))
        for metric,target in (('average_aoi',aa),('mean_paoi',pa)):
            claim(f'{metric} unreliable penalty c={c} (%)',target,-gain(base[metric],bad[metric]),1)
    for c,target in ((1,92),(2,82),(3,73)):
        before=analytical(f2.model_parameters(c,.1,.5))['average_aoi'];after=analytical(f2.model_parameters(c,.7,.5))['average_aoi']
        claim(f'AAoI beta=.1 to .7 penalty c={c} (%)',target,-gain(before,after),0)
    for c,target in ((1,62.1),(2,47.1),(3,36.4)):
        before=analytical(f3.switching_parameters(c,.1))['average_aoi'];after=analytical(f3.switching_parameters(c,10))['average_aoi']
        claim(f'AAoI switching gain c={c} (%)',target,gain(before,after),1)
    for availability,first,later in ((.5,46.1,16.9),(.9,10.7,1.2)):
        values=[analytical(f3.redundancy_parameters(c,availability))['average_aoi'] for c in (1,2,6)]
        claim(f'AAoI redundancy gain 1 to 2 a={availability} (%)',first,gain(values[0],values[1]),1)
        claim(f'AAoI redundancy gain 2 to 6 a={availability} (%)',later,gain(values[1],values[2]),1)
    for c,bad,base in ((2,.785,.755),(3,.680,.636)):
        claim(f'Unreliable p_I c={c} rho=.9',bad,analytical(f3.ordering_parameters(c,.9))['informative_probability'],3)
        claim(f'Reliable p_I c={c} rho=.9',base,analytical(f3.reliable_matched_rho_parameters(c,.9))['informative_probability'],3)
    maximum2=max(plotted['fig2'],key=lambda r:r['relative_discrepancy_percent'])
    claim('Figure 2 maximum plotted discrepancy (%)',3.51,maximum2['relative_discrepancy_percent'],2)
    limits=test_limits()
    if (two['checks']['boundary_states_A'],two['checks']['boundary_states_P'])!=(22,28):
        raise AssertionError('Incorrect c=2 boundary counts')
    spec=importlib.util.spec_from_file_location('independent_exact',ROOT/'tests/independent_exact.py')
    independent=importlib.util.module_from_spec(spec);spec.loader.exec_module(independent)
    selected=[f2.model_parameters(c,b,r) for c in (1,2,3) for b,r in ((0,.5),(.3,.5),(.7,.9))]
    selected += [f3.switching_parameters(c,d) for c in (1,2,3) for d in (.1,10)]
    selected += [f3.redundancy_parameters(c,a) for c in (4,5,6) for a in (.5,.9)]
    independent_error=0.
    for p in selected:
        truth=analytical(p);other=independent.exact(p.c,p.lam,p.beta,p.gamma,mu=p.mu,peak=p.c<=3)
        errors=[abs(truth['average_aoi']-other['AAoI'])]
        if p.c<=3:errors += [abs(truth['mean_paoi']-other['PAoI']),abs(truth['informative_probability']-other['pI'])]
        independent_error=max(independent_error,max(errors))
    if independent_error>1e-8:raise AssertionError(f'Independent implementation discrepancy {independent_error}')
    summary=dict(status='passed',reference_cases=sum(len(x['cases']) for x in caches.values()),
                 reference_replications=sum(len(c['replications']) for x in caches.values() for c in x['cases'].values()),
                 maximum_recomputed_mean_or_ci_difference=max_ci_error,
                 maximum_matrix_and_tail_errors=max_residuals,
                 limiting_case_evaluations=len(limits),boundary_states_c2=dict(AAoI=22,PAoI=28),
                 independent_exact_checks=dict(cases=len(selected),maximum_difference=independent_error),
                 numerical_claims=claims,
                 plots={name:dict(plotted_comparisons=len(rows),ci_contains_exact=sum(r['ci_contains_exact'] for r in rows),
                                  maximum_discrepancy=max(rows,key=lambda r:r['relative_discrepancy_percent'])) for name,rows in plotted.items()})
    if args.compare_recomputed:
        errors=[];runs=0
        for figure,cache in caches.items():
            fresh=read(args.compare_recomputed/(figure+'_mc_results.json'))
            if fresh['metadata']!=cache['metadata']:raise AssertionError(f'{figure} protocol metadata differ')
            for key,case in cache['cases'].items():
                for ref,current in zip(case['replications'],fresh['cases'][key]['replications'],strict=True):
                    if ref['seed']!=current['seed']:raise AssertionError('Replication seed mismatch')
                    errors += [abs(ref[k]-current[k]) for k in ref if k not in ('seed','replication')]
                    runs+=1
        difference=max(errors)
        summary['fresh_figure_simulations']=dict(runs=runs,maximum_absolute_difference=difference,all_reference_values_reproduced=difference<=1e-10)
        if difference>1e-10:raise AssertionError('Fresh figure runs do not reproduce reference values in this environment')
    if args.replay:
        exe=build_simulator();tasks=[]
        for figure,cache in caches.items():
            for key,case in cache['cases'].items():
                p=parameters(case,cache,figure)
                tasks.extend((figure,key,p,cache['metadata'],r) for r in case['replications'])
        def trial(task):
            figure,key,p,meta,rep=task
            out=run_replication(p.c,p.lam,p.mu,p.beta,p.gamma,meta['warmup'],meta['duration'],rep['seed'],binary=exe)
            error=max(abs(rep[k]-out[k]) for k in rep if k in out)
            return dict(figure=figure,case=key,seed=rep['seed'],maximum_absolute_difference=error)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:records=list(pool.map(trial,tasks))
        difference=max(r['maximum_absolute_difference'] for r in records)
        summary['simulation_replay']=dict(runs=len(records),maximum_absolute_difference=difference,
                                          all_reference_values_reproduced=difference<=1e-10,replications=records)
        # Cross-toolchain random-distribution implementations need not be bitwise identical.
    summary['environment']=dict(python=sys.version.split()[0],platform=platform.platform(),numpy=np.__version__)
    summary['elapsed_seconds']=time.perf_counter()-started
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    csv_path=args.output.with_name('mc_comparisons.csv')
    with csv_path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('numerical_claims','simulation_replay')},indent=2))
    if args.replay:print('Replay maximum difference:',summary['simulation_replay']['maximum_absolute_difference'])
    print(f'Saved {args.output.resolve()}')


if __name__=='__main__':
    main()
