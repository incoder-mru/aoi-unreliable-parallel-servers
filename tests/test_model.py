"""Small external benchmarks and boundary checks for the paper's model."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from aoi_matrices import Parameters, exact, qbd
from simulation_backend import validate_parameters


class ModelBenchmarks(unittest.TestCase):
    def test_reliable_mm1_closed_forms(self):
        for lam,mu in ((.15,1),(.5,1),(.85,1),(.6,1.7)):
            with self.subTest(lam=lam,mu=mu):
                out=exact(Parameters(1,lam,mu,0,.9))
                self.assertAlmostEqual(out['average_aoi'],1/lam+1/mu+lam**2/(mu**2*(mu-lam)),places=9)
                self.assertAlmostEqual(out['mean_paoi'],1/lam+1/(mu-lam),places=9)
                self.assertAlmostEqual(out['informative_probability'],1,places=12)

    def test_unreliable_single_server_peak_formula(self):
        for lam,mu,beta,gamma in ((.5,1,.2,1),(.2,1,.5,.5),(.3,1.7,.4,.8)):
            with self.subTest(lam=lam):
                out=exact(Parameters(1,lam,mu,beta,gamma))
                delta=beta+gamma
                truth=1/lam+(delta**2+mu*beta)/(delta*(mu*gamma-lam*delta))
                self.assertAlmostEqual(out['mean_paoi'],truth,places=9)

    def test_positive_rate_boundary_counts(self):
        out=exact(Parameters(2,.7,1,.3,.7))
        self.assertEqual(out['checks']['boundary_states_A'],22)
        self.assertEqual(out['checks']['boundary_states_P'],28)

    def test_reliable_mmc_erlang_c_occupancy(self):
        for c in (2,3):
            p=Parameters(c,.8,1,0,1)
            _,_,_,_,mean_number,_=qbd(p)
            load=p.lam/p.mu;rho=load/c
            p0=1/(sum(load**n/math.factorial(n) for n in range(c))+
                  load**c/(math.factorial(c)*(1-rho)))
            pw=p0*load**c/(math.factorial(c)*(1-rho))
            self.assertAlmostEqual(mean_number,load+pw*rho/(1-rho),places=10)

    def test_time_scaling(self):
        out=exact(Parameters(2,.7,1,.3,.7))
        scale=3.7
        other=exact(Parameters(2,.7*scale,scale,.3*scale,.7*scale))
        for metric in ('average_aoi','mean_paoi','mean_sojourn'):
            self.assertAlmostEqual(out[metric],scale*other[metric],places=10)
        self.assertAlmostEqual(out['informative_probability'],other['informative_probability'],places=12)

    def test_unstable_case_is_rejected(self):
        with self.assertRaises(ValueError):
            exact(Parameters(2,1.4,1,.3,.7))

    def test_cli_parameter_checks(self):
        base=(2,.7,1,.3,.7,1000,150000,1)
        validate_parameters(*base)
        for index,value in ((0,0),(1,float('nan')),(2,0),(3,-1),(4,0),(5,-1),(6,0),(7,-1)):
            args=list(base);args[index]=value
            with self.subTest(index=index),self.assertRaises(ValueError):
                validate_parameters(*args)


if __name__=='__main__':
    unittest.main()
