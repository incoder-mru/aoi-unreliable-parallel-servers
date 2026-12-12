"""Exact finite-matrix AoI evaluation for a repairable common-buffer M/M/c queue.

Model: homogeneous servers; failures also occur while idle; an interrupted
packet is inserted at the literal HEAD of the common waiting queue. All up
idle servers immediately take the head packet. No loss or queue truncation.

Requires Python 3, NumPy and SciPy. Run `python aoi_matrices.py` for checks.
All row stationary vectors use the row-generator convention.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import json
import math

import numpy as np
from scipy.linalg import solve


@dataclass(frozen=True)
class Parameters:
    c: int = 2
    lam: float = 0.8
    mu: float = 1.0
    beta: float = 0.2
    gamma: float = 1.0

    @property
    def rho(self):
        return self.lam / (self.c * self.mu * self.gamma / (self.beta + self.gamma))


def availability(p):
    d = p.c + 1
    H = np.zeros((d, d))
    for u in range(d):
        if u:
            H[u, u-1] = u * p.beta
        if u < p.c:
            H[u, u+1] = (p.c-u) * p.gamma
        H[u, u] = -H[u].sum()
    return H


def qbd(p, tol=2e-14):
    if p.c < 1 or min(p.lam, p.mu, p.gamma) <= 0 or p.beta < 0:
        raise ValueError("Require c>=1, lambda,mu,gamma>0 and beta>=0")
    if p.rho >= 1:
        raise ValueError("Stationary age requires rho<1")
    c, d = p.c, p.c+1
    I = np.eye(d)
    H = availability(p)
    ds = [p.mu*np.diag(np.minimum(n, np.arange(d))) for n in range(c+1)]
    D = ds[c]
    M = p.lam*I + D - H
    R = np.zeros_like(M)
    # Monotone iteration for the minimal nonnegative quadratic solution.
    for k in range(200000):
        Rnew = solve(M.T, (p.lam*I + R@R@D).T).T
        if np.max(np.abs(Rnew-R)) < tol:
            R = Rnew
            break
        R = Rnew
    else:
        raise RuntimeError("R iteration did not converge")
    Rres = np.max(np.abs(p.lam*I+R@(H-p.lam*I-D)+R@R@D))
    if Rres > 2e-10:
        raise ArithmeticError(f"R residual {Rres}")
    V = solve(I-R, I)
    # Aggregate boundary unknowns pi_0,...,pi_{c-1}; tail is geometric.
    A = np.zeros((c*d, c*d))
    norm = np.zeros(c*d)
    for n in range(c):
        sl = slice(n*d,(n+1)*d)
        A[sl, sl] = H-p.lam*I-ds[n]
        norm[sl] = 1
        if n:
            A[sl, slice((n-1)*d,n*d)] = ds[n]
        if n < c-1:
            A[sl, slice((n+1)*d,(n+2)*d)] = p.lam*I
    sl = slice((c-1)*d,c*d)
    A[sl, sl] += R@D
    norm[sl] = V@np.ones(d)
    rhs = np.zeros(c*d)
    At = A.T.copy()
    At[-1] = norm
    rhs[-1] = 1
    piv = solve(At, rhs)
    pi = piv.reshape(c,d)
    env = pi[:-1].sum(axis=0) + pi[-1]@V
    a = p.gamma/(p.beta+p.gamma)
    env_exact = np.array([math.comb(c,u)*a**u*(1-a)**(c-u) for u in range(d)])
    En = sum(n*pi[n].sum() for n in range(c-1))
    En += pi[-1]@((c-1)*V+R@V@V)@np.ones(d)
    throughput = sum(pi[n]@ds[n]@np.ones(d) for n in range(c-1))
    throughput += pi[-1]@ds[c-1]@np.ones(d)+pi[-1]@R@V@D@np.ones(d)
    checks = dict(R_iterations=k+1, R_residual=float(Rres),
                  boundary_residual=float(np.max(np.abs(piv@A))),
                  normalization_error=float(abs(piv@norm-1)),
                  environment_error=float(np.max(np.abs(env-env_exact))),
                  throughput_error=float(abs(throughput-p.lam)),
                  spectral_radius_R=float(max(abs(np.linalg.eigvals(R)))))
    return H, D, R, pi, float(En), checks


def normalize(u, busy, waiting):
    busy = list(busy)
    waiting = list(waiting)
    while waiting and len(busy)<u:
        busy.append(waiting.pop(0))
    return int(u), tuple(sorted(busy)), tuple(waiting)


def boundary_chain(p, tagged=False):
    """Enumerate an exact absorbing chain, not a finite-capacity approximation.

    O=0 old; F/Y=1 fresh/younger; T=2 tagged. Cap at c F/Y packets:
    later ones cannot start before the first retained target-class completion.
    """
    c = p.c
    seeds = []
    for n in range(c):
        for u in range(c+1):
            for r in range(c+1):
                word = [0]*n + ([2] if tagged else []) + [1]*r
                seeds.append(normalize(u, [], word))
    states = list(dict.fromkeys(seeds))
    idx = {s:i for i,s in enumerate(states)}
    todo = deque(states)
    rows = {}
    while todo:
        state = todo.popleft()
        u,b,q = state
        edges = Counter()
        absorb_success = absorb_failure = 0.0
        cnt = Counter(b)

        def add(s, rate):
            if rate <= 0 or s == state:
                return
            edges[s] += rate
            if s not in idx:
                idx[s] = len(states)
                states.append(s)
                todo.append(s)

        if b.count(1)+q.count(1) < c:
            add(normalize(u,b,q+(1,)),p.lam)
        if u<c:
            add(normalize(u+1,b,q),(c-u)*p.gamma)
        if u>len(b):
            add(normalize(u-1,b,q),(u-len(b))*p.beta)
        for x,kx in cnt.items():
            remaining = list(b)
            remaining.remove(x)
            add(normalize(u-1,remaining,(x,)+q),kx*p.beta)
            if x == 0:
                add(normalize(u,remaining,q),kx*p.mu)
            elif tagged and x == 1:
                absorb_failure += kx*p.mu
            else:
                absorb_success += kx*p.mu
        rows[state] = (edges,absorb_success,absorb_failure)
    Q = np.zeros((len(states),len(states)))
    success = np.zeros(len(states))
    for s,(edges,rs,rf) in rows.items():
        i = idx[s]
        for t,rate in edges.items():
            Q[i,idx[t]] += rate
        Q[i,i] = -Q[i].sum()-rs-rf
        success[i] = rs
    selectors = np.array([idx[s] for s in seeds]).reshape(c,(c+1)**2)
    if tagged:
        probs = solve(-Q,success)
        moments = solve(-Q,probs)
        return probs[selectors], moments[selectors], states, Q, success
    means = solve(-Q,np.ones(len(Q)))
    return means[selectors], states, Q, success


def exact(p, direct_check=True):
    H,D,R,pi,En,checks = qbd(p)
    c,d = p.c,p.c+1
    f = d*d
    Lambda = np.zeros((d,d))
    for r in range(c):
        Lambda[r,r] = -p.lam
        Lambda[r,r+1] = p.lam
    B = np.kron(H,np.eye(d))+np.kron(np.eye(d),Lambda)
    Dh = np.kron(D,np.eye(d))
    T = Dh-B
    K = solve(T,Dh)
    L = solve(T,K)
    g = solve(T,np.ones(f))
    e0 = np.zeros((1,d)); e0[0,0] = 1
    E = np.kron(np.eye(d),e0)
    m,statesA,QA,ra = boundary_chain(p)
    probs,h,statesP,QP,rp = boundary_chain(p,True)
    Stein = np.eye(d*f)-np.kron(K.T,R)
    C = solve(Stein,E.reshape(-1,order='F')).reshape(d,f,order='F')
    W = solve(Stein,(R@C@L).reshape(-1,order='F')).reshape(d,f,order='F')
    V = solve(np.eye(d)-R,np.eye(d))
    amean = sum(pi[n]@E@m[n] for n in range(c-1))
    amean += pi[-1]@(C@m[-1]+R@V@C@g)
    pinfo = sum(pi[n]@E@probs[n] for n in range(c-1))+pi[-1]@C@probs[-1]
    hinfo = sum(pi[n]@E@h[n] for n in range(c-1))+pi[-1]@(C@h[-1]+W@probs[-1])
    peak = (hinfo+1/p.lam)/pinfo
    checks.update(K_stochastic_error=float(np.max(abs(K@np.ones(f)-1))),
                  C_Stein_residual=float(np.max(abs(C-E-R@C@K))),
                  W_Stein_residual=float(np.max(abs(W-R@C@L-R@W@K))),
                  boundary_states_A=len(QA),boundary_states_P=len(QP))
    if direct_check:
        # Independent explicit geometric-tail summation of the level recurrences.
        aa = sum(pi[n]@E@m[n] for n in range(c-1))
        pp = sum(pi[n]@E@probs[n] for n in range(c-1))
        hh = sum(pi[n]@E@h[n] for n in range(c-1))
        pin,mn,pn,hn = pi[-1].copy(),m[-1].copy(),probs[-1].copy(),h[-1].copy()
        for j in range(100000):
            aa += pin@E@mn; pp += pin@E@pn; hh += pin@E@hn
            if pin.sum() < 2e-16:
                break
            pin = pin@R
            mn,hn,pn = g+K@mn, K@hn+L@pn, K@pn
        checks['direct_tail_levels'] = j+1
        checks['direct_tail_error'] = float(max(abs(aa-amean),abs(pp-pinfo),abs(hh-hinfo)))
    return dict(c=c,lam=p.lam,mu=p.mu,beta=p.beta,gamma=p.gamma,rho=p.rho,
                average_aoi=float(amean),mean_paoi=float(peak),
                informative_probability=float(pinfo),
                informative_post_age=float(hinfo/pinfo),
                mean_number=En,mean_sojourn=En/p.lam,checks=checks)


def test_limits():
    records=[]
    for lam in [0.15,0.5,0.85]:
        p = Parameters(1,lam,1,0,1)
        r=exact(p)
        aa=1/lam+1+lam**2/(1-lam)
        pp=1/lam+1/(1-lam)
        assert abs(r['average_aoi']-aa)<2e-10,(r,aa)
        assert abs(r['mean_paoi']-pp)<2e-10,(r,pp)
        records.append(r)
    lam,mu=.6,1.7
    r=exact(Parameters(1,lam,mu,0,.9))
    assert abs(r['average_aoi']-(1/lam+1/mu+lam**2/(mu**2*(mu-lam))))<2e-10
    assert abs(r['mean_paoi']-(1/lam+1/(mu-lam)))<2e-10
    records.append(r)
    for beta,gamma,lam in [(0.2,1,0.5),(0.5,0.5,0.2),(0.1,0.2,0.4)]:
        p=Parameters(1,lam,1,beta,gamma)
        r=exact(p)
        delta=beta+gamma
        soj=(delta**2+p.mu*beta)/(delta*(p.mu*gamma-lam*delta))
        assert abs(r['informative_probability']-1)<1e-10
        assert abs(r['mean_sojourn']-soj)<1e-9
        assert abs(r['mean_paoi']-1/lam-soj)<1e-9
        records.append(r)
    for c in [2,3]:
        records.append(exact(Parameters(c,0.8,1,0.2,1)))
        base=exact(Parameters(c,0.8,1,0,1))
        load=base['lam']/base['mu'];rho=load/c
        p0=1/(sum(load**n/math.factorial(n) for n in range(c))+
              load**c/(math.factorial(c)*(1-rho)))
        pwait=p0*load**c/(math.factorial(c)*(1-rho))
        assert abs(base['mean_number']-(load+pwait*rho/(1-rho)))<1e-10
        records.append(base)
        for gamma in [10,100,1000,10000]:
            fast=exact(Parameters(c,0.8,1,0.2,gamma))
            fast['difference_from_reliable_AA']=fast['average_aoi']-base['average_aoi']
            fast['difference_from_reliable_PA']=fast['mean_paoi']-base['mean_paoi']
            records.append(fast)
    base=exact(Parameters(2,.8,1,.2,1))
    scale=3.7
    scaled=exact(Parameters(2,.8*scale,scale,.2*scale,scale))
    for metric in ['average_aoi','mean_paoi','informative_post_age','mean_sojourn']:
        assert abs(base[metric]-scale*scaled[metric])<1e-10
    assert abs(base['informative_probability']-scaled['informative_probability'])<1e-12
    records.append(scaled)
    return records


if __name__=='__main__':
    print(json.dumps(test_limits(),indent=2))
