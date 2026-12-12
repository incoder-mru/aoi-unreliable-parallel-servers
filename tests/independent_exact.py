"""Independent diagnostic implementation of the equations in the uploaded paper.

This is not the author's simulation source. It retains the infinite QBD tail.
"""
from collections import deque
from functools import lru_cache
import argparse
import json
import random
import time

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import spsolve
from scipy.stats import t as student_t


def dispatch(u, busy, waiting):
    busy, waiting = list(busy), deque(waiting)
    while waiting and len(busy) < u:
        busy.append(waiting.popleft())
    return (u, tuple(sorted(busy)), tuple(waiting))


def events(s, c, peak):
    u, busy, waiting = s
    fresh = 2 if peak else 1
    r = busy.count(fresh) + waiting.count(fresh)
    if r < c:
        yield dispatch(u, busy, waiting + (fresh,)), 0, 1
    if u < c:
        yield dispatch(u + 1, busy, waiting), 3, c - u
    for j, kind in enumerate(busy):
        rest = busy[:j] + busy[j + 1:]
        if kind == 0:
            yield dispatch(u, rest, waiting), 1, 1
        else:
            yield ("success" if not peak or kind == 1 else "failure"), 1, 1
        yield dispatch(u - 1, rest, (kind,) + waiting), 2, 1
    if u > len(busy):
        yield dispatch(u - 1, busy, waiting), 2, u - len(busy)


@lru_cache(None)
def structure(c, peak):
    seeds = {}
    for n in range(c):
        for u in range(c + 1):
            for r in range(c + 1):
                waiting = (0,) * n + ((1,) + (2,) * r if peak else (1,) * r)
                seeds[n, u, r] = dispatch(u, (), waiting)
    states = list(dict.fromkeys(seeds.values()))
    indices = {s: j for j, s in enumerate(states)}
    adjacency = []
    j = 0
    while j < len(states):
        edges = list(events(states[j], c, peak))
        for dest, rate_type, factor in edges:
            if not isinstance(dest, str) and dest not in indices:
                indices[dest] = len(states)
                states.append(dest)
        adjacency.append(edges)
        j += 1
    selection = np.array([indices[seeds[n, u, r]] for n in range(c)
                          for u in range(c + 1) for r in range(c + 1)])
    return states, indices, adjacency, selection


def boundary(c, lam, mu, beta, gamma, peak):
    states, indices, adjacency, selection = structure(c, peak)
    rates = (lam, mu, beta, gamma)
    rows, cols, vals = [], [], []
    success = np.zeros(len(states))
    absorption = np.zeros(len(states))
    for i, edges in enumerate(adjacency):
        total = 0.
        for dest, kind, factor in edges:
            rate = rates[kind] * factor
            if isinstance(dest, str):
                total += rate
                absorption[i] += rate
                if dest == "success":
                    success[i] += rate
            else:
                j = indices[dest]
                if i != j:
                    rows.append(i)
                    cols.append(j)
                    vals.append(rate)
                    total += rate
        rows.append(i)
        cols.append(i)
        vals.append(-total)
    S = sparse.csc_matrix((vals, (rows, cols)), shape=(len(states), len(states)))
    q = -S
    generator_error = np.max(np.abs(S @ np.ones(len(states)) + absorption))
    if peak:
        p = spsolve(q, success)
        h = spsolve(q, p)
        error = max(np.max(np.abs(q @ p - success)), np.max(np.abs(q @ h - p)))
        result = (p[selection].reshape(c, -1), h[selection].reshape(c, -1))
    else:
        m = spsolve(q, np.ones(len(states)))
        error = np.max(np.abs(q @ m - 1))
        result = (m[selection].reshape(c, -1),)
    return result, (len(states), float(error), float(generator_error))


def stationary(c, lam, mu, beta, gamma):
    d = c + 1
    H = np.zeros((d, d))
    for u in range(d):
        if u:
            H[u, u - 1] = u * beta
        if u < c:
            H[u, u + 1] = (c - u) * gamma
        H[u, u] = -H[u].sum()
    Ds = [np.diag(mu * np.minimum(n, np.arange(d))) for n in range(c + 1)]
    D = Ds[c]
    A = H - lam * np.eye(d) - D
    R = np.zeros((d, d))
    for it in range(100000):
        nxt = -lam * linalg.solve(A + R @ D, np.eye(d))
        if np.max(np.abs(nxt - R)) < 2e-14:
            R = nxt
            break
        R = nxt
    else:
        raise RuntimeError("R iteration failed")
    b = c - 1
    M = np.zeros((c * d, c * d))
    for n in range(c):
        sl = slice(n * d, (n + 1) * d)
        M[sl, sl] = H - lam * np.eye(d) - Ds[n]
        if n:
            M[sl, slice((n - 1) * d, n * d)] = Ds[n]
        if n < b:
            M[sl, slice((n + 1) * d, (n + 2) * d)] = lam * np.eye(d)
        else:
            M[sl, sl] += R @ D
    tail_sum = linalg.solve(np.eye(d) - R, np.eye(d))
    norm = np.ones(c * d)
    norm[-d:] = tail_sum @ np.ones(d)
    system = M.T.copy()
    system[-1] = norm
    rhs = np.zeros(c * d)
    rhs[-1] = 1.
    pi = linalg.solve(system, rhs).reshape(c, d)
    a = gamma / (beta + gamma)
    from math import comb
    marginal = pi[:-1].sum(axis=0) + pi[-1] @ tail_sum
    expected = np.array([comb(c, u) * a ** u * (1-a) ** (c-u) for u in range(d)])
    errors = {
        "R": float(np.max(np.abs(lam * np.eye(d) + R @ A + R @ R @ D))),
        "stationary": float(np.max(np.abs(pi.ravel() @ M))),
        "availability": float(np.max(np.abs(marginal - expected))),
        "normalization": float(abs(pi.ravel() @ norm - 1.)),
    }
    return H, D, R, pi, tail_sum, errors


def exact(c, lam, beta, gamma, mu=1., peak=True):
    assert 0 < lam < c * mu * gamma / (beta + gamma)
    H, D, R, pi, tail_sum, errors = stationary(c, lam, mu, beta, gamma)
    d = c + 1
    Lambda = np.zeros((d, d))
    for r in range(c):
        Lambda[r, r] = -lam
        Lambda[r, r + 1] = lam
    Dh = np.kron(D, np.eye(d))
    T = Dh - np.kron(H, np.eye(d)) - np.kron(np.eye(d), Lambda)
    K = linalg.solve(T, Dh)
    L = linalg.solve(T, K)
    g = linalg.solve(T, np.ones(d*d))
    E = np.kron(np.eye(d), np.eye(d)[0:1])
    sylvester = np.eye(d*d*d) - np.kron(K.T, R)
    C = linalg.solve(sylvester, E.ravel(order="F")).reshape(d, d*d, order="F")
    W = linalg.solve(sylvester, (R @ C @ L).ravel(order="F")).reshape(d, d*d, order="F")
    (m,), diag_A = boundary(c, lam, mu, beta, gamma, False)
    AA = sum(pi[n] @ E @ m[n] for n in range(c-1))
    AA += pi[-1] @ C @ m[-1] + pi[-1] @ R @ tail_sum @ C @ g
    errors.update({"K_stochastic":float(np.max(np.abs(K @ np.ones(d*d)-1))),
                   "C":float(np.max(np.abs(C-E-R @ C @ K))),
                   "W":float(np.max(np.abs(W-R @ C @ L-R @ W @ K))),
                   "boundary_A":diag_A})
    out = {"c":c, "lambda":lam, "beta":beta, "gamma":gamma, "AAoI":float(AA)}
    if peak:
        (p, h), diag_P = boundary(c, lam, mu, beta, gamma, True)
        pI = sum(pi[n] @ E @ p[n] for n in range(c-1)) + pi[-1] @ C @ p[-1]
        hI = sum(pi[n] @ E @ h[n] for n in range(c-1)) + pi[-1] @ (C @ h[-1] + W @ p[-1])
        out.update(PAoI=float((hI+1/lam)/pI), pI=float(pI), hI=float(hI))
        errors["boundary_P"] = diag_P
    out["errors"] = errors
    return out


def mc(c, lam, beta, gamma, mu=1., duration=150000., warm=1000., seed=0):
    rng = random.Random(seed)
    up = [rng.random() < gamma/(gamma+beta) for _ in range(c)]
    busy = [None] * c
    waiting = deque()
    now = 0.
    latest = 0.
    area = peaks = npeak = ndepart = 0.
    end = duration + warm
    while now < end:
        avail = [j for j in range(c) if up[j]]
        broken = [j for j in range(c) if not up[j]]
        serving = [j for j in avail if busy[j] is not None]
        completion = len(serving) * mu
        failure = len(avail) * beta
        repair = len(broken) * gamma
        total = lam + completion + failure + repair
        event_time = now + rng.expovariate(total)
        right = min(event_time, end)
        left = max(now, warm)
        if right > left:
            dt = right - left
            area += (left-latest)*dt + dt*dt/2
        if event_time >= end:
            break
        now = event_time
        choice = rng.random() * total
        if choice < lam:
            waiting.append(now)
        elif choice < lam + completion:
            j = serving[rng.randrange(len(serving))]
            generation = busy[j]
            busy[j] = None
            if now >= warm:
                ndepart += 1
            if generation > latest:
                if now >= warm:
                    peaks += now - latest
                    npeak += 1
                latest = generation
        elif choice < lam + completion + failure:
            j = avail[rng.randrange(len(avail))]
            up[j] = False
            if busy[j] is not None:
                waiting.appendleft(busy[j])
                busy[j] = None
        else:
            j = broken[rng.randrange(len(broken))]
            up[j] = True
        for j in range(c):
            if up[j] and busy[j] is None and waiting:
                busy[j] = waiting.popleft()
    return np.array([area / duration, peaks / npeak, npeak / ndepart])


def run_exact_checks():
    maximum = 0.
    for beta in (0., .1, .3, .7):
        for rho in (.1, .5, .9):
            lam = rho * .7 / (beta + .7)
            x = exact(1, lam, beta, .7)
            delta = beta + .7
            expected = 1/lam + (delta*delta + beta)/(delta*(.7-lam*delta))
            maximum = max(maximum, abs(x["PAoI"]-expected))
            assert abs(x["pI"] - 1) < 1e-10
            assert abs(x["PAoI"] - expected) < 2e-8
            if beta == 0:
                expected_A = 1/lam + 1 + lam*lam/(1-lam)
                assert abs(x["AAoI"] - expected_A) < 2e-8
    print("single-server limiting-case max absolute error", maximum, flush=True)
    for c in (2, 3):
        print("boundary states", c, len(structure(c, False)[0]), len(structure(c, True)[0]), flush=True)
    mid = [exact(c, .5*c*.7, .3, .7) for c in (2, 3)]
    print("mid-load exact", json.dumps(mid), flush=True)
    print("c2 to c3 percent reductions", {k:100*(1-mid[1][k]/mid[0][k]) for k in ("AAoI", "PAoI")}, flush=True)
    for c in (1, 2, 3):
        unrel = exact(c, .5*c*.7, .3, .7)
        rel = exact(c, .5*c, 0., .7)
        penalty = {k:100*(unrel[k]/rel[k]-1) for k in ("AAoI", "PAoI")}
        low = exact(c, .5*c*.7/(.1+.7), .1, .7)
        high = exact(c, .5*c*.7/(.7+.7), .7, .7)
        fast = exact(c, .5*c*.7, .3*10, .7*10)
        slow = exact(c, .5*c*.7, .3*.1, .7*.1)
        high_unrel = exact(c, .9*c*.7, .3, .7)
        high_rel = exact(c, .9*c, 0., .7)
        print("effects", c, "reliability_penalty", penalty,
              "beta_0.1_to_0.7_AA_increase", 100*(high["AAoI"]/low["AAoI"]-1),
              "delta_0.1_to_10_AA_decrease", 100*(1-fast["AAoI"]/slow["AAoI"]),
              "high_load_pI", high_unrel["pI"], high_rel["pI"], flush=True)
    for a in (.5, .9):
        y = [exact(c, .3, 1-a, a, peak=False)["AAoI"] for c in (1, 2, 6)]
        print("server-count results", a, y, "reductions", 100*(1-y[1]/y[0]), 100*(1-y[2]/y[1]),
              "c6_A_states",len(structure(6, False)[0]),flush=True)


def run_mc_checks():
    cases = [(1, .35, .3, .7), (2, .7, .3, .7), (3, 1.89, .3, .7), (2, .7, .03, .07)]
    for j, (c, lam, beta, gamma) in enumerate(cases):
        start = time.monotonic()
        x = exact(c, lam, beta, gamma)
        values = np.array([mc(c, lam, beta, gamma, seed=7019+j*101+r) for r in range(8)])
        mean = values.mean(axis=0)
        ci = student_t.ppf(.975, 7)*values.std(axis=0, ddof=1)/np.sqrt(8)
        analytical = np.array([x["AAoI"], x["PAoI"], x["pI"]])
        print("MC", json.dumps({"parameters":[c,lam,beta,gamma],"exact":analytical.tolist(),
                               "MC_mean":mean.tolist(),"CI_halfwidth":ci.tolist(),
                               "relative_error_percent":(100*(mean/analytical-1)).tolist(),
                               "seconds":time.monotonic()-start}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mc", action="store_true")
    args = parser.parse_args()
    if args.mc:
        run_mc_checks()
    else:
        run_exact_checks()
