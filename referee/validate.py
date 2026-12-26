"""Fresh numerical checks. No input files, randomness or experiment imports."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
from itertools import combinations
from math import cos, exp, pi, prod, sin, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammainc, roots_legendre


def moments(k, W, r, s, c):
    """Unnormalized conditional squared weights via posterior membership."""
    w = (1-W)/(k-1)
    p = 1/(1+(k-s)*np.exp(-c)/s)
    b = r*p + (1-r)*(s-p)/(k-1)
    slope = (W*W-w*w)*(r-(1-r)/(k-1))*p*(1-p)
    return (w*w+(W*W-w*w)*b/s, w*w+(W*W-w*w)*(1-b)/(k-s),
            slope, b)


def relevance(k, W, r, s, c):
    """Differentiate the two conditional moments directly."""
    h1, h0, slope, _ = moments(k, W, r, s, c)
    root1, root0 = h1**(1/3), h0**(1/3)
    A = s*root1+(k-s)*root0
    h = sqrt(A**3/(k*k*(W*W+(1-W)**2/(k-1))))
    return h, h*slope*(root1**-2-root0**-2)/(2*A), root1/A, root0/A


def crossing(k, W, r, s):
    if W <= 1/k or r <= 1/k:
        return float("inf"), 0
    def derivative(c):
        h, g, _, _ = relevance(k, W, r, s, c)
        return 1-h+c*g
    right = 1
    while derivative(right) < 0:
        right *= 2
    c = brentq(derivative, 1e-3, right)
    return c/(1-relevance(k, W, r, s, c)[0]), c


def design(k, W, r, B):
    first = (1, 0, 0, 1/k, 1/k)
    for s in range(1, k):
        cap, c0 = crossing(k, W, r, s)
        if cap >= B:
            continue
        def stationary(c):
            h, g, _, _ = relevance(k, W, r, s, c)
            return h+(B-c)*g
        c = brentq(stationary, c0, B)
        h, _, q, q0 = relevance(k, W, r, s, c)
        first = min(first, ((h/(1-c/B))**2, c, s, q, q0))
    return first


def sensitivity():
    print("k W r best_s crossing_cost crossing_budget")
    for k, W, r in [(k, .8, 1) for k in (2, 4, 8, 16, 32)] + [
            (4, .8, r) for r in (.95, .9, .8, .6, .4, .25)] + [
            (4, W, 1) for W in (.4, .6, .95)]:
        (B, c), s = min((crossing(k, W, r, s), s) for s in range(1, k))
        print(k, W, r, s if c else "-", f"{c:.7f} {B:.7f}")
        assert B >= 8.766612461355
    print("B r s c high_share low_share MSE_fixed MSE_design")
    for B, r in [(b, 1) for b in (1.5, 10, 12, 16, 24, 32)] + [(16, .8), (24, .8)]:
        ratio, c, s, q1, q0 = design(4, .8, r, B)
        base = 2*16*(.8**2+.2**2/3)/B**2
        print(B, r, s, *(f"{x:.8f}" for x in (c, q1, q0, base, base*ratio)))
    print("B=1.5 quarter ratio", f"{(relevance(4,.8,1,1,.375)[0]/.75)**2:.8f}")
    _, c, s, q1, q0 = design(4, .8, 1, 16)
    hi, lo, _, _ = moments(4, .8, .8, s, c)
    print("B=16 stale forecast true MSE", f"{2*(hi/q1**2+3*lo/q0**2)/(16-c)**2:.8f}")


def subset_enumeration():
    count = 0
    residual = 0.
    # Build Q and the latent priority matrix before conditioning on each h.
    for k in (2, 3, 4, 5, 7):
        W = .8
        squares = ((W-(1-W)/(k-1))*np.eye(k)+(1-W)/(k-1))**2
        for r in (1/k, .8, 1):
            J = r*np.eye(k)+(1-r)*(1-np.eye(k))/(k-1)
            for s in range(1, k):
                sets = list(combinations(range(k), s))
                incidence = np.array([[j in h for j in range(k)] for h in sets])
                for c in (0, .125, 1, 6):
                    Q = np.exp(c*incidence)
                    Q /= Q.sum(0)
                    assert np.max(Q.max(1)/Q.min(1)) <= exp(c)*(1+1e-12)
                    truth = ((Q/Q.sum(1, keepdims=True))@J)@squares
                    hi, lo, _, _ = moments(k, W, r, s, c)
                    residual = max(residual, np.max(np.abs(truth-np.where(incidence, hi, lo))))
                    count += len(sets)
    print("Conditional vectors enumerated", count, "max abs error", f"{residual:.2e}")
    assert residual < 1e-12


def sign_probability(scales):
    """Gil-Pelaez inversion averaged over one dominant uniform component."""
    W, w = .8, .2/3
    def integrand(t):
        x = w*t/2
        # Stabilize 1-sinc(x)^3 at the origin.
        q = sin(x)/x if x else 1
        one_minus_q = (x*x*(1/6-x*x*(1/120-x*x/5040))
                       if abs(x)<.02 else 1-q)
        gap = 2*sin(t*W/4)**2+cos(t*W/2)*one_minus_q*(1+q+q*q)
        transform = 1/prod(1+(t*b)**2 for b in scales)
        return gap*transform/t**2 if t else (W*W+w*w)/8
    value = sum(quad(integrand, l, u, epsabs=2e-13, epsrel=2e-13)[0]
                for l, u in ((0, 4), (4, 24), (24, 100), (100, np.inf)))
    return .5+2*value/(pi*W)


def binary():
    B = 10
    W, w = .8, .2/3
    values = []
    for c in (0, B/4):
        _, _, q, u = relevance(4, W, 1, 1, c)
        _, _, _, b = moments(4, W, 1, 1, c)
        scales1 = [W/q/(B-c)]+[w/u/(B-c)]*3
        scales0 = [w/q/(B-c), W/u/(B-c)]+[w/u/(B-c)]*2
        acc = b*sign_probability(scales1)+(1-b)*sign_probability(scales0)
        mse = 2*(b*sum(t*t for t in scales1)+(1-b)*sum(t*t for t in scales0))
        print("B=10 c", c, f"MSE {mse:.9f} binary {100*acc:.7f}%")
        values.append((acc, mse))
    assert values[1][0] > values[0][0] and values[1][1] > values[0][1]


def variance_reduction(costs, nodes=80):
    """Average conditional second central moments, integrating from each side.

    I_j(L) = integral from 0 to L of u^j exp(-e u) du.
    """
    roots, weights = roots_legendre(nodes)
    e = costs[1:, None]
    y = (roots[None, :]+1)/2
    def sides(length):
        return (gammainc(1, e*length)/e, gammainc(2, e*length)/e**2,
                2*gammainc(3, e*length)/e**3)
    l0, l1, l2 = sides(y)
    r0, r1, r2 = sides(1-y)
    interior = (e/2*(l2+r2-(r1-l1)**2/(l0+r0)))@(weights/2)
    t0, t1, t2 = sides(1)
    tail = (t2-t1*t1/t0).ravel()
    return np.r_[0., 1/12-interior-tail]


def posterior_grid():
    h = .005
    W, k = .8, 4
    coeff = (W**2+(1-W)**2/(k-1))
    costs = h*np.arange(1605)
    gain = variance_reduction(costs)
    diff = np.max(np.abs(gain-variance_reduction(costs, 48)))
    print("Uniform-prior gains, maximum 48/80 discrepancy", f"{diff:.2e}")
    assert (np.diff(gain) >= 0).all()
    # Max-plus convolutions compute the largest reduction at each group cost.
    def conv(x, y):
        return np.array([np.max(x[:i+1]+y[i::-1]) for i in range(len(costs))])
    g2 = conv(gain, gain)
    groups = [None, gain, g2, conv(g2, gain), conv(g2, g2)]
    def fixed(t):
        return coeff*(1/12-groups[k][t]/k)
    def routed(t, r):
        best = (fixed(t), 0, 0, 0)
        for s in range(1, k):
            hi, lo, _, _ = moments(k, W, r, s, costs[:t+1])
            a, b = groups[s], groups[k-s]
            for i in range(1, t):
                reduction = hi[i]*a[:t-i+1]+lo[i]*b[t-i::-1]
                j = int(np.argmax(reduction))
                best = min(best, (coeff/12-reduction[j], i*h, s, j*h))
        return best
    print("B r fixed_lo fixed_hi routed_lo routed_hi c s inside_spend")
    for B, r in ((2, 1), (4, 1), (4, .8), (8, 1), (8, .8)):
        t = round(B/h)
        value, c, s, d = routed(t, r)
        result = fixed(t+3), fixed(t), routed(t+4, r)[0], value
        print(B, r, *(f"{v:.9f}" for v in result), f"{c:.3f}", s, f"{d:.3f}")
        if B >= 4:
            assert value < fixed(t+3)


def categorical():
    # Recompute the answer-aware upper bound by enumerating the two channels.
    def response(n, c):
        return (np.ones((n,n))+(exp(c)-1)*np.eye(n))/(exp(c)+n-1)
    for name, count, any_correct in (("PubMedQA",119,32), ("PhraseBank",75,37)):
        values = []
        for B in (1.5, 4, 8):
            Q = response(4, B/4)[0]
            T = response(3, 3*B/4)[:, 0]
            # Nominate a correct reader when available, others exchangeable.
            matches = np.r_[any_correct, np.full(3, (count-any_correct)/3)]/48
            values.append(100*(Q@(matches*T[0]+(1-matches)*T[1])))
        print(name, "oracle sample ceilings", *(f"{v:.5f}%" for v in values))


if __name__ == "__main__":
    subset_enumeration()
    sensitivity()
    binary()
    posterior_grid()
    categorical()
