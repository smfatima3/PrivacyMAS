"""End-to-end paired experiment for a common quadratic decision.

Run with Python 3.10+ from any directory. All results go next to this script.
Simulation RNGs are for reproducible synthetic data only.
"""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import csv
from collections import defaultdict
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import t as student

OUT = Path(__file__).resolve().parent
BUDGETS = (.5, 1, 1.5, 2, 4, 8, 10, 12, 16, 24, 32)
SEEDS, N = 40, 4096
ROOT_SEED = 206196
TCRIT = student.ppf(.975, SEEDS-1)

def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def base(k,W):
    """Fixed-optimal expected squared error times B^2."""
    return 2*k*k*(W**2+(1-W)**2/(k-1))


def residual(c, s, k, W, r):
    """Optimal expected error ratio before paying for H."""
    t = s/k
    w = (1-W)/(k-1)
    lam = (k*r-1)/(k-1)*(W*W-w*w)/(W*W+(k-1)*w*w)
    lo = 1/(1+t*np.expm1(c))
    hi = np.exp(c)*lo
    return (t*np.cbrt(1+lam*(hi-1)) + (1-t)*np.cbrt(1+lam*(lo-1)))**3


def optimize_grid(fun, a, b):
    """Refine all interior grid minima; don't assume unimodality."""
    x = np.linspace(a,b,2001)
    y = fun(x)
    ans = [(float(y[0]),a), (float(y[-1]),b)]
    idx = np.nonzero((y[1:-1]<y[2:]) & (y[1:-1]<=y[:-2]))[0]+1
    for j in idx:
        sol = minimize_scalar(fun, bounds=(x[j-1],x[j+1]),method="bounded",
                              options={"xatol":1e-11})
        assert sol.success
        ans.append((float(sol.fun),float(sol.x)))
    return min(ans)


@lru_cache(None)
def best(k,W,r,B):
    options = [(1.,0.,0)]
    if W == 1/k or r == 1/k:
        return options[0]
    for s in range(1,k):
        ratio,c = optimize_grid(lambda x: residual(x,s,k,W,r)/(1-x/B)**2,
                                0.,B*(1-1e-6))
        if ratio < 1-1e-12:
            options.append((ratio,c,s))
    return min(options)


def boundary(k,W,r):
    if W == 1/k or r == 1/k:
        return np.inf, 0., 0
    options = []
    for s in range(1,k):
        B,c = optimize_grid(lambda x: x/(1-np.sqrt(residual(x,s,k,W,r))),.001,32.)
        options.append((B,c,s))
    return min(options)


def prob_in(c,s,k,r):
    """True probability that the priority belongs to the transmitted subset."""
    p = s*np.exp(c)/(s*np.exp(c)+k-s)
    return r*p+(s-p)*(1-r)/(k-1)


def shares(k,W,r,c,s):
    if s==0:
        return 1/k,1/k
    p = prob_in(c,s,k,r)
    w = (1-W)/(k-1)
    h = np.cbrt(w*w + (W*W-w*w)*p/s)
    l = np.cbrt(w*w + (W*W-w*w)*(1-p)/(k-s))
    z = s*h+(k-s)*l
    return h/z,l/z


def theory(k,W,r,B,c,s,r_design):
    """Risk for arbitrary anticipated reliability against the true reliability."""
    qi,qo = shares(k,W,r_design,c,s)
    p = prob_in(c,s,k,r)
    w = (1-W)/(k-1)
    inside = s*w*w+p*(W*W-w*w)
    outside = (k-s)*w*w+(1-p)*(W*W-w*w)
    return 2*(inside/qi**2+outside/qo**2)/(B-c)**2


def analytic_tables():
    limits,plans,curve=[],[],[]
    for k in (2,4,8,16,32):
        for W in (.8,1.):
            for r in (1.,.8):
                b,c,s=boundary(k,W,r)
                limits.append(dict(k=k,W=W,r=r,B_critical=b,c_at_crossing=c,s=s))
                for B in BUDGETS:
                    opt,c,s = best(k,W,r,B)
                    val = theory(k,W,r,B,c,s,r)
                    fixed = base(k,W)/B**2
                    assert abs(opt-val/fixed)<1e-9
                    plans.append(dict(k=k,W=W,r=r,B=B,c=c,s=s,q_in=shares(k,W,r,c,s)[0],
                                     q_out=shares(k,W,r,c,s)[1],fixed_mse=fixed,
                                     optimal_mse=val,ratio=opt,
                                     quarter_ratio=theory(k,W,r,B,B/4,1,r)/fixed))
                    if k==4 and W==.8:
                        for j in range(0,96):
                            c = j*B/100
                            for s in range(1,k):
                                curve.append(dict(k=k,W=W,r=r,B=B,c=c,fraction=j/100,s=s,
                                            ratio=theory(k,W,r,B,c,s,r)/fixed))
    save("threshold.csv",limits)
    save("plans.csv",plans)
    save("cost_curve.csv",curve)


def posterior(y,eps):
    """E[X | y = X + Lap(1/eps)] for independent uniform X in [0,1]."""
    # Outside [0,1], the normalized posterior is identical to that at the nearest endpoint.
    v = y.clip(0,1)
    a,b = eps*v, eps*(1-v)
    return v + ((1+a)*np.exp(-a) - (1+b)*np.exp(-b))/(eps*(-np.expm1(-a)-np.expm1(-b)))


def sample(k,W,r,seed):
    rng = np.random.default_rng(np.random.SeedSequence([ROOT_SEED, k, seed]))
    x = rng.random((N,k))
    g = rng.integers(0,k,N)
    hits = rng.random(N) < r
    J = (g + (~hits)*rng.integers(1,k,N)) % k
    mask = np.arange(k)[None,:] == J[:,None]
    weights = np.where(mask,W,(1-W)/(k-1))
    score = np.sum(weights*x,axis=1)
    # Ranking over non-G agents allows a uniform subset, with or without G.
    isg = np.arange(k)[None,:] == g[:,None]
    rank = (rng.random((N,k)) + 2*isg).argsort(axis=1).argsort(axis=1)
    return x,weights,score,isg,rank,rng.random((N,1)),rng.laplace(size=(N,k)),rng.laplace(size=N)


def run_case(case,k,W,r,budgets):
    fault = case=="fault"
    all_rows=[]
    for seed in range(SEEDS):
        x,weights,target,isg,rank,u,z,zc = sample(k,W,r,seed)
        truth = target>=.5
        reports = x.copy()
        if fault:
            reports[:,0] = 1-reports[:,0]
        def combine(y):
            return np.sum(weights*y,axis=1)
        for B in budgets:
            def record(name,pred,c,s,r_design,mse_theory=""):
                all_rows.append(dict(case=case,k=k,W=W,r=r,B=B,policy=name,seed=seed,
                                    c=c,s=s,r_design=r_design,
                                    mse=np.mean((pred-target)**2),
                                    accuracy=np.mean((pred>=.5)==truth),theory_mse=mse_theory))
            record("prior",np.full(N,.5),0,0,"")
            record("one",.5+weights[:,0]*(reports[:,0]+z[:,0]/B-.5),0,0,"")
            record("one_post",.5+weights[:,0]*(posterior(reports[:,0]+z[:,0]/B,B)-.5),0,0,"")
            record("central",combine(reports)+zc/B,0,0,"")
            record("pooled",combine(reports),0,0,"")
            pols=[("fixed",0.,0,r),("quarter",B/4,1,r),("adaptive",*best(k,W,r,B)[1:],r)]
            if case=="shift":
                pols.append(("stale",*best(k,W,1.,B)[1:],1.))
            for name,c,s,design in pols:
                if s==0:
                    eps = B/k
                else:
                    include = u < s*np.exp(c)/(k-s+s*np.exp(c))
                    subset = (include & isg) | (rank < s-include.astype(int))
                    assert np.all(subset.sum(axis=1)==s)
                    qi,qo = shares(k,W,design,c,s)
                    eps = (B-c)*np.where(subset,qi,qo)
                    assert np.max(np.abs(eps.sum(axis=1)+c-B))<1e-10
                y = reports+z/eps
                err = theory(k,W,r,B,c,s,design)
                if fault:
                    err += (W*W+(1-W)**2/(k-1))/(3*k)
                record(name,combine(y),c,s,design,err)
                record(name+"_clip",combine(y.clip(0,1)),c,s,design)
                record(name+"_post",combine(posterior(y,eps)),c,s,design)
    return all_rows


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row["case"],row["B"],row["policy"]].append(row)
    summary=[]
    family=[]
    for (case,B,pol),entries in groups.items():
        ref="fixed"
        if pol.endswith("_post"):
            ref="fixed_post"
        if pol.endswith("_clip"):
            ref="fixed_clip"
        baseline = groups[case,B,ref]
        assert len(entries)==SEEDS and all(v["seed"]==w["seed"] for v,w in zip(entries,baseline))
        primary = case=="main" and pol in ("quarter","adaptive")
        row={k:v for k,v in entries[0].items() if k not in ("seed","mse","accuracy")}
        row["ref"]=ref
        for metric in ("mse","accuracy"):
            val=np.array([v[metric] for v in entries])
            diff=val-np.array([v[metric] for v in baseline])
            d,se=diff.mean(),diff.std(ddof=1)/np.sqrt(SEEDS)
            row[metric]=val.mean()
            row[metric+"_se"]=val.std(ddof=1)/np.sqrt(SEEDS)
            row[metric+"_delta"]=d
            row[metric+"_lo"]=d-TCRIT*se
            row[metric+"_hi"]=d+TCRIT*se
            row[metric+"_p"]=row[metric+"_holm"]=""
            if primary:
                p=2*student.sf(abs(d)/se,SEEDS-1) if se else 1.
                assert se or d==0.
                row[metric+"_p"]=p
                family.append((p,row,metric))
        summary.append(row)
    running=0.
    assert len(family)==44
    for index,(p,row,metric) in enumerate(sorted(family,key=lambda v:v[0])):
        running=max(running,min(1,p*(len(family)-index)))
        row[metric+"_holm"]=running
    save("summary.csv",summary)


if __name__=="__main__":
    analytic_tables()
    rows=[]
    for case,k,W,r,budgets in [
        ("main",4,.8,1.,BUDGETS),("shift",4,.8,.8,BUDGETS),
        ("fault",4,.8,1.,(12,16,24,32)),("equal",4,.25,1.,(2,8,12,16,24,32)),
        ("pair",2,.8,1.,(2,8,12,16,24,32)),("eight",8,.8,1.,(2,8,12,16,24,32))]:
        rows.extend(run_case(case,k,W,r,budgets))
    save("seeds.csv",rows)
    summarize(rows)
