"""Independent checks for the four-agent experiment. Run after simulate.py."""
import sys
sys.dont_write_bytecode=True
from simulate import OUT, BUDGETS, posterior, save
import csv
from math import factorial
from itertools import combinations
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import expm, solve_sylvester
from scipy.integrate import quad

K = 4
W = .8
w = (1-W)/(K-1)
weights = np.full(K,w)
weights[0] = W


def subsets(s):
    return np.array([[i in a for i in range(K)] for a in combinations(range(K),s)])


@lru_cache(None)
def margins(order):
    """Quadrature nodes for |sum_i w_i X_i - 1/2| using weighted uniforms."""
    z,b = np.polynomial.legendre.leggauss(order)
    knots,sign=[],[]
    for s in range(K+1):
        for a in subsets(s):
            knots.append(np.sum(weights[a]))
            sign.append((-1)**s)
    knots,sign=np.asarray(knots),np.asarray(sign)
    edges=sorted(set(np.r_[0.,np.abs(knots-.5).round(14)]))
    nodes,probs=[],[]
    for left,right in zip(edges[:-1],edges[1:]):
        m = (right+left)/2 + z*(right-left)/2
        density = np.maximum((.5+m[:,None])-knots,0)**(K-1) @ sign
        density *= 2/(np.prod(weights)*factorial(K-1))
        nodes.extend(m)
        probs.extend(b*(right-left)/2*density)
    assert abs(sum(probs)-1) < 1e-11 and min(probs)>=-1e-11
    return np.asarray(nodes),np.asarray(probs)


def acc_given_scales(scales,order):
    # A Laplace sum is the difference of two iid sums of independent exponentials.
    # T is the transient generator of that sequential sum and alpha its entry law.
    T = -np.diag(1/scales)+np.diag(1/scales[:-1],k=1)
    alpha=np.eye(K)[0]
    one=np.ones(K)
    # R = integral_0^infty exp(Ty) 1 alpha exp(Ty) dy.
    R = solve_sylvester(T,T,-np.outer(one,alpha))
    v = R @ (-T @ one)
    assert abs(alpha@v-.5)<1e-10
    nodes,probs=margins(order)
    flip=np.array([alpha @ expm(T*m) @ v for m in nodes])
    return 1 - probs@flip


def enumerate_case(B,c,s,r,design):
    # Output rows are reported subsets, columns are private G.
    S = subsets(s)
    channel = np.exp(c*S)
    channel /= channel.sum(axis=0,keepdims=True)
    assert np.max(channel.max(axis=1)/channel.min(axis=1)) <= np.exp(c)+1e-10
    def joint(reliability):
        # Rows of the transition are G, columns J.
        transition=np.where(np.eye(K),reliability,(1-reliability)/(K-1))
        return channel @ transition / K
    actual=joint(r)
    planned=joint(design)
    design_weights = np.where(np.eye(K),W,w)
    A = 2*design_weights**2
    second_moments=(planned@A)/planned.sum(axis=1,keepdims=True)
    # Solve on the simplex numerically, without any analytic share formula.
    def objective(q): return (second_moments[0]/q**2).sum()
    def jac(q): return -2*second_moments[0]/q**3
    res=minimize(objective,np.full(K,1/K),jac=jac,method="SLSQP",
        bounds=[(1e-5,1)]*K,constraints={"type":"eq","fun":lambda q:q.sum()-1},
        options={"ftol":1e-13,"maxiter":500})
    assert res.success, res.message
    qin=(res.x[0] if s else 1/K)
    qout=res.x[-1]
    eps=np.where(S,qin,qout)*(B-c)
    assert np.max(abs(c+eps.sum(axis=1)-B))<1e-6
    risk=np.sum((actual@A)/(eps**2))
    # By exchangeability, fix J=0 and condition on its membership in H.
    accuracy=[]
    for order in [12,24]:
        a=0
        for member in np.unique(S[:,0]):
            subset_group=(S[:,0]==member)
            p=actual[subset_group,0].sum()*K
            scales=weights/eps[subset_group][0]
            a+=p*acc_given_scales(scales,order)
        accuracy.append(a)
    return risk,accuracy[-1],abs(accuracy[1]-accuracy[0])


def check_posterior():
    for e in (.01,.125,.5,1.,3.,12.,32.):
        for y in (-1.,0.,.1,.5,.7,1.,1.2):
            def f(x): return np.exp(-e*abs(x-y))
            points=[np.clip(y,0,1)]
            mean=quad(lambda x:x*f(x),0,1,points=points)[0]/quad(f,0,1,points=points)[0]
            assert abs(mean-posterior(np.array([y]),e)[0])<1e-9


if __name__ == "__main__":
    check_posterior()
    checks = []
    with (OUT/"summary.csv").open() as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        if row["case"] not in ("main","shift") or not row["theory_mse"]:
            continue
        B,c,r,d=map(float,[row["B"],row["c"],row["r"],row["r_design"]])
        mse,acc,err=enumerate_case(B,c,int(row["s"]),r,d)
        checks.append(dict(case=row["case"],B=B,policy=row["policy"],direct_mse=mse,
                           relative_mse_discrepancy=abs(mse/float(row["theory_mse"])-1),
                           integrated_accuracy=acc,quadrature_change=err,
                           empirical_accuracy=float(row["accuracy"])))
    for s in (2,3):
        # Non-singleton channels are also checked, despite s=1 in nontrivial main cases.
        enumerate_case(16,2.3,s,.8,1.)
    assert max(r["relative_mse_discrepancy"] for r in checks)<1e-6
    assert max(r["quadrature_change"] for r in checks)<1e-9
    save("checks.csv",checks)
    print("Verified",len(checks),"rows")
    for k in ("relative_mse_discrepancy","quadrature_change"):
        print(k,max(r[k] for r in checks))
