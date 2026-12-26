"""Numerical brackets on optimal posterior risk with optional report suppression."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"
import csv
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parent
K, W = 4, .8
w=(1-W)/(K-1)
D=W**2+(K-1)*w**2
BUDGETS=(.5,1,1.5,2,2.5,3,4,8,10,12,16,24,32)


def eta(e,order):
    """Bayes squared risk for one unit-uniform input. e=0 means no message."""
    e=np.atleast_1d(e)
    x,wt=np.polynomial.legendre.leggauss(order)
    y=(x+1)/2
    z=e[e>0,None]
    a,b=z*y,z*(1-y)
    d,f=np.exp(-a),np.exp(-b)
    density=(-np.expm1(-a)-np.expm1(-b))/2
    mean=y+((1+a)*d-(1+b)*f)/(2*z*density)
    inner=(density*(mean-.5)**2)@(wt/2)
    tails=-np.expm1(-z[:,0])/z[:,0]*(1/z[:,0]-1/np.expm1(z[:,0])-.5)**2
    risk=np.full(e.shape,1/12)
    risk[e>0]-=inner+tails
    assert np.all(risk>0)
    return risk


def dp(risk):
    # F_j(t) = min over d in 0..t of eta(d*h) + F_{j-1}(t-d).
    F=np.zeros((K+1,len(risk)))
    F[1]=risk
    first=np.zeros_like(F,dtype=np.int32)
    first[1]=np.arange(len(risk))
    for j in range(2,K+1):
        for t in range(len(risk)):
            score=risk[:t+1]+F[j-1,t::-1]
            i=score.argmin()
            F[j,t],first[j,t]=score[i],i
    return F,first


def decode(first,j,t):
    entries=[]
    while j:
        i=int(first[j,t])
        entries.append(i)
        t-=i
        j-=1
    assert t==0
    return sorted(entries,reverse=True)


def coefficients(c,s,r):
    p=s*np.exp(c)/(K-s+s*np.exp(c))
    priority_in=p*r+(s-p)*(1-r)/(K-1)
    hi=w*w+(W*W-w*w)*priority_in/s
    lo=w*w+(W*W-w*w)*(1-priority_in)/(K-s)
    return hi,lo


def optimize(F,first,T,h,r):
    initial=D/K*F[K,T]
    best=(initial,0,0,T)
    c_all=np.arange(T+1)*h
    for s in range(1,K):
        a,b=coefficients(c_all,s,r)
        for i in range(1,T+1):
            t=T-i
            risks=a[i]*F[s,:t+1]+b[i]*F[K-s,t::-1]
            j=int(risks.argmin())
            if risks[j]<best[0]-1e-14:
                best=(risks[j],i,s,j)
    value,i,s,j=best
    if s==0:
        digits=decode(first,K,T)
    else:
        digits=decode(first,s,j)+decode(first,K-s,T-i-j)
        assert digits[s-1]>=digits[s]
    assert sum(digits)+i==T
    return value,i*h,s,np.array(digits)*h


def compute(h):
    total=int(round(max(BUDGETS)/h))+K
    values=np.arange(total+1)*h
    er=eta(values,64)
    err=max(abs(er-eta(values,32)))
    assert err<1e-10 and np.all(np.diff(er)<0)
    F,first=dp(er)
    rows=[]
    for r in (1.,.8):
        for B in BUDGETS:
            T=int(round(B/h))
            assert abs(T*h-B)<1e-10
            fixed=D/K*F[K,T]
            fixed_lo=D/K*F[K,T+K-1]
            f_eps=np.array(decode(first,K,T))*h
            val,c,s,eps=optimize(F,first,T,h,r)
            lower=optimize(F,first,T+K,h,r)[0]
            a,b=coefficients(B/4,1,r)
            simple=a*eta(.75*B,64)[0]+(K-1)*b/12
            assert fixed_lo<=fixed+1e-12 and lower<=val+1e-12 and val<=fixed+1e-12
            row=dict(r=r,B=B,step=h,fixed_lower=fixed_lo,fixed_feasible=fixed,
                     **{f"fixed_eps{i+1}":v for i,v in enumerate(f_eps)},
                     adaptive_lower=lower,adaptive_feasible=val,c=c,s=s,
                     **{f"eps{i+1}":v for i,v in enumerate(eps)},
                     quarter_single=simple,equal=D*eta(B/4,64)[0],max_quadrature_change=err)
            rows.append(row)
    return rows


if __name__=="__main__":
    coarse=compute(.01)
    fine=compute(.005)
    for a,b in zip(coarse,fine):
        for col in ("fixed_feasible","adaptive_feasible"):
            assert b[col]<=a[col]+1e-12
    with (OUT/"bounds.csv").open("w",newline="",encoding="utf-8") as out:
        writer=csv.DictWriter(out,fieldnames=list(fine[0]))
        writer.writeheader()
        writer.writerows(fine+coarse)
    print("Verified",len(fine),"configurations at two resolutions")
