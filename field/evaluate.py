"""Evaluate station policies exactly on public sufficient statistics.

All risks integrate over randomized response; no simulated site observations.
Run with Python 3.11+ and NumPy, no downloads needed. See README.md.
"""
from pathlib import Path
from itertools import product
from hashlib import sha256
import os
import csv

for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var] = '1'
import numpy as np

ROOT = Path(__file__).resolve().parent
PANEL = 'eafe2fdf13f0c989e04528bbb8d52216852676b04d9f9a0bfd3f387b733acf4c'
BUDGETS = (.5,1,1.5,2,4,8,16)
PRIORITIES = (.25,.8)
MONTHS = [str(m) for m in np.arange('2013-03','2017-03',dtype='datetime64[M]')]
X = ((np.arange(16)[:,None] >> np.arange(4)) & 1).astype(float)
DELTA = X[:,None,:]!=X[None,:,:]
# Index zero is silence. The next 15 report subsets use uniform shares, in bit-mask order.
SPLITS = [tuple(x/max(1,x.sum())) for x in X]
for p in product(range(9),repeat=4):
    if sum(p)==8 and tuple(v/8 for v in p) not in SPLITS:
        SPLITS.append(tuple(v/8 for v in p))
SPLITS = np.asarray(SPLITS)
assert SPLITS.shape == (170,4)
ACTIVE = np.sum(SPLITS>0,axis=1)
ALL = np.arange(len(SPLITS))
SINGLE = [1,2,4,8]


def data():
    p=ROOT/'panel.csv'
    raw=p.read_bytes().replace(b'\r\n',b'\n')
    assert sha256(raw).hexdigest()==PANEL
    n={a:np.zeros((48,4,4,16)) for a in 'ABC'}
    for row in csv.DictReader(raw.decode().splitlines()):
        m=MONTHS.index(row['month'])
        j,g,x=[int(row[k]) for k in ['priority','forecast','flags']]
        n[row['group']][m,j,g,x]+=int(row['count'])
    assert sum(x.sum() for x in n.values())==48751
    return n


def response(b):
    # e=0 is a fair, data-independent dummy bit. Marginalizing it is equivalent to silence.
    eps=b*SPLITS
    prob=1/(1+np.exp(eps))
    P=np.prod(np.where(DELTA[None],prob[:,None,None,:],1-prob[:,None,None,:]),axis=3)
    assert np.allclose(P.sum(-1),1)
    assert np.max(np.abs(np.log(P.max(1)/P.min(1))-eps.sum(1)[:,None])) < 1e-7
    return P


def expected(P,prior,S):
    # prior J x X. P alloc x X x Y. Posterior expected action at each (allocation, J, Y).
    action=((prior*S)@P)/(prior@P)
    return expected_at(P,action,S)


def expected_at(P,action,S):
    # For each allocation and (J,X), integrate over all sixteen transmitted bit strings.
    pt=P.transpose(0,2,1)
    mse=S**2-2*S*(action@pt)+(action**2)@pt
    event=((action>=.5)+0.)@pt
    accuracy=np.where(S>=.5,event,1-event)
    assert mse.min()>-1e-10 and mse.max()<1.00000001
    return mse,accuracy


def qmat(cost):
    Q=(np.eye(4)*np.expm1(cost)+1)/(np.exp(cost)+3)
    assert np.allclose(Q.sum(0),1)
    assert np.allclose(np.log(Q.max(1)/Q.min(1)),cost)
    return Q


def choose(risk, candidates):
    return int(candidates[np.argmin(np.round(risk[candidates],14))])


def run(group,cube,B,W,channels):
    # The test period plays no role in allocation or training.
    train=cube[:24].sum(0)+.5
    valid=cube[24:36].sum(0)
    test=cube[36:]
    w=np.full((4,4),(1-W)/3)
    np.fill_diagonal(w,W)
    S=w@X.T
    marginal=train.sum(1)
    Q0=np.ones((1,4))
    policies={}
    def compose(c,Q,parts,allocation,covered=True):
        assert len(Q)==len(allocation) and np.allclose(Q.sum(0),1)
        metrics=np.zeros((4,4,4,16))
        schedules=[]
        for h,u in enumerate(allocation):
            eps=(B-c)*SPLITS[u]
            assert c+eps.sum()<=B+1e-10
            # Conditional likelihood ratio cannot exceed exp(c + sum eps_i).
            if covered:
                assert np.log(Q[h].max()/Q[h].min())+eps.sum()<=B+1e-8
            schedules.append((c,h,u,*eps))
            value=np.stack([parts[h][0][u],parts[h][1][u],
                            np.full_like(S,ACTIVE[u]),np.full_like(S,c+eps.sum())])
            metrics+=value[:,:,None,:]*Q[h,None,None,:,None]
        score=float((metrics[0]*valid).sum()/valid.sum())
        return score,metrics,schedules,covered
    P=channels[1.]
    mx=expected(P,marginal,S)
    score=(mx[0]*valid.sum(1)).sum((1,2))
    for name,options in [('silent',[0]),('single',SINGLE),('all_equal',[15]),
                         ('subset',list(range(1,16))),('fixed',ALL)]:
        u=choose(score,options)
        policies[name]=compose(0,Q0,[mx],[u])
    variants={'paid':[],'paid_blind':[]}
    for fraction in (.125,.25,.5,0.):
        c=B*fraction
        Q=qmat(c) if c else np.eye(4)
        P=channels[1-fraction]
        for blind in [False,True] if c else [False]:
            parts=[]
            ids=[]
            for h,q in enumerate(Q):
                fit=marginal if blind else (train*q[None,:,None]).sum(1)
                vals=expected(P,fit,S)
                weighted_valid=(valid*q[None,:,None]).sum(1)
                scores=(vals[0]*weighted_valid).sum((1,2))
                ids.append(choose(scores,ALL))
                parts.append(vals)
            res=compose(c,Q,parts,ids,covered=(c>0))
            if not c:
                policies['free_forecast']=res
            else:
                variants['paid_blind' if blind else 'paid'].append(res)
                if not blind and fraction==.25:
                    policies['route']=compose(c,Q,parts,SINGLE)
    for name,options in variants.items():
        policies[name]=min(options,key=lambda v:round(v[0],14))
    policies['optional']=min([policies['fixed'],policies['paid']],key=lambda v:round(v[0],14))
    rows,plans=[],[]
    for name,(score,metrics,schedules,covered) in policies.items():
        key=dict(group=group,B=B,W=W,policy=name)
        for c,h,u,e0,e1,e2,e3 in schedules:
            plans.append(dict(**key,valid_mse=score,covered=int(covered),c=c,h=h if len(schedules)>1 else '',
                              e0=e0,e1=e1,e2=e2,e3=e3,active=ACTIVE[u],sum_cost=c+e0+e1+e2+e3))
        for month,n in zip(MONTHS[36:],test):
            v=(metrics*n).sum((1,2,3))/n.sum()
            rows.append(dict(**key,month=month,n=int(n.sum()),mse=v[0],accuracy=v[1],
                             reporters=v[2],cost=v[3]))
    return rows,plans


def table(filename,rows):
    with open(ROOT/filename,'w',newline='',encoding='utf8') as fh:
        writer=csv.DictWriter(fh,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        for r in rows:
            writer.writerow({k:format(v,'.14g') if isinstance(v,(np.floating,float)) else v
                             for k,v in r.items()})


def summarize(rows):
    out=[]
    for W,B in product(PRIORITIES,BUDGETS):
        block=[r for r in rows if r['B']==B and r['W']==W]
        n=np.zeros(12)
        d={}
        for r in block:
            m=MONTHS.index(r['month'])-36
            if r['policy']=='fixed': n[m]+=r['n']
            v=d.setdefault(r['policy'],np.zeros((4,12)))
            v[:,m]+=r['n']*np.array([r[k] for k in ['mse','accuracy','reporters','cost']])
        N=n.sum()
        assert np.all(n>0)
        for pol,v in d.items():
            result=dict(B=B,W=W,policy=pol,n=int(N))
            result.update(zip(['mse','accuracy','reporters','cost'],v.sum(1)/N))
            ref='single' if pol in ('fixed','all_equal','subset') else 'fixed'
            result['ref']=ref
            for i,metric in enumerate(['mse','accuracy']):
                y=v[i]-d[ref][i]
                estimate=y.sum()/N
                jack=(y.sum()-y)/(N-n)
                # Delete one entire month across all three groups, t_{11, .975}.
                se=np.sqrt(11/12*np.sum((jack-jack.mean())**2))
                result[metric+'_diff']=estimate
                result[metric+'_lo']=estimate-2.200985160082949*se
                result[metric+'_hi']=estimate+2.200985160082949*se
            out.append(result)
    return out


def main():
    cubes=data()
    meta=[]
    for group,cube in cubes.items():
        for label,window in [('fit',cube[:24]),('validation',cube[24:36]),('test',cube[36:])]:
            counts=window.sum(0)
            meta.append(dict(group=group,split=label,n=int(counts.sum()),
                       forecast_match=np.trace(counts.sum(-1))/counts.sum(),
                       mixed_flags=counts[:,:,1:15].sum()/counts.sum()))
    rows,plans=[],[]
    for b in BUDGETS:
        channels={alpha:response(alpha*b) for alpha in (1.,.875,.75,.5)}
        for group,W in product(cubes,PRIORITIES):
            obs,policy=run(group,cubes[group],b,W,channels)
            rows.extend(obs)
            plans.extend(policy)
    table('splits.csv',meta)
    table('policies.csv',plans)
    table('monthly.csv',rows)
    table('summary.csv',summarize(rows))
    print('Integrated',len(rows),'group x month x task x budget x policy cells.')


if __name__=='__main__':
    main()
