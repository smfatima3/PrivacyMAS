"""Independent posterior and transcript check for selected profiles.

Recompute expected loss directly from calibrated conditional probabilities.
Also compute the empirical risk lower envelope for noiseless fixed subsets.
"""
from pathlib import Path
from collections import defaultdict
import csv,math,os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[name]='1'
import numpy as np

ROOT=Path(__file__).resolve().parent


def read(name):
    with open(ROOT/name,encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def cubes():
    all_rows=defaultdict(lambda:np.zeros((4,4,16)))
    for r in read('panel.csv'):
        key=r['group'],r['month']
        all_rows[key][int(r['priority']),int(r['forecast']),int(r['flags'])]+=int(r['count'])
    return all_rows


def target(W):
    return np.array([[sum((W if i==j else (1-W)/3)*((x>>i)&1) for i in range(4))
                      for x in range(16)] for j in range(4)])


def oracle(data):
    out=[]
    for W in (.25,.8):
        S=target(W)
        losses=defaultdict(list)
        for group in 'ABC':
            n=sum(v for (g,m),v in data.items() if g==group and m>='2016-03').sum(axis=1)
            for mask in range(16):
                idx=np.arange(16)&mask
                total=0.
                for value in set(idx):
                    f=n*(idx==value)
                    m=f.sum(axis=1)
                    mu=np.divide((f*S).sum(axis=1),m,out=np.zeros_like(m),where=m>0)
                    total+=(f*(S-mu[:,None])**2).sum()
                losses[group,mask.bit_count()].append((total,mask))
        for k in range(5):
            chosen=[min(losses[g,k]) for g in 'ABC']
            N=sum(int(v.sum()) for (g,m),v in data.items() if m>='2016-03')
            out.append(dict(W=W,k=k,mask_A=chosen[0][1],mask_B=chosen[1][1],mask_C=chosen[2][1],
                            empirical_floor=sum(d for d,_ in chosen)/N))
    with open(ROOT/'clean_subset_floor.csv','w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,list(out[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)
    for r in out:print(r)


def check_protocol(data):
    checks=0
    plan=defaultdict(list)
    for row in read('policies.csv'):
        plan[row['group'],float(row['B']),float(row['W']),row['policy']].append(row)
    obs={(r['group'],float(r['B']),float(r['W']),r['policy'],r['month']):r
         for r in read('monthly.csv')}
    assert len(plan)==420 and len(obs)==5040
    for (group,B,W,name),choices in plan.items():
        S=target(W)
        hist=sum(v for (g,m),v in data.items() if g==group and m<'2015-03')+.5
        likelihood=[]
        mse=np.zeros_like(hist)
        acc=np.zeros_like(hist)
        for row in choices:
            e=[float(row['e'+str(i)]) for i in range(4)]
            c=float(row['c'])
            assert c+sum(e)<=B+1e-11
            h=row['h']
            q=np.ones(4)
            if h:
                q=np.array([math.exp(c) if i==int(h) else 1 for i in range(4)])
                q/=q.sum()
                if name=='free_forecast': q=np.eye(4)[int(h)]
            # Kronecker product in big-to-small bit order. Fair dummy outputs for silent sites.
            M=np.ones((1,1))
            for u in e[::-1]:
                a,b=math.exp(u)/(1+math.exp(u)),1/(1+math.exp(u))
                M=np.kron(M,np.array([[a,b],[b,a]]))
            likelihood.append(q[:,None,None]*M[None,:,:])
            prior=hist.sum(1) if name=='paid_blind' else np.einsum('jgx,g->jx',hist,q)
            joint=prior[:,:,None]*M[None]
            post=joint/joint.sum(1,keepdims=True)
            a=(S[:,:,None]*post).sum(1)
            local=((S[:,:,None]-a[:,None,:])**2*M).sum(2)
            decision=(((S[:,:,None]>=.5)==(a[:,None,:]>=.5))*M).sum(2)
            mse+=local[:,None,:]*q[None,:,None]
            acc+=decision[:,None,:]*q[None,:,None]
        # All possible report strings across inputs (G,X), with public J fixed.
        L=np.concatenate(likelihood,axis=2).reshape(64,-1)
        assert np.allclose(L.sum(1),1)
        if name!='free_forecast':
            assert np.max(np.log(L.max(0)/L.min(0)))<=B+1e-10
        for month in sorted(m for g,m in data if g==group and m>='2016-03'):
            n=data[group,month]
            actual=obs[group,B,W,name,month]
            for key,values in [('mse',mse),('accuracy',acc)]:
                val=(n*values).sum()/n.sum()
                assert abs(float(actual[key])-val)<1e-9,(group,B,W,name,month,key,actual[key],val)
            checks+=1
    print('Independent reconstruction passed for',checks,'monthly cells.')
    print('Verified all input and output probabilities for',sum(k[-1]!='free_forecast' for k in plan),
          'covered designs and explicitly excluded the nonprivate control.')


if __name__=='__main__':
    data=cubes()
    check_protocol(data)
    oracle(data)
