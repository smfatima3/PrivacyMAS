"""Distributed scheduling with heterogeneous private availability and exact transcript enumeration."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import csv, json, itertools, sys, time, math, hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.stats import t as student
ROOT=Path(__file__).resolve().parent
BUDGETS=(1,2,4,8,12,16)
K=4
M=8
X=np.array(list(itertools.product(range(4),repeat=4))) # site symbol = 2*blocked_day1 + blocked_day2
W=np.array([64,16,4,1])
assert np.array_equal(X@W,np.arange(len(X)))
COST=np.c_[(X//2).sum(1),(X%2).sum(1)+.1,np.full(len(X),.9)]
OPT=COST.argmin(1)
REGRET=COST-COST.min(1)[:,None]
FEASIBLE=(COST<.9)
DISPATCH=np.array([1.,1.,0.])
ACTIONS=('first','second','defer')
QUERY=('first','second','pair')
PORTS=((0,1),(2,3),(4,5,6,7))
ZERO=(0,0,0,0)
def save(name,rows):
    with (ROOT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def rr(e,d):
    return (1+np.eye(d)*np.expm1(e))/(d+np.expm1(e))

@lru_cache(None)
def channel(t,m,B):
    # Rows are the eight possible typed outputs, columns are local private states.
    if t==0:return np.ones((1,4))
    e=t*B/m
    R=rr(e,2)
    return np.vstack([R[:,[0,0,1,1]],R[:,[0,1,0,1]],rr(e,4)])

@lru_cache(None)
def allocations(t,k=4):
    if k==1:return [(t,)]
    return [(a,)+rest for a in range(t+1) for rest in allocations(t-a,k-1)]

def tensor(prior,spend,m,B):
    # Last axis is the terminal action, all four initial axes are true symbols.
    T=(prior[:,None]*REGRET).reshape(4,4,4,4,3)
    for i,t in enumerate(spend):
        T=np.moveaxis(np.tensordot(channel(t,m,B),T,axes=(1,i)),0,i)
    return T

def merge(T,i):
    # Sum over all outcomes of each possible query, retaining the query axis.
    return np.add.reduceat(T,[0,2,4],axis=i)

def at(s,i,t):
    return s[:i]+(t,)+s[i+1:]

def schedule(s,q):return [(i,t,int(q[i])) for i,t in enumerate(s) if t]

def fit(prior,B,m=M,adaptive=True):
    """Joint empirical Bayes fitting. Branch masses need no normalization."""
    decisions={};posterior={};values={};fixed={};second={}
    def retain(name,value,plan):
        if name not in fixed or value<fixed[name][0]-1e-13:
            fixed[name]=(value,plan)
    for total in (range(m,-1,-1) if adaptive else [m]):
        for s in allocations(total):
            T=tensor(prior,s,m,B)
            V=T.min(-1)
            if adaptive:
                posterior[s]=T.argmin(-1).astype('uint8')
            # All budget can be assigned since each smaller RR is a garbling of a larger one.
            if total==m:
                active=[i for i,x in enumerate(s) if x]
                H=V
                for i in active:H=merge(H,i)
                q=np.unravel_index(H.argmin(),H.shape)
                retain('fixed',H[q],schedule(s,q))
                if len(active)==1:retain('single',H[q],schedule(s,q))
                if s==(m//4,)*4:
                    retain('balanced',H[q],schedule(s,q))
                    retain('balanced_pair',H[(2,)*4],schedule(s,(2,)*4))
                # For each paid pilot output separately, optimize a remaining fixed batch.
                if adaptive:
                    for pilot in active:
                        H=V
                        for i in active:
                            if i!=pilot:H=merge(H,i)
                        alloc=at(s,pilot,0)
                        H=np.moveaxis(H,pilot,0)
                        h=H.reshape(8,-1)
                        entry=second.setdefault((pilot,s[pilot]),[(np.inf,None)]*8)
                        for y,a in enumerate(h.argmin(1)):
                            if h[y,a]<entry[y][0]-1e-15:
                                q=np.unravel_index(a,H.shape[1:])
                                q=q[:pilot]+(0,)+q[pilot:]
                                entry[y]=(float(h[y,a]),schedule(alloc,q))
            if not adaptive:continue
            # Belief-state dynamic program. Each site can be asked once.
            decision=np.full(V.shape,-1,dtype='int16')
            for i in range(4):
                if s[i]:continue
                for t in range(1,m-total+1):
                    H=merge(values[at(s,i,t)],i)
                    for q,J in enumerate(np.split(H,3,axis=i)):
                        improve=J<V-1e-16
                        decision[improve]=((t-1)*4+i)*3+q
                        V[improve]=J[improve]
            values[s]=V
            decisions[s]=decision
    if adaptive:
        for (i,t),opt in second.items():
            for q,ports in enumerate(PORTS):
                risk=sum(opt[y][0] for y in ports)
                retain('pilot_batch',risk,[(i,t,q),{y:opt[y][1] for y in ports}])
        retain('interactive',float(values[ZERO].item()),None)
        retain('silent',float(tensor(prior,ZERO,m,B).min()),[])
    if adaptive:
        assert fixed['interactive'][0]<=fixed['pilot_batch'][0]+1e-10
        assert fixed['pilot_batch'][0]<=fixed['fixed'][0]+1e-10
        assert fixed['fixed'][0]<=fixed['single'][0]+1e-10
    return fixed,decisions,posterior

def evaluate(prior,B,m,model,name,trace=False):
    """Return an action kernel P(action | four private states) by enumerating all leaves."""
    fixed,decisions,posterior=model
    predicted,plan=fixed[name]
    prob=np.zeros_like(COST)
    bits=np.zeros(256)
    count=np.zeros(256)
    eps=np.zeros(256)
    leaves=[]
    def recurse(s,outputs,policy,mass,path,nbit):
        follow=policy
        if name=='interactive':
            choice=int(decisions[s][outputs])
            if choice<0:follow=[]
            else:
                j,q=divmod(choice,3);a,i=divmod(j,4)
                follow=[(i,a+1,q)]
        if not follow:
            action=int(posterior[s][outputs]) if posterior else int(((mass*prior)@REGRET).argmin())

            prob[:,action]+=mass
            bits[:]+=nbit*mass
            count[:]+=len(path)*mass
            eps[:]+=sum(s)*B/m*mass
            ll=math.log(mass.max()/mass.min())
            assert abs(ll-sum(s)*B/m)<1e-9 and sum(s)<=m
            leaves.append((path,action,ll))
            return
        i,t,q=follow[0]
        assert s[i]==0 and t>0 and sum(s)+t<=m
        matrix=channel(t,m,B)
        for reply,y in enumerate(PORTS[q]):
            nxt=follow[1] if len(follow)==2 and isinstance(follow[1],dict) else None
            then=nxt[y] if nxt is not None else follow[1:]
            recurse(at(s,i,t),at(outputs,i,y),then,mass*matrix[y,X[:,i]],path+[(i,t,q,reply)],nbit+(2 if q==2 else 1))
    recurse(ZERO,ZERO,plan,np.ones(256),[],0)
    assert np.allclose(prob.sum(1),1,atol=1e-10,rtol=0)
    risk=(prob*REGRET).sum(1)@prior
    assert abs(predicted-risk)<1e-9,(name,predicted,risk)
    logloss=max(row[2] for row in leaves)
    assert logloss<=B+1e-9
    record=dict(policy=name,grid=m,training_regret=risk,leaves=len(leaves),max_log_ratio=logloss)
    return (prob,bits,count,eps),record,leaves if trace else None

def states(obs,threshold):return (((obs>=threshold)@np.array([2,1]))@W).astype(int)
def read_pairs():
    data=(ROOT/'pairs.csv').read_text()
    assert hashlib.sha256(data.encode()).hexdigest()==json.loads((ROOT/'sources.json').read_text())['data_sha256']
    lines=list(csv.reader(data.splitlines()))[1:]
    year=np.array([int(r[0][:4]) for r in lines])
    qtr=np.array([(int(r[0][5:7])-1)//3 for r in lines])
    z=np.array([r[2:] for r in lines],dtype='int32').reshape(-1,4,2)
    return year,qtr,z

def metric(kernel,actual,sent):
    z,bits,queries,spend=kernel
    p=z[sent]
    return np.stack([(p*REGRET[actual]).sum(-1), (p*FEASIBLE[actual]).sum(-1),
                     p@DISPATCH,p[np.arange(len(p)),OPT[actual]],queries[sent],bits[sent],spend[sent]],axis=-1)

FIELDS=('regret','completed','dispatched','optimal','queries','reply_bits','spent')
def summary(q):return dict(zip(FIELDS,q.tolist()))
def annual_interval(a,b,y):
    delta=a-b
    if np.max(np.abs(delta))<1e-12: return (0.,0.,0.,1.)
    mean=delta.mean()
    yy=np.unique(y)
    totals=np.array([(delta[y==i]-mean).sum() for i in yy])
    df=len(yy)-1
    se=(totals@totals*len(yy)/df)**.5/len(y)
    w=student.ppf(.975,df)*se
    return mean,mean-w,mean+w,2*student.sf(abs(mean/se),df) if se>0 else 1.

def pivotal():
    # Two input vectors differ only at the indexed site. Its two opposite permissions
    # change the unique full-information optimum from first to second.
    out=[]
    for i in range(4):
        a,b=W[i],2*W[i]
        assert OPT[a]==0 and OPT[b]==1
        out.append(dict(site=i+1,world_a=''.join(map(str,X[a])),world_b=''.join(map(str,X[b])),
                        action_a='first',action_b='second',lower_bound_omitting_site=.50))
    return out

def run():
    years,quarter,z=read_pairs()
    train=years<=1994
    yt=years[~train]; qt=quarter[~train]; raw=states(z,10)
    test=raw[~train]; shift=states(z[~train],2)
    fault=(X[test] @ W) ^ (3*W[0])
    assert np.all(X[fault,1:]==X[test,1:]) and np.all(X[fault,0]==3-X[test,0])
    witnesses=pivotal()
    for i,r in enumerate(witnesses):
        r['n_a']=int((test==W[i]).sum())
        r['n_b']=int((test==2*W[i]).sum())
        assert r['n_a']>0 and r['n_b']>0
    save('pivotal',witnesses)
    # Test-oracle lower bounds only. No learned mechanism sees these fitted maps.
    ceilings=[]
    for n in range(5):
        fixed_optimistic=0.
        for quarter_id in range(4):
            a=test[qt==quarter_id]
            vals=[]
            for agents in itertools.combinations(range(4),n):
                ids=list(agents)
                grouped=(X[a][:,ids]@W[ids]).astype(int)
                R=np.zeros_like(REGRET)
                np.add.at(R,grouped,REGRET[a])
                total=R.min(1).sum()
                vals.append(total)
                ceilings.append(dict(limit=n,quarter=quarter_id+1,subset=''.join(str(j+1) for j in ids),n=len(a),regret=total/len(a)))
            fixed_optimistic+=min(vals)
        ceilings.append(dict(limit=n,quarter='pooled',subset='quarter-best',n=len(test),regret=fixed_optimistic/len(test)))
    save('nonprivate_bounds',ceilings)
    summary_rows=[];by_year=[];audit=[];plans=[];families=[];trace=[]
    for B in BUDGETS:
        ts=time.monotonic()
        results={}
        for q in range(4):
            freq=np.bincount(raw[train&(quarter==q)],minlength=256)+.5
            prior=freq/freq.sum()
            models=[(M,fit(prior,B))]
            if B in (4,8):models.append((16,fit(prior,B,16,adaptive=False)))
            for m,model in models:
                fixed=model[0]
                for name in fixed:
                    if m!=M and name!='fixed':continue
                    key=name if m==M else 'fixed16'
                    kernel,stats,leaves=evaluate(prior,B,m,model,name,(name in ("interactive","pilot_batch","fixed") or (B==4 and q==0)) and m==M)
                    audit.append(dict(B=B,quarter=q+1,**stats))
                    results.setdefault(key,[]).append(kernel)
                    plans.append(dict(B=B,quarter=q+1,policy=key,plan=json.dumps(fixed[name][1])))
                    if leaves:
                        for path,action,ll in leaves:
                            trace.append(dict(B=B,quarter=q+1,policy=name,steps=json.dumps(path),answer=ACTIONS[action],max_log_ratio=ll))
            if B==4:
                # A stronger trust regime. The curator first computes the exact optimum.
                central=rr(B,3)[OPT]
                results.setdefault('central',[]).append((central,np.zeros(256)+2,np.ones(256),np.zeros(256)+B))
                # Different privacy unit. Under single-site adjacency each site may spend B.
                separate=fit(prior,4*B,4,adaptive=False)
                per,_,_=evaluate(prior,4*B,4,separate,'balanced_pair')
                results.setdefault('per_site',[]).append(per)
            results.setdefault('oracle',[]).append((np.eye(3)[OPT],np.zeros(256),np.zeros(256),np.zeros(256)))
        for case,true,sent in [('weather',test,test),('stricter',shift,shift),('false_site',test,fault)]:
            if case!='weather' and B not in (4,8):continue
            # Control regimes evaluated only on clean inputs.
            data={name:np.zeros((len(test),len(FIELDS))) for name in results
                  if name not in ('central','per_site') or case=='weather'}
            for name,scores in data.items():
                for q in range(4):
                    idx=qt==q
                    scores[idx]=metric(results[name][q],true[idx],true[idx] if name=='oracle' else sent[idx])
            for name,scores in data.items():
                d,lo,hi,p=annual_interval(scores[:,0],data['fixed'][:,0],yt)
                row=dict(case=case,B=B,policy=name,n=len(test),**summary(scores.mean(0)),
                         regret_vs_fixed=d,lo=lo,hi=hi,p='',holm='')
                if case=='weather' and name in ('interactive','pilot_batch'):
                    row['p']=p;families.append(row)
                summary_rows.append(row)
                for year in np.unique(yt):
                    idx=yt==year
                    by_year.append(dict(case=case,B=B,policy=name,year=year,n=idx.sum(),**summary(scores[idx].mean(0))))
        print(B,round(time.monotonic()-ts,2),flush=True)
    v=0.
    for j,row in enumerate(sorted(families,key=lambda r:r['p'])):
        v=max(v,min(1,row['p']*(len(families)-j)));row['holm']=v
    save('results',summary_rows);save('years',by_year);save('accounting',audit);save('plans',plans);save('transcripts',trace)
    # Synthetic independent-site stress case. Exact aggregate utility over all 256 types.
    px=(.25**(X//2+X%2).sum(1))*(.75**(8-(X//2+X%2).sum(1)))
    assert abs(px.sum()-1)<1e-10
    synthetic=[]
    for B in BUDGETS:
        model=fit(px,B)
        for name in model[0]:
            k,_,_=evaluate(px,B,M,model,name)
            a=np.arange(256)
            x=metric(k,a,a)
            synthetic.append(dict(B=B,policy=name,**summary(px@x),pivotal_regret=x[np.r_[W,2*W],0].mean()))
    save('synthetic',synthetic)
if __name__=='__main__':run()
