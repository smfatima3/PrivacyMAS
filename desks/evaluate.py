"""Four news desks. Optimize fixed and sequential private decisions on calibration only."""
from pathlib import Path
from itertools import product,permutations
from functools import lru_cache
import json,csv,os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from scipy.stats import t as student

ROOT=Path(__file__).resolve().parent
BUDGETS=(1,2,4,8,12,16)
TYPES=np.array(list(product(range(3),repeat=4)))
POW=3**np.arange(3,-1,-1)
# Entity label ordering neutral, negative, positive.
def target(x):return 2*(x==1).any(axis=1).astype(int)+(x==2).any(axis=1)
GOLD=target(TYPES)
assert np.array_equal(TYPES@POW,np.arange(81))
ZERO=(0,0,0,0)
OPTIONS=(range(2),range(2,4),range(4,7))
def read(name):
 with (ROOT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
 with (ROOT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
  w.writeheader();w.writerows(rows)
def assigned(name,key='label'):
 rows=read(name);arr=np.full((160,4),-1)
 for r in rows:
  i,j=int(r['episode']),int(r['desk'])
  assert arr[i,j]==-1
  arr[i,j]=int(r[key])
 assert len(rows)==640 and arr.min()>=0 and arr.max()<=2
 return arr
def frequency(truth,report):
 # Joint mass on all four private readouts and true team outcomes.
 prev=np.bincount(truth.ravel(),minlength=3)+.5
 conf=np.bincount((3*truth+report).ravel(),minlength=9).reshape(3,3)+.5
 transition=conf/conf.sum(1,keepdims=True)
 joint=prev[:,None]/prev.sum()*transition
 mass=np.prod([joint[TYPES[:,None,i],TYPES[None,:,i]] for i in range(4)],axis=0)
 M=mass.T@np.eye(4)[GOLD]
 assert abs(M.sum()-1)<1e-10
 return M.reshape(3,3,3,3,4)
@lru_cache(None)
def kernel(n,m,B):
 if n==0:return np.ones((1,3))
 def rr(d):return (np.expm1(B*n/m)*np.eye(d)+1)/(np.expm1(B*n/m)+d)
 a=rr(2)
 return np.vstack((a[:,[0,1,0]],a[:,[0,0,1]],rr(3)))
@lru_cache(None)
def split(n,k):
 if k==1:return [(n,)]
 return [(j,)+a for j in range(n+1) for a in split(n-j,k-1)]
def replace(s,i,t):return s[:i]+(t,)+s[i+1:]
def fit(M,B,m=8,sequential=True):
 # Axes store typed response symbols, with one dummy value for unqueried sites.
 best={};decisions={};actions={};future={}
 for total in (range(m,-1,-1) if sequential else [m]):
  for s in split(total,4):
   T=M
   for i,n in enumerate(s):
    T=np.moveaxis(np.tensordot(kernel(n,m,B),T,axes=(1,i)),0,i)
   v=T.max(-1)
   if sequential:actions[s]=T.argmax(-1).astype('uint8')
   if total==m:
    score=v
    for i,n in enumerate(s):
     if n:score=np.add.reduceat(score,[0,2,4],axis=i)
    q=np.unravel_index(score.argmax(),score.shape)
    def retain(k,q):
     value=float(score[q])
     if k not in best or value>best[k][0]+1e-13:
      best[k]=(value,[(i,n,int(q[i])) for i,n in enumerate(s) if n])
    retain('fixed',q)
    if sum(n>0 for n in s)==1:retain('single',q)
    if len(set(s))==1:retain('equal_ternary',(2,2,2,2))
   if not sequential:continue
   next_step=np.full(v.shape,-1,dtype='int16')
   for i,n in enumerate(s):
    if n:continue
    for units in range(1,m-total+1):
     continuation=future[replace(s,i,units)]
     cand=np.add.reduceat(continuation,[0,2,4],axis=i)
     for q,a in enumerate(np.split(cand,3,axis=i)):
      mask=a>v+1e-14
      next_step[mask]=((units-1)*4+i)*3+q
      v[mask]=a[mask]
   decisions[s]=next_step
   future[s]=v
 if sequential:
  best['sequential']=(future[ZERO].item(),None)
  best['silent']=(float(M.sum(axis=(0,1,2,3)).max()),[])
  assert best['sequential'][0]>=best['fixed'][0]-1e-10
 return best,decisions,actions

def execute(M,policy,B,m,name):
 best,decisions,actions=policy
 P=np.zeros((81,4));Q=np.zeros(81);E=np.zeros(81);trace=[]
 opt,plan=best[name]
 def descend(s,h,rest,prob,path):
  if rest is None:
   code=int(decisions[s][h])
   if code<0:rest=[]
   else:
    aux,q=divmod(code,3);n,i=divmod(aux,4);rest=[(i,n+1,q)]
  if not rest:
   ans=int(actions[s][h]) if actions else int((prob@M.reshape(81,4)).argmax())
   P[:,ans]+=prob;Q[:]+=prob*len(path);E[:]+=prob*(sum(s)*B/m)
   privacy=float(np.log(prob.max()/prob.min()))
   assert privacy<=B+1e-10 and abs(privacy-sum(s)*B/m)<1e-9
   trace.append(dict(path=json.dumps(path,separators=(',',':')),action=ans,max_log_ratio=privacy))
   return
  i,n,q=rest[0]
  assert not s[i] and 0<n<=m-sum(s)
  for local,port in enumerate(OPTIONS[q]):
   descend(replace(s,i,n),replace(h,i,port),None if name=='sequential' else rest[1:],
           prob*kernel(n,m,B)[port,TYPES[:,i]],path+[(i,n,q,local)])
 descend(ZERO,ZERO,plan,np.ones(81),[])
 assert np.allclose(P.sum(1),1,rtol=0,atol=1e-10)
 assert abs((P*M.reshape(81,4)).sum()-opt)<1e-10
 return P,Q,E,trace
def interval(z):
 mean=z.mean();se=z.std(ddof=1)/np.sqrt(len(z))
 if se<1e-14:return (0.,0.,0.,1.) if abs(mean)<1e-12 else (mean,mean,mean,0.)
 w=student.ppf(.975,len(z)-1)*se
 return mean,mean-w,mean+w,2*student.sf(abs(mean/se),len(z)-1)
def run():
 cases=read('cases.csv')
 assert len(set(r['source_id'] for r in cases))==len(set(r['text_digest'] for r in cases))==640
 truth=assigned('cases.csv','truth')
 G=target(truth[32:])
 out=[];metrics=[];paths=[];paired=[];family=[];audit=[];symmetric=[];alternative=[]
 for key in ('a','b','tfidf','perfect'):
  letters=assigned(key+'.csv') if key!='perfect' else truth
  M=frequency(truth[:32],letters[:32])
  idx=letters[32:]@POW
  perm=np.array([letters[32:,p]@POW for p in permutations(range(4))])
  assert perm.shape==(24,128)
  for j in [0,1,2,3,'all']:
   y=truth[32:] if j=='all' else truth[32:,j]
   x=letters[32:] if j=='all' else letters[32:,j]
   metrics.append(dict(reader=key,desk=j,n=x.size,correct=int((x==y).sum()),accuracy=(x==y).mean(),
       unperturbed_team=(target(letters[32:])==G).mean(),calibration_accuracy=(letters[:32]==truth[:32]).mean()))
  for B in BUDGETS:
   scores={};extra={};means={};costs={}
   for grid in ([8,16] if B==8 else [8]):
    policy=fit(M,B,grid,grid==8)
    for name in policy[0]:
     if grid!=8 and name!='fixed':continue
     P,Q,E,trace=execute(M,policy,B,grid,name)
     method=name if grid==8 else 'fixed16'
     tag=dict(reader=key,B=B,method=method)
     audit.append(dict(**tag,grid=grid,leaves=len(trace),max_log_ratio=max(r['max_log_ratio'] for r in trace),
                       calibration_model_credit=policy[0][name][0]))
     paths.extend(dict(**tag,**leaf) for leaf in trace)
     scores[method]=P[idx,G];extra[method]=(Q[idx].mean(),E[idx].mean())
     means[method]=P[perm,G].mean(axis=0);costs[method]=(Q[perm].mean(),E[perm].mean())
   for method,v in means.items():
    d,lo,hi,p=interval(v-means['fixed'])
    row=dict(reader=key,B=B,method=method,n=len(G),accuracy=v.mean(),queries=costs[method][0],
             expected_cost=costs[method][1],diff=d,lo=lo,hi=hi,p=p,holm='')
    if key in ('a','b') and method=='sequential':alternative.append(row)
    symmetric.append(row)
   for method,v in scores.items():
    d,lo,hi,p=interval(v-scores['fixed'])
    row=dict(reader=key,B=B,method=method,n=len(G),accuracy=v.mean(),queries=extra[method][0],
             expected_cost=extra[method][1],diff=d,lo=lo,hi=hi,p=p,holm='')
    if key in ('a','b') and method=='sequential':family.append(row)
    out.append(row)
   for j,y in enumerate(G):
    paired.append(dict(reader=key,B=B,episode=j+32,truth=y,**{k:scores[k][j] for k in ('silent','single','equal_ternary','fixed','sequential')},
                       fixed16=scores['fixed16'][j] if 'fixed16' in scores else ''))
   if B==8:print(key,[(k,round(v.mean(),5)) for k,v in scores.items()],flush=True)
 v=0.
 for j,r in enumerate(sorted(family,key=lambda row:row['p'])):
  v=max(v,min(1,r['p']*(len(family)-j)));r['holm']=v
 v=0.
 for j,r in enumerate(sorted(alternative,key=lambda row:row['p'])):
  v=max(v,min(1,r['p']*(len(alternative)-j)));r['holm']=v
 save('permutations.csv',symmetric)
 save('results.csv',out);save('readers.csv',metrics);save('transcripts.csv',paths)
 save('accounting.csv',audit);save('paired.csv',paired)
if __name__=='__main__':run()
