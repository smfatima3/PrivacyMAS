"""Held-out replay of public predictions. No model calls or prompt text required."""
from pathlib import Path
import numpy as np
from scipy.stats import t
from functools import lru_cache
from itertools import product, combinations
import hashlib,csv
ROOT=Path(__file__).resolve().parent
D=11  # A through J plus explicit abstention. Abstentions always score 0.
def save(name,rows):
 with (ROOT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def strength(B,d=D):
 return np.expm1(B)/(np.exp(B)+d-1)
def split(r):
 return int(hashlib.sha256(('PrivacyMAS-v1|'+r[0]+'|'+r[1]).encode()).hexdigest(),16)%5==0
@lru_cache(None)
def outcomes(k):
 replies=np.array(list(product(range(D),repeat=k)))
 cnt=np.eye(D,dtype=int)[replies].sum(1)
 win=cnt==cnt.max(1,keepdims=True)
 return replies,win[:,0]/win.sum(1)
@lru_cache(None)
def plurality(s,B):
 # Symmetry allows relabeling the gold as zero and other symbols by appearance.
 a=strength(B/len(s))
 replies,credit=outcomes(len(s))
 p=np.prod((1-a)/D+a*(replies==s),axis=1)
 assert abs(p.sum()-1)<1e-10
 return p@credit
def canonical(y,votes):
 keys={y:0}
 return tuple(keys.setdefault(v,len(keys)) for v in votes)
def compare(a,b):
 z=(a-b)*100
 z[np.abs(z)<1e-10]=0.
 m=z.mean();s=z.std(ddof=1)/len(z)**.5;w=t.ppf(.975,len(z)-1)*s
 return dict(delta_pp=m,lo=m-w,hi=m+w,p=2*t.sf(abs(m/s),len(z)-1) if s>1e-13 else float(abs(m)<1e-10))
def run():
 with (ROOT/'votes.csv').open() as f:header,*rows=csv.reader(f)
 assert len(rows)==11759 and len(set((r[0],r[1]) for r in rows))==len(rows)
 cal=np.array(list(map(split,rows)));test=~cal
 assert cal.sum()>2000 and test.sum()>9000
 y=np.array([r[2] for r in rows]);votes=np.array([r[3:] for r in rows])
 ok=(votes==y[:,None]).astype(float);subs=np.array([r[0] for r in rows])
 assert len(set(subs))==14
 print(cal.sum(),test.sum())
 sources=[]
 for i,m in enumerate(header[3:]):
  for name,idx in [('cal',cal),('test',test)]:
   sources.append(dict(model=m,sample=name,n=idx.sum(),correct=int(ok[idx,i].sum()),invalid=int((votes[idx,i]=='?').sum()),accuracy=ok[idx,i].mean()))
 save('models.csv',sources)
 out=[];by=[];family=[];cells=[]
 for k in [4,3]:
  rank=np.argsort(-ok[cal,:k].mean(0),kind='stable')
  best=rank[0]
  # No labelling information from held-out cases in deployed policies.
  choose=np.array([max(rank,key=lambda i:0 if r[i]=='?' else r.count(r[i])) for r in votes[:,:k].tolist()])
  subject=np.empty(len(rows),int)
  for g in set(subs):
   subject[subs==g]=ok[(subs==g)&cal,:k].mean(0).argmax()
  picked=ok[np.arange(len(y)),choose];avg=ok[:,:k].mean(1)
  any_right=ok[:,:k].max(1)
  masks=[v for n in range(1,k+1) for v in combinations(range(k),n)]
  patterns={v:[canonical(r[2],[r[i+3] for i in v]) for r in rows] for v in masks}
  for B in [1.5,4,8,12,16]:
   fixed={v:np.array([plurality(p,B) for p in patterns[v]]) for v in masks}
   sel=max(masks,key=lambda v:fixed[v][cal].mean())
   def rr(a):return 1/D+strength(B)*(a-1/D)
   def route(a):
    c=B/4
    return 1/D+strength(B-c)*(avg-1/D+strength(c,k)*(a-avg))
   assert np.allclose(rr(ok[:,best]),fixed[(best,)])
   assert np.all(route(any_right)>=route(picked)-1e-12)
   for v,a in fixed.items():
    cells.append(dict(k=k,B=B,subset=''.join(str(j+1) for j in v),cal=a[cal].mean(),test=a[test].mean(),selected=int(v==sel)))
   s={'fixed':fixed[sel],'best_reader':rr(ok[:,best]),'all':fixed[masks[-1]],
      'subject':rr(ok[np.arange(len(y)),subject]),'paid':route(picked),
      'oracle_ceiling':route(any_right),'curator':rr(picked)}
   for name,a in s.items():
    b=s['fixed']
    row=dict(k=k,B=B,method=name,selected_fixed=''.join(str(j+1) for j in sel),n=int(test.sum()),accuracy=a[test].mean(),**compare(a[test],b[test]),holm='')
    out.append(row)
    if name=='paid':family.append(row)
    if name in ('paid','fixed','curator'):
     for g in sorted(set(subs)):
      idx=test&(subs==g)
      by.append(dict(k=k,B=B,method=name,subject=g,n=int(idx.sum()),accuracy=a[idx].mean(),delta_pp=(a[idx]-b[idx]).mean()*100))
 prev=0
 for j,r in enumerate(sorted(family,key=lambda r:r['p'])):
  prev=max(prev,min(1.,r['p']*(len(family)-j)));r['holm']=prev
 save('results.csv',out);save('subjects.csv',by);save('subsets.csv',cells)
 for r in family:print(r)
if __name__=='__main__':run()
