"""Exact expected correctness under independent categorical randomized response.
The first 16 cases in each task choose the best fixed voting subset at each B.
Remaining cases support paired comparisons. Inputs are public benchmark scores.
"""
from pathlib import Path
import csv, itertools as it,sys
import numpy as np
from scipy.stats import t,ttest_1samp
root=Path(__file__).resolve().parent
def save(name,rows):
 with open(root/name,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def rr(pred,k,e):
 return (1+np.expm1(e)*(pred[...,None]==np.arange(k)))/(np.exp(e)+k-1)
def vote(pred,sub,B):
 # enumerate all report tuples; uniform tie breaking
 m=len(sub)
 out=np.zeros((len(pred),3))
 p=rr(pred[:,sub],3,B/m)
 for y in it.product(range(3),repeat=m):
  cnt=np.bincount(y,minlength=3)
  tied=cnt==max(cnt)
  out+=p[:,np.arange(m),list(y)].prod(1)[:,None]*tied/tied.sum()
 assert np.allclose(out.sum(1),1)
 return out
def evaluate(ds,n):
 rows=[v for v in csv.DictReader((root/'scores.csv').open()) if v['dataset']==ds][:n]
 assert len(rows)==n and all(int(v['order'])==i for i,v in enumerate(rows))
 x=np.array([list(map(float,list(v.values())[5:])) for v in rows]).reshape(n,6,3)
 assert np.allclose(x.sum(2),1.,atol=1e-5)
 gold=np.array([int(v['label']) for v in rows])
 idx=np.arange(n)
 pred=x[:,:4].argmax(2)
 entropy=-(x[:,:4]*np.log(np.maximum(x[:,:4],1e-16))).sum(-1)
 disagreement=np.abs(x[:,:4]-x[:,:4].mean(1,keepdims=True)).sum(-1)
 choices={'confident':entropy.argmin(1),'uncertain':entropy.argmax(1),'outlier':disagreement.argmax(1)}
 a=16
 majority=np.bincount(gold[:a],minlength=3).argmax()
 raw={'full_clear':x[:,4].argmax(1),'empty':x[:,5].argmax(1),'prior':np.full(n,majority),'mean_clear':x[:,:4].mean(1).argmax(1)}
 for B in (.5,1,1.5,2,4,8,16):
  correct={k:(v==gold).astype(float) for k,v in raw.items()}
  sub={s:vote(pred,s,B)[idx,gold] for m in range(1,5) for s in it.combinations(range(4),m)}
  # Round to suppress floating-point tie artifacts. Fewer agents and earlier indices win ties.
  best=max(sub,key=lambda v:round(sub[v][:a].mean(),12))
  correct.update(fixed=sub[best],first=sub[(0,)],all4=sub[tuple(range(4))],
    uniform_route=np.mean([sub[(j,)] for j in range(4)],axis=0),
    full_dp=rr(raw['full_clear'],3,B)[idx,gold])
  for key,choice in choices.items():
   for alpha in (.125,.25,.5):
    c=B*alpha
    sel=rr(choice,4,c)
    response=rr(pred,3,B-c)
    p=(sel[:,:,None]*response).sum(1)
    assert np.allclose(p.sum(1),1)
    correct[key+str(alpha)]=p[idx,gold]
  for key,val in correct.items():
   diff=(val-correct['fixed'])[a:]
   ci=t.ppf(.975,len(diff)-1)*np.std(diff,ddof=1)/np.sqrt(len(diff))
   test=key in ['confident0.25','uncertain0.25','outlier0.25']
   prob=ttest_1samp(diff,0).pvalue if test and np.ptp(diff)>1e-12 else (1. if test else '')
   summary.append(dict(ds=ds,n=n-a,B=B,policy=key,static_set=''.join(str(i+1) for i in best),acc=val[a:].mean(),diff=diff.mean(),lo=diff.mean()-ci,hi=diff.mean()+ci,p=prob,holm=''))
  for j in range(n):
   per.append(dict(ds=ds,id=rows[j]['id'],B=B,split='fit' if j<a else 'test',**{k:v[j] for k,v in correct.items()}))
 for j in range(n):
  shard.append(dict(ds=ds,id=rows[j]['id'],split='fit' if j<a else 'test',gold=gold[j],**{k:v[j]+1 for k,v in choices.items()},**{'fragment'+str(i+1):int(pred[j,i]==gold[j]) for i in range(4)}))
if __name__=='__main__':
 summary=[];per=[];shard=[]
 for name in ('fpb','pqa'): evaluate(name,int(sys.argv[1]) if len(sys.argv)>1 else 64)
 order=sorted([r for r in summary if r['p']!=''],key=lambda r:r['p'])
 assert len(order)==42
 adj=0.
 for j,r in enumerate(order):
  adj=max(adj,min(1,r['p']*(len(order)-j)));r['holm']=adj
 save('expected.csv',per);save('routing.csv',summary);save('fragments.csv',shard)
