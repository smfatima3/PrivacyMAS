"""Evaluate held-out direct inference. The randomizers are marginalized analytically."""
from pathlib import Path
import numpy as np
from scipy.stats import t
import csv
ROOT=Path(__file__).resolve().parent

def load(name,ds):
 with (ROOT/(name+'.csv')).open() as f:
  rows=sorted([r for r in csv.DictReader(f) if r['dataset']==ds],key=lambda r:int(r['order']))
 assert len(rows)==128 and [int(r['order']) for r in rows]==list(range(128))
 return rows
def save(name,rows):
 with (ROOT/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
def metrics(y,p):
 M=np.zeros((3,3),int)
 np.add.at(M,(y,p),1)
 assert np.min(M.sum(1))>0
 return dict(n=len(y),correct=(y==p).sum(),accuracy=(y==p).mean(),macro_f1=np.mean(2*M.diagonal()/(M.sum(0)+M.sum(1))),
             balanced_accuracy=np.mean(M.diagonal()/M.sum(1)),confusion_matrix='|'.join(' '.join(map(str,r)) for r in M))
def lam(B,k):
 return np.expm1(B)/(np.exp(B)+k-1)
def delta(a,b):
 z=a-b
 m=z.mean();se=z.std(ddof=1)/np.sqrt(len(z));w=t.ppf(.975,len(z)-1)*se
 return dict(delta_pp=m*100,lo=(m-w)*100,hi=(m+w)*100)
def run():
 out=[];priv=[]
 for ds in ('fpb','pqa'):
  base=load('baselines',ds)
  y=np.array([int(r['label']) for r in base])
  p={k:np.array([int(r[k]) for r in base]) for k in ('prior','tfidf')}
  probs=[]
  for name in ('qwen','smol'):
   rows=load(name,ds)
   assert all(r[k]==b[k] for r,b in zip(rows,base) for k in ('id','label','prompt_hash'))
   q=np.array([[float(r[k]) for k in 'abc'] for r in rows])
   assert np.allclose(q.sum(1),1) and np.all(q>0)
   probs.append(q)
   p[name]=q.argmax(1)
  probs=np.array(probs)
  p['mean']=probs.mean(0).argmax(1)
  select=(-(probs*np.log(probs)).sum(2)).argmin(0)
  p['min_entropy']=probs[select,np.arange(len(y))].argmax(1)
  ok={k:(v==y).astype(float) for k,v in p.items()}
  for k,v in p.items():
   out.append(dict(dataset=ds,method=k,**metrics(y,v),**delta(ok[k],ok['prior'])))
  for B in (1.5,4,8,12,16):
   def rr(a):return 1/3+lam(B,3)*(a-1/3)
   avg=(ok['qwen']+ok['smol'])/2
   def paid(a):return 1/3+lam(.75*B,3)*(avg-1/3+lam(.25*B,2)*(a-avg))
   vals={'qwen':rr(ok['qwen']),'smol':rr(ok['smol']),'two_votes':1/3+lam(B/2,3)*(avg-1/3),
         'paid_entropy':paid(ok['min_entropy']),'ceiling':paid(np.maximum(ok['qwen'],ok['smol'])),'curator_mean':rr(ok['mean'])}
   for name,a in vals.items():
    priv.append(dict(dataset=ds,B=B,method=name,n=len(y),accuracy=a.mean(),**delta(a,vals['qwen'])))
 save('accuracy',out);save('private',priv)
 for row in out:print(row['dataset'],row['method'],row['correct'],round(row['macro_f1'],3))
if __name__=='__main__':run()
