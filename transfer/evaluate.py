"""Cross-region replay. No template draws. Policies and their hash are fixed before inference."""
from pathlib import Path
import os,csv,json,hashlib,sys
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
from itertools import product
from collections import defaultdict
import numpy as np
from scipy.stats import t
from read import prompt,LABELS,WEIGHTS
ROOT=Path(__file__).resolve().parent
SCHED=ROOT.parent/'scheduling'
COSTS=(1,2,4,8,12,16)
X=np.array(list(product(range(4),repeat=4)))
P4=np.array([64,16,4,1])
C=np.c_[(X//2).sum(1),.1+(X%2).sum(1),np.full(256,.9)]
R=C-C.min(1,keepdims=True)
def rows(path):
 with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,data):
 with (ROOT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
  w.writeheader();w.writerows(data)
def table(model):
 lookup=np.full((4,4,4),-1)
 for r in rows(ROOT/(model+'.csv')):
  key=tuple(int(r[k]) for k in ('site','day1','day2'))
  assert lookup[key]<0 and min(key)>=0
  assert hashlib.sha256(prompt(model,*key).encode()).hexdigest()==r['prompt_sha256']
  pr=np.array([float(r[k]) for k in LABELS])
  assert abs(pr.sum()-1)<1e-7 and pr.min()>=0 and pr.argmax()==int(r['prediction'])
  lookup[key]=pr.argmax()
 assert lookup.min()>=0
 return lookup
def fit():
 # Build kernels solely from the frozen public policy, never conditioning on case outcomes.
 paths=defaultdict(list)
 text=(SCHED/'transcripts.csv').read_text(encoding='utf-8-sig')
 assert hashlib.sha256(text.encode()).hexdigest()=='8906cadc6b4279dca73be1a7b3c89f7cda124f3dfac03649923a7f699b0a25ce'
 for r in rows(SCHED/'transcripts.csv'):
  if r['policy'] not in ('interactive','pilot_batch','fixed'):continue
  paths[int(r['B']),r['policy'],int(r['quarter'])-1].append(
   (json.loads(r['steps']),['first','second','defer'].index(r['answer'])))
 assert len(paths)==72
 kernels={}
 for key,tree in paths.items():
  B=key[0]
  law=np.zeros((256,3));spend=np.zeros(256);questions=np.zeros(256)
  for steps,action in tree:
   prob=np.ones(len(X))
   total=0;asked=set()
   for i,n,q,a in steps:
    assert i not in asked and n>0
    asked.add(i)
    x=(X[:,i]//2,X[:,i]%2,X[:,i])[q]
    d=(2,2,4)[q];z=np.exp(n*B/8)
    prob*=np.where(x==a,z,1)/(z+d-1)
    total+=n*B/8
   assert total<=B and abs(np.log(prob.max()/prob.min())-total)<1e-8
   law[:,action]+=prob;spend+=prob*total;questions+=prob*len(steps)
  assert np.max(abs(law.sum(1)-1))<1e-10
  kernels[key]=(law,spend,questions)
 return kernels
def interval(z,years):
 avg=z.mean()
 if np.max(abs(z))<1e-11:return 0.,0.,0.,1.
 groups=np.unique(years)
 assert len(groups)==30
 se=np.linalg.norm([np.sum(z[years==g]-avg) for g in groups])*np.sqrt(30/29)/len(z)
 if se<1e-12:return avg,avg,avg,0.
 w=t.ppf(.975,29)*se
 return avg,avg-w,avg+w,2*t.sf(abs(avg/se),29)
def testdata():
 assert hashlib.sha256((ROOT/'pairs.csv').read_text().encode()).hexdigest()==json.loads((ROOT/'sources.json').read_text())['data_sha256']
 pairs=[r for r in rows(ROOT/'pairs.csv') if 1995<=int(r['first'][:4])<=2024]
 assert len(pairs)==5467
 years=np.array([int(r['first'][:4]) for r in pairs])
 quarter=np.array([(int(r['first'][5:7])-1)//3 for r in pairs])
 raw=np.array([list(r.values())[2:] for r in pairs],int).reshape(-1,4,2)
 # Each station observes its own two-day note. Actual dates denote consecutive slots.
 bins=np.digitize(raw,[1,10,40])
 y=(raw>=10)@np.array([2,1])
 return years,quarter,bins,y
def run(models):
 kernels=fit();years,qtr,bins,y=testdata();actual=y@P4
 stats=[];annual=[];local=[];family=[];contrasts=[]
 for model in ['parser']+models:
  if model=='parser':sent=y.copy()
  else:
   tab=table(model)
   sent=tab[np.arange(4),bins[:,:,0],bins[:,:,1]]
   for i in range(4):
    expected=(np.arange(4)[:,None]>=2)*2+(np.arange(4)[None,:]>=2)
    local.append(dict(model=model,site=i,lookup_correct=int((tab[i]==expected).sum()),
                   observed_types=len({tuple(v) for v in bins[:,i]}),n=len(y),correct=int((sent[:,i]==y[:,i]).sum()),
                   accuracy=(sent[:,i]==y[:,i]).mean()))
  idx=sent@P4
  for B in COSTS:
   metrics={}
   for policy in ('fixed','pilot_batch','interactive'):
    series=np.zeros((len(y),4))
    for q in range(4):
     mask=qtr==q;xs=idx[mask];ts=actual[mask]
     law,e,n=kernels[B,policy,q];a=law[xs]
     series[mask]=np.c_[(a*R[ts]).sum(1),a[np.arange(len(xs)),C[ts].argmin(1)],e[xs],n[xs]]
    metrics[policy]=series
    change,lo,hi,p=interval(series[:,0]-metrics['fixed'][:,0],years)
    row=dict(model=model,B=B,method=policy,n=len(y),regret=series[:,0].mean(),optimal=series[:,1].mean(),
             spend=series[:,2].mean(),questions=series[:,3].mean(),diff=change,lo=lo,hi=hi,p=p,holm='')
    stats.append(row)
    if policy=='interactive' and model in ('qwen','phi'):family.append(row)
    for yy in range(1995,2025):
     mask=years==yy
     annual.append(dict(model=model,B=B,method=policy,year=yy,n=mask.sum(),regret=series[mask,0].mean(),optimal=series[mask,1].mean()))
   if model=='parser':
    if B==1:clean={}
    clean[B]=metrics
   else:
    for name in metrics:
     delta,lo,hi,p=interval(metrics[name][:,0]-clean[B][name][:,0],years)
     contrasts.append(dict(model=model,B=B,method=name,vs_parser=delta,lo=lo,hi=hi,p=p))
   if B==8:print(model,round((sent==y).mean(),6),[(k,round(float(z[:,0].mean()),6)) for k,z in metrics.items()])
 prev=0.
 for j,row in enumerate(sorted(family,key=lambda r:r['p'])):
  prev=max(prev,min(1.,row['p']*(len(family)-j)));row['holm']=prev
 save('results.csv',stats);save('annual.csv',annual);save('vs_parser.csv',contrasts);save('readers.csv',local)
if __name__=='__main__':run(list(WEIGHTS))
