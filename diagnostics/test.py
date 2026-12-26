"""Recreate privacy-loss checks, timing, identity, calibration and scalar bound."""
from pathlib import Path
import sys, csv, platform, time, math
import numpy as np
from scipy.optimize import brentq
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'sim'))
import simulate as sim
def save(name,rows):
 with open(root/(name+'.csv'),'w',newline='') as f:
  d=csv.DictWriter(f,fieldnames=list(rows[0]));d.writeheader();d.writerows(rows)
def h(c):
 t=np.tanh(c/6)
 return 3*np.sqrt(3)*(1-t*t)/(3+t*t)**1.5
def hp(c):
 t=np.tanh(c/6)
 return -np.sqrt(3)/2*t*(1-t*t)*(9-t*t)/(3+t*t)**2.5
cs=brentq(lambda x:1-h(x)+x*hp(x),1,12)
z=np.exp(cs/3)
save('critical',[dict(c=cs,B=cs/(1-h(cs)),t=(z+2)/(2*(z*z+z+1)),K=h(cs)**2)])
def identity():
 rng=np.random.default_rng(1324)
 out=[]
 for k in [2,4]:
  x=rng.dirichlet([1,1,1],size=(10000,k))
  d=np.abs(x-x.mean(1,keepdims=True)).sum(-1)
  spread=d.max(1)-d.min(1)
  ent=-(x*np.log(x)).sum(-1)
  out.append(dict(k=k,median_gap=np.median(spread),max_gap=max(spread),ties=np.mean(spread<1e-12),entropy_median_gap=np.median(np.ptp(ent,axis=1))))
 save('disagreement',out)
def loss():
 # Two equiprobable adjacent records (G=0,X=0) and (G=1,X=1).
 # Public J fixed. Use exact log likelihood under each hypothesis.
 rng=np.random.default_rng(777)
 out=[]
 for B in (.5,1,1.5,2,4,8,10,12,16):
  for name,c in [('fixed',0),('quarter',B/4),('optimized',sim.best(4,.8,1.,B)[1])]:
   ni=100000; k=4
   label=rng.integers(2,size=ni)
   hit=rng.random(ni)<np.exp(c)/(np.exp(c)+k-1)
   index=(label+(~hit)*rng.integers(1,k,ni))%k
   logpilot=c*((index==1).astype(float)-(index==0))
   a,b=sim.shares(k,.8,1.,c,1)
   e=(B-c)*np.where(index[:,None]==np.arange(k),a,b)
   y=label[:,None]+rng.laplace(size=e.shape)/e
   ll=logpilot+(e*(abs(y)-abs(y-1))).sum(1)
   assert abs(ll).max()<=B+1e-10
   pred=(ll>0).astype(float)
   pred[np.abs(ll)<1e-11]=.5
   acc=np.where(label,pred,1-pred)
   out.append(dict(B=B,method=name,c=c,n=ni,success=acc.mean(),se=acc.std(ddof=1)/np.sqrt(ni),max_abs_log_ratio=max(abs(ll)),ceiling=1/(1+np.exp(-B))))
 save('diagnostic',out)
def timing():
 rng=np.random.default_rng(803)
 out=[]
 for k in [2,4,8,20,50,100,200]:
  # Precompute channel constants. Count one uint16 G-response to coordinator,
  # k float64 allocations and k float64 scalar reports on point-to-point links.
  B,c=12,3
  a,b=sim.shares(k,.8,1.,c,1)
  p=np.exp(c)/(np.exp(c)+k-1)
  x=rng.random(k)
  w=np.full(k,.2/(k-1));w[1]=.8
  fixed=np.full(k,B/k)
  def run(paid):
   if paid:
    index=0 if rng.random()<p else rng.integers(1,k)
    eps=np.full(k,(B-c)*b);eps[index]=(B-c)*a
   else:eps=fixed
   y=x+rng.laplace(size=k)/eps
   return float(np.dot(w,y))
  for paid in (False,True):
   for _ in range(100):run(paid)
   times=[]
   for _ in range(41):
    start=time.perf_counter_ns()
    for _ in range(250):run(paid)
    times.append((time.perf_counter_ns()-start)/250/1e3)
   out.append(dict(k=k,method='quarter' if paid else 'fixed',messages=2*k+1 if paid else k,payload_bytes=16*k+2 if paid else 8*k,rounds=3 if paid else 1,median_us=np.median(times),p10=np.percentile(times,10),p90=np.percentile(times,90),platform=platform.system(),cpu=platform.processor()))
 save('timing',out)
def calibrate():
 # Training data are public synthetic pilot-priority pairs at fixed c.
 rng=np.random.default_rng(882)
 k,W,r,B=4,.8,.8,24
 _,c,s=sim.best(k,W,r,B)
 assert s==1
 p=sim.prob_in(c,s,k,r)
 w=(1-W)/(k-1)
 m=2*(w*w+(W*W-w*w)*np.where(np.eye(k)==1,p,(1-p)/(k-1)))
 opt=sim.theory(k,W,r,B,c,s,r)
 out=[]
 for n in (4,16,64,256,1024,4096):
  freq=np.stack([rng.multinomial(n,prob,size=2000)/n for prob in np.where(np.eye(k)==1,p,(1-p)/(k-1))],axis=1)
  q=np.cbrt(w*w+(W*W-w*w)*freq)
  q/=q.sum(-1,keepdims=True)
  R=(m/q**2).sum(2).mean(1)/(B-c)**2
  assert R.min()>opt-1e-10
  out.append(dict(n_per_h=n,c=c,oracle=opt,mean_risk=R.mean(),fixed=sim.base(k,W)/B**2,median_ratio=np.median(R/opt),p95_ratio=np.quantile(R/opt,.95),beat_fixed=np.mean(R<sim.base(k,W)/B**2)))
 save('calibration',out)
identity();loss();timing();calibrate()
