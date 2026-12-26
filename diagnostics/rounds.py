"""Independent stress test motivated by the v2 note, not a reproduction of its inaccessible code."""
from pathlib import Path
import numpy as np,csv,math
root=Path(__file__).resolve().parent
def save(name,rows):
 with (root/name).open("w",newline='') as f:
  z=csv.DictWriter(f,fieldnames=list(rows[0]));z.writeheader();z.writerows(rows)
seeds=[]
for k in (4,200):
 for seed in range(5):
  n=1400
  rng=np.random.default_rng([180323,k,seed])
  x=rng.random((n,k))
  j=rng.integers(k,size=n)
  w=np.where(np.arange(k)[None,:]==j[:,None],.8,.2/(k-1))
  target=(w*x).sum(1)
  z=rng.laplace(size=(3,n,k))
  for B in (1.,4.,16.):
   def measure(name,a,factor):
    s=(w*a).sum(1)
    seeds.append(dict(k=k,seed=seed,B=B,policy=name,n=n,mse=np.mean((s-target)**2),
     accuracy=np.mean((s>=.5)==(target>=.5)),spread=np.mean((w*(a-s[:,None])**2).sum(1)),theory_ratio=factor))
   y=x+z[0]*k/B
   measure("one",y,1)
   s=(w*y).sum(1)
   yr=y.copy()
   for _ in range(2):
    yr=(yr+s[:,None])/2
   assert np.max(np.abs((w*yr).sum(1)-s))<1e-9
   measure("reuse",yr,1)
   for name,frac in [('section3',[15,20,30]),('section7',[4,3,2]),('equal',[1,1,1])]:
    a=np.array(frac,dtype=float)/sum(frac)
    eps=a*B/k
    assert np.isclose(k*eps.sum(),B)
    releases=x+z/eps[:,None,None]
    y3=(releases*(a*a/np.sum(a*a))[:,None,None]).sum(0)
    measure(name,y3,1/np.sum(a*a))
save('round_seeds.csv',seeds)
avg=[]
for k,B,p in sorted(set((r['k'],r['B'],r['policy']) for r in seeds)):
 a=[r for r in seeds if (r['k'],r['B'],r['policy'])==(k,B,p)]
 b=[r for r in seeds if (r['k'],r['B'],r['policy'])==(k,B,'one')]
 def v(x,name):return np.array([r[name] for r in x])
 avg.append(dict(k=k,B=B,policy=p,n=7000,acc=v(a,'accuracy').mean(),mse=v(a,'mse').mean(),mse_ratio=v(a,'mse').mean()/v(b,'mse').mean(),spread_ratio=v(a,'spread').mean()/v(b,'spread').mean(),theory_ratio=a[0]['theory_ratio']))
save('rounds.csv',avg)
p=6882/7000;z=1.959963984540054
d=1+z*z/7000
print('independent-trial Wilson interval',[(p+z*z/14000+sign*z*math.sqrt(p*(1-p)/7000+z*z/(4*7000**2)))/d for sign in [-1,1]])
for row in avg:
 if row['B']==1 and row['k']==200:print(row)
