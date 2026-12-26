"""Exact continuous-fixed lower bound via upper rounding. No experiment imports.
The test distribution is four sites, each with two independent Bernoulli(1/4) bits.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import factorial
SCALE=10**7
# Bound exp(x) above by a rational with seven fractional decimal places.
@lru_cache(None)
def up(x):
 assert 0<=x<=9
 tail=x**61/factorial(61)/(1-x/62)
 hi=sum(x**i/factorial(i) for i in range(61))+tail
 return -((-hi*SCALE)//1)
@lru_cache(None)
def law(q,n,m,lower=False):
 if not n:return 4,[(1,1,4)]
 x=F(n,m)
 a=(sum(x**i/factorial(i) for i in range(61))*SCALE)//1 if lower else up(x)
 d=2 if q<2 else 4
 den=16*(a+(d-1)*SCALE)
 weights=[]
 for report in range(d):
  w=[v*(a if report==(s//2,s%2,s)[q] else SCALE) for s,v in enumerate((9,3,3,1))]
  weights.append((w[2]+w[3],w[1]+w[3],sum(w)))
 assert sum(t[-1] for t in weights)==den
 return den,weights
def cost(sched,m):
 # Weight sums are integers with common denominator. Accumulate the two expected
 # counts together with the mass for each transcript. At a leaf minimize over actions.
 den=1
 stack=[(0,0,1)]
 for n,q in sched:
  d,opts=law(q,n,m)
  den*=d
  stack=[(a*p+x*z,b*p+y*z,z*p) for x,y,p in opts for a,b,z in stack]
 return F(sum(min(10*a,10*b+z,9*z) for a,b,z in stack),10*den)
def partition(total,k,lb=1):
 if k==1:
  if total>=lb:yield (total,)
 else:
  for i in range(lb,total//k+1):
   for more in partition(total-i,k-1,i):yield (i,)+more
def bound(m):
 # With h active agents, ceil(e_i*m) sum to at most 8m+h-1 units.
 # Pad to this total by monotonicity, sort by cost and break cost ties by question.
 winners=[]
 for h in range(1,5):
  count=0
  best=F(1)
  for ns in partition(8*m+h-1,h):
   for queries in product(range(3),repeat=h):
    sched=tuple(zip(ns,queries))
    if any(a>b for a,b in zip(sched,sched[1:])):continue
    policy=((0,0),)*(4-h)+sched
    val=cost(policy,m)
    count+=1
    if val<best:best=val;design=policy
  # Best omniscient loss is 0 for a dry first day, .1 for only the second dry, .9 otherwise.
  rain=1-F(3,4)**4
  oracle=rain*(1-rain)/10+9*rain*rain/10
  winners.append((h,count,design,best-oracle))
  print(h,count,design,float(best-oracle),flush=True)
 return winners

def constructive():
 # Unqueried sites have the same prior and their posteriors are independent.
 # d1,d2 contain the sum of conditional block probabilities of queried sites.
 @lru_cache(None)
 def value(k,b,d1,d2):
  val=min(d1+F(k,4),d2+F(k,4)+F(1,10),F(9,10))
  if k and b:
   for n in range(1,b+1):
    for q in range(3):
     den,out=law(q,n,1,True)
     v=sum(p*value(k-1,b-n,d1+F(x,p),d2+F(y,p)) for x,y,p in out)/den
     val=min(val,v)
  return val
 rain=1-F(3,4)**4
 oracle=rain*(1-rain)/10+9*rain*rain/10
 return value(4,8,F(),F())-oracle
if __name__=='__main__':
 results=bound(4)
 best=min(row[-1] for row in results)
 interactive=constructive()
 print('Rational test on the population model:',float(best),float(interactive))
 assert sum(r[1] for r in results)==24660
 assert best>F('0.17853') and interactive<F('0.17117')
 print('Continuous fixed regret > 0.17853, feasible sequential regret < 0.17117.')
