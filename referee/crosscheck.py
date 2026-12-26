"""Second implementation of the continuous-fixed scheduling check.
Numerical cross-check only. The rational certificate is continuous.py.
Here we group all possible typed replies in a tensor. Repeated sites with
equal costs need no special case. Enumeration uses only the stored-free
hypothetical independent population, without sampling or experiment imports.
"""
from itertools import product
from functools import lru_cache
import numpy as np
X=np.array(list(product(range(4),repeat=4)),dtype=int)
mass=np.prod(np.array([9.,3.,3.,1.])[X]/16.,axis=1)
loss=np.c_[(X//2).sum(1),(X%2).sum(1)+.1,np.full(len(X),.9)]
excess=loss-loss.min(1,keepdims=True)
@lru_cache(None)
def tensor(t):
    if t==0:return np.ones((1,4))
    a=np.exp(t/4)
    pair=(1+np.eye(4)*(a-1))/(a+3)
    bit=(1+np.eye(2)*(a-1))/(a+1)
    return np.vstack((bit[:,[0,0,1,1]],bit[:,[0,1,0,1]],pair))
def solve():
    initial=(excess*mass[:,None]).reshape(4,4,4,4,3)
    for h,ref in enumerate([.33622272,.18725471,.17953141,.17853710],1):
        best=1;total=32+h-1;partitions=0
        for head in product(range(1,total+1),repeat=h-1):
            t=(0,)*(4-h)+head+(total-sum(head),)
            if t[-1]<=0 or tuple(sorted(t))!=t:continue
            partitions+=1
            S=initial
            # Work with the true 256 latent states and integrate each site's likelihood.
            for n in t:S=np.tensordot(S,tensor(n),axes=(0,1))
            V=S.min(axis=0)
            for axis,n in enumerate(t):
                if n:V=np.add.reduceat(V,[0,2,4],axis=axis)
            best=min(best,V.min())
        assert abs(best-ref)<1e-7
        print(h,partitions,best)
    # An alternative dynamic program via recursion on raw weighted latent states.
    # Sites are exchangeable. Querying the next site in order is sufficient.
    def recurse(u,sites,left):
        stop=(u@excess).min()
        if not left or sites==4:return stop
        best=stop
        for e in range(1,left+1):
            probs=tensor(4*e)[:,X[:,sites]]
            for block in (probs[:2],probs[2:4],probs[4:]):
                val=sum(recurse(u*p,sites+1,left-e) for p in block)
                best=min(best,val)
        return best
    value=recurse(mass,0,8)
    assert abs(value-.1711601376)<1e-8
    print('Recursion on joint likelihoods',value)
if __name__=='__main__':solve()
