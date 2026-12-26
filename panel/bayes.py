"""Stronger fixed control. Fit channel-aware naïve Bayes on noisy votes.
We select on the same calibration data used for fitting. Held-out cases are untouched.
"""
import csv
from itertools import product
import numpy as np
from evaluate import ROOT,split,strength,save,compare,D

def score(train,v,y,shares,B):
 # RR on '?' as well as A-J. Zero share is a silent reader.
 idx=[i for i,s in enumerate(shares) if s]
 counts=np.bincount(y[train],minlength=D-1)+.5
 logscore=np.log(counts).reshape([D-1]+[1]*len(idx))
 for j,i in enumerate(idx):
  freqs=np.full((D-1,D),.5)
  np.add.at(freqs,(y[train],v[train,i]),1)
  a=strength(shares[i]*B)
  like=a*freqs/freqs.sum(1,keepdims=True)+(1-a)/D
  dims=[D-1]+[1]*len(idx);dims[j+1]=D
  logscore=logscore+np.log(like).reshape(dims)
 acts=logscore.argmax(0)
 # Pull the terminal credit back through each RR channel.
 credit=np.eye(D-1)[acts]
 for j,i in enumerate(idx):
  a=strength(shares[i]*B)
  credit=a*credit+(1-a)*credit.mean(axis=j,keepdims=True)
 assert np.allclose(credit.sum(-1),1.)
 return credit[tuple(v[:,i] for i in idx)+(y,)]

def main():
 with (ROOT/'votes.csv').open() as f:header,*rows=csv.reader(f)
 train=np.array(list(map(split,rows)));test=~train
 tokens='ABCDEFGHIJ?'
 v=np.array([[tokens.index(a) for a in r[3:]] for r in rows])
 y=np.array([tokens.index(r[2]) for r in rows])
 out=[];allrows=[]
 for k in (4,3):
  grid=[np.array(p)/4 for p in product(range(5),repeat=k) if sum(p)==4]+[np.ones(k)/k]*(k==3)
  rank=np.argsort(-np.mean(v[train,:k]==y[train,None],axis=0),kind='stable')
  choices=[max(rank,key=lambda i:0 if r[i]=='?' else r.count(r[i])) for r in [row[3:3+k] for row in rows]]
  ok=(v[:,:k]==y[:,None]).astype(float)
  avg=ok.mean(1);picked=ok[np.arange(len(rows)),choices]
  for B in (1.5,4,8,12,16):
   c=B/4
   paid=1/D+strength(B-c)*(avg-1/D+strength(c,k)*(picked-avg))
   vals=[score(train,v,y,s,B) for s in grid]
   j=np.argmax([p[train].mean() for p in vals])
   for i,(s,p) in enumerate(zip(grid,vals)):
    row=dict(k=k,B=B,shares=' '.join('%.4g'%x for x in s),cal=p[train].mean(),test=p[test].mean(),selected=int(i==j))
    allrows.append(row)
    if i==j:
     out.append(dict(**row,paid=paid[test].mean(),**compare(paid[test],p[test])))
 save('bayes.csv',out);save('bayes_grid.csv',allrows)
if __name__=='__main__':main()
