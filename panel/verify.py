"""Independent matrix checks from the released votes, without estimator imports."""
import hashlib,csv,math
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
def read(file):
 with (R/file).open() as f:return list(csv.DictReader(f))
def rr(n,b):
 mat=np.full((n,n),1/(math.exp(b)+n-1))
 np.fill_diagonal(mat,math.exp(b)/(math.exp(b)+n-1))
 assert np.allclose(mat.sum(1),1)
 assert abs(math.log(mat.max()/mat.min())-b)<1e-10
 return mat
def close(a,b):
 assert abs(a-float(b))<1e-9,(a,b)
def main():
 rows=read('votes.csv');models=list(rows[0])[3:]
 train=np.array([int.from_bytes(hashlib.sha256(f"PrivacyMAS-v1|{r['subject']}|{r['id']}".encode()).digest(),'big')%5==0 for r in rows])
 assert train.sum()==2415 and (~train).sum()==9344
 tokens='ABCDEFGHIJ?'
 votes=np.array([[tokens.index(r[m]) for m in models] for r in rows])
 y=np.array([tokens.index(r['gold']) for r in rows])
 tab=read('results.csv')
 for k in (4,3):
  scores=(votes[train,:k]==y[train,None]).mean(0)
  v=votes[~train,:k];target=y[~train];idx=np.arange(len(target))
  support=np.sum(v[:,:,None]==v[:,None,:],axis=2)*(v!=10)
  chosen=(support+scores[None,:]).argmax(1)
  for B in (1.5,4,8,12,16):
   def line(method):
    return next(r for r in tab if int(r['k'])==k and float(r['B'])==B and r['method']==method)
   mat=rr(11,B)
   assert line('fixed')['selected_fixed']=='1'
   close(mat[v[:,0],target].mean(),line('fixed')['accuracy'])
   close(mat[v[idx,chosen],target].mean(),line('curator')['accuracy'])
   paid=(rr(k,B/4)[chosen]*rr(11,B*.75)[v,target[:,None]]).sum(1)
   close(paid.mean(),line('paid')['accuracy'])
   # Direct expansion for the selected Bayes allocation (up to two readers).
   sel=next(r for r in read('bayes.csv') if int(r['k'])==k and float(r['B'])==B)
   prior=np.bincount(y[train])+.5
   freq=prior[:,None]
   reports=np.ones((len(target),1))
   for j,w in enumerate(map(float,sel['shares'].split())):
    if not w:continue
    kernel=rr(11,w*B)
    counts=np.bincount(11*y[train]+votes[train,j],minlength=110).reshape(10,11)+.5
    prob=(counts/counts.sum(1,keepdims=True))@kernel
    freq=(freq[:,:,None]*prob[:,None,:]).reshape(10,-1)
    reports=(reports[:,:,None]*kernel[v[:,j],None,:]).reshape(len(target),-1)
   assert reports.shape[1]<=121
   credit=(freq.argmax(0)==target[:,None])*reports
   close(credit.sum(1).mean(),sel['test'])
   close(paid.mean(),sel['paid'])
 print('Verified 10 panel conditions via explicit channel matrices and selected posterior decoders.')
if __name__=='__main__':main()
