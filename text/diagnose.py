"""Examine the selector ceiling under a fixed categorical channel. Uses only cached public cases."""
from pathlib import Path
import csv,math
from statistics import mean
root=Path(__file__).resolve().parent
def read(n):return list(csv.DictReader((root/n).open()))
def save(n,rows):
 with (root/n).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
allrows=read('fragments.csv')
routes=read('routing.csv')
def contraction(d,u):return math.expm1(u)/(math.expm1(u)+d)
answers=[]
for ds in ['fpb','pqa']:
 evalrows=[r for r in allrows if r['ds']==ds and r['split']=='test']
 def correct(r,j):return float(r['fragment'+str(j)])
 avg=mean(correct(r,i) for r in evalrows for i in range(1,5))
 oracle=mean(max(correct(r,i) for i in range(1,5)) for r in evalrows)
 for B in (.5,1,1.5,2.,4.,8.,16.):
  rows={r['policy']:r for r in routes if r['ds']==ds and float(r['B'])==B}
  selected=rows['fixed']['static_set']
  assert len(selected)==1
  base=mean(correct(r,selected) for r in evalrows)
  s=contraction(4,B/4)
  a=contraction(3,3*B/4)
  def acc(g):return 1/3+a*(avg-1/3+s*(g-avg))
  req=avg+((float(rows['fixed']['acc'])-1/3)/a-(avg-1/3))/s
  record=dict(ds=ds,B=B,chosen=selected,chosen_raw=base,mean_raw=avg,oracle_raw=oracle,oracle_private=acc(oracle),fixed_private=rows['fixed']['acc'],required_raw=req)
  for name in ['confident','uncertain','outlier']:
   value=mean(correct(r,r[name]) for r in evalrows)
   record[name]=value
   assert abs(acc(value)-float(rows[name+'0.25']['acc']))<1e-10
  answers.append(record)
save('ceiling.csv',answers)
for r in answers:
 if r['B'] in (1.5,4,8):print(r)
