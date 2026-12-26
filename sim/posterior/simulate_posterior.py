"""Paired exploratory Monte Carlo check on solved schedules. Run after posterior.py."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from simulate import sample,posterior,SEEDS,N,TCRIT
import csv
import numpy as np

def save(name,rows):
    with (ROOT/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def estimates(y,eps):
    return np.where(eps>0,posterior(y,np.where(eps>0,eps,1.)),.5)


def evaluate(row,seed):
    x,weights,target,isg,rank,u,z,_ = sample(4,.8,float(row["r"]),seed)
    c=float(row["c"])
    s=int(row["s"])
    assert s in (0,1)
    eps=np.array([float(row[f"eps{i}"]) for i in (1,2,3,4)])
    fixed=np.array([float(row[f"fixed_eps{i}"]) for i in (1,2,3,4)])
    if s:
        hit=u<np.exp(c)/(3+np.exp(c))
        idx=np.argmax(np.where(hit,isg,rank==0),axis=1)
        eps=eps[(np.arange(4)-idx[:,None])%4]
    assert np.allclose(eps.sum(axis=-1)+c,float(row["B"]))
    def score(e):
        y=x+z/np.where(e>0,e,1.)
        v=np.sum(weights*estimates(y,e),axis=1)
        return (np.mean((v-target)**2),np.mean((v>=.5)==(target>=.5)))
    fm,fa=score(fixed)
    am,aa=score(eps)
    return dict(r=row["r"],B=row["B"],seed=seed,fixed_mse=fm,adaptive_mse=am,
                fixed_accuracy=fa,adaptive_accuracy=aa)


if __name__=="__main__":
    with (ROOT/"bounds.csv").open() as f:
        designs=[r for r in csv.DictReader(f) if float(r["step"])==.005]
    results,summary=[],[]
    for d in designs:
        rows=[evaluate(d,i) for i in range(SEEDS)]
        results.extend(rows)
        row=dict(r=d["r"],B=d["B"])
        for key in ("mse","accuracy"):
            a=np.array([v["adaptive_"+key] for v in rows])
            b=np.array([v["fixed_"+key] for v in rows])
            diff=a-b
            dx=TCRIT*diff.std(ddof=1)/np.sqrt(SEEDS)
            row["fixed_"+key]=b.mean()
            row["adaptive_"+key]=a.mean()
            row[key+"_delta"]=diff.mean()
            row[key+"_lo"]=diff.mean()-dx
            row[key+"_hi"]=diff.mean()+dx
        summary.append(row)
    save("policy_seeds.csv",results)
    save("policy_check.csv",summary)
