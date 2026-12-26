"""Generate the distinct-evidence figure from the released estimates."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
def load(path):
 with (R/path).open() as f:return list(csv.DictReader(f))
mpl.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#9cabb6','axes.labelcolor':'#183746','xtick.color':'#324b59','ytick.color':'#324b59'})
fig,axes=plt.subplots(1,2,figsize=(7.4,2.68),layout='constrained')
def mark(ax,rows,name,offset,scale,col,marker):
 assert [int(r['B']) for r in rows]==[1,2,4,8,12,16]
 p=np.array([[float(r[k]) for k in ('lo','diff','hi')] for r in rows])*scale
 y=p[:,1]
 err=np.abs(p[:,[0,2]]-y[:,None]).T
 ax.errorbar(np.arange(6)+offset,y,yerr=err if scale>0 else err[::-1],color=col,marker=marker,ms=4,lw=1.1,linestyle='none',capsize=2,label=name)
for ax,title in zip(axes,['a   Scheduling  /  regret saved × 1,000','b   News  /  accuracy gain (points)']):
 ax.set_xticks(range(6),[1,2,4,8,12,16]);ax.set_xlim(-.47,5.47)
 ax.set_title(title,loc='left',color='#183746',fontsize=10,weight='bold',pad=9)
 ax.set_xlabel('Privacy budget');ax.grid(axis='y',color='#e0e7e6',linewidth=.65)
 ax.axhline(0,color='#415665',lw=.85)
 ax.axvspan(2.64,3.36,color='#eef4f1',zorder=-5)
 ax.tick_params(length=2)
for key,name,offset,col,m in [('parser','Parser',-.19,'#627588','s'),('qwen','Qwen 3B',0,'#007265','o'),('phi','Phi mini',.19,'#b14c20','^')]:
 mark(axes[0],[r for r in load('transfer/results.csv') if r['method']=='interactive' and r['model']==key],name,offset,-1000,col,m)
for f,name,offset,col,m in [('results','Assigned',-.105,'#007265','o'),('permutations','All orders',.105,'#b14c20','^')]:
 mark(axes[1],[r for r in load('desks/'+f+'.csv') if r['reader']=='a' and r['method']=='sequential'],name,offset,100,col,m)
for ax,n in zip(axes,[3,2]):
 ax.legend(frameon=False,fontsize=8,ncols=n,loc='upper center',bbox_to_anchor=(.5,-.24),borderaxespad=0,handlelength=1.1,columnspacing=1.2)
fig.savefig(R/'paper/evidence.pdf',metadata={'CreationDate':None})
fig.savefig(R/'paper/evidence.png',dpi=185)
