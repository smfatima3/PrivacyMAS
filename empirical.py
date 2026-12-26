"""Empirical policy comparisons with paired pointwise intervals."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
p=Path(__file__).resolve().parent
def data(name,**kw):
 with (p/name).open() as f:return [r for r in csv.DictReader(f) if all(r[k]==v for k,v in kw.items())]
navy='#184164';teal='#007c71';rust='#ba4d26';mid='#506175'
plt.rcParams.update({'font.size':8.2,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#7a8896','axes.labelcolor':navy,'axes.titlecolor':navy,'axes.titleweight':'bold','axes.titlesize':8.8,'xtick.color':mid,'ytick.color':mid,'axes.linewidth':.6,'pdf.fonttype':42,'legend.frameon':False,'legend.fontsize':7.3,'xtick.labelsize':7.4,'ytick.labelsize':7.4})
fig,aa=plt.subplots(1,2,figsize=(5.5,2.34))
fig.subplots_adjust(left=.103,right=.988,bottom=.205,top=.805,wspace=.37)
for a,title in zip(aa,['A   Scheduling across sites','B   Model routing']):
 a.set_title(title,loc='left',pad=16)
 a.axhline(0,color=mid,ls='--',lw=.8)
 a.set_xlabel('Pooled budget B',labelpad=2)
 a.set_axisbelow(True)
 a.grid(axis='y',color='#dce4e9',lw=.45)
def plot(a,lines,col,mul,label,color,marker,xoffset):
 x=np.arange(len(lines))
 y,lo,hi=[np.array([float(r[n]) for r in lines])*mul for n in (col,'lo','hi')]
 a.errorbar(x+xoffset,y,yerr=np.abs([y-lo,y-hi]),color=color,marker=marker,lw=1.25,elinewidth=.95,ms=3,capsize=2,label=label)
 a.set_xticks(x,[r['B'] for r in lines])
 a.set_xlim(-.36,x[-1]+.36)
a,b=aa
for method,label,color,m,o in [('interactive','Sequential',teal,'o',-.0625),('pilot_batch','Pilot + batch',navy,'s',.0625)]:
 plot(a,data('scheduling/results.csv',case='weather',policy=method),'regret_vs_fixed',-1000,label,color,m,o)
plot(b,data('panel/results.csv',method='paid',k='4'),'delta_pp',1,'vs. fixed vote',navy,'s',-.0625)
plot(b,data('panel/bayes.csv',k='4'),'delta_pp',1,'vs. Bayes',rust,'o',.0625)
a.set_ylabel('Regret saved × 1,000',labelpad=1.5)
b.set_ylabel('Accuracy gain (pp)',labelpad=1.5)
a.set_ylim(-2,19)
b.set_ylim(-20,6)
for ax in aa:
 ax.legend(loc='lower left',bbox_to_anchor=(-.03,1.005),ncol=2,borderaxespad=0,handlelength=1.2,handletextpad=.38,columnspacing=1.)
for ext in ['pdf','png']:fig.savefig(p/'paper'/('empirical.'+ext),dpi=240)
