"""Figures for the accompanying paper. Run after the CSV-generating scripts."""
import csv
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
def rows(name):
 with (root/name).open() as f:return list(csv.DictReader(f))
def series(A,name):return np.array([float(r[name]) for r in A])
blue='#184164';green='#007c71';rust='#ba4d26';grey='#506175'
plt.rcParams.update({'font.size':8.2,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#7a8896','axes.labelcolor':blue,'axes.titlecolor':blue,'axes.titleweight':'bold','axes.titlesize':8.8,'xtick.color':grey,'ytick.color':grey,'axes.linewidth':.6,'pdf.fonttype':42,'legend.frameon':False,'legend.fontsize':7.3,'lines.linewidth':1.65,'xtick.labelsize':7.4,'ytick.labelsize':7.4})
def axes():
 fig,aa=plt.subplots(1,2,figsize=(5.5,2.17))
 fig.subplots_adjust(left=.086,right=.979,bottom=.2,top=.84,wspace=.34)
 for a in aa:
  a.grid(axis='y',color='#e2e7ec',lw=.6);a.set_axisbelow(True);a.tick_params(length=2.5,pad=2)
 return fig,*aa
def done(f,name):
 f.savefig(root/'paper'/(name+'.pdf'),metadata={'CreationDate':None});f.savefig(root/'paper'/(name+'.png'),dpi=190)
f,a,b=axes()
p=rows('sim/plans.csv')
v=rows('sim/posterior/bounds.csv')
for ax in a,b:
 ax.set_xlim(0,16.4);ax.set_xticks([0,4,8,12,16]);ax.set_xlabel('Pooled budget B',labelpad=2)
 ax.axhline(1,color=grey,lw=.7,dashes=(3,2))
p=[r for r in p if float(r['W'])==.8 and int(r['k'])==4 and float(r['r'])==1 and float(r['B'])<=16]
a.plot(series(p,'B'),series(p,'quarter_ratio'),color=rust,marker='^',ms=3.4,label='Always pay B/4')
a.plot(np.insert(series(p,'B'),7,10.59322),np.insert(series(p,'ratio'),7,1.),color=blue,marker='o',markevery=[0,1,2,3,4,5,6,8,9],ms=3,label='Optimize cost')
a.axvline(10.59322,color='0.4',lw=.8,ls=':')
a.text(10.18,1.68,'10.59',ha='right',fontsize=7,color=grey)
a.set_title('A   Linear action',loc='left');a.set_ylabel('Risk / best fixed risk',labelpad=2);a.set_ylim(.52,1.91)
a.legend(loc='lower left',bbox_to_anchor=(0,.06),borderaxespad=0)
for r,col,m in [(1,green,'o'),(.8,blue,'s')]:
 s=[i for i in v if float(i['step'])==.005 and float(i['r'])==r and float(i['B'])<=16]
 b.plot(series(s,'B'),series(s,'adaptive_feasible')/series(s,'fixed_feasible'),marker=m,ms=3,color=col,label='Forecast '+('100%' if r==1 else '80%'))
b.set_ylim(.25,1.09);b.set_yticks([.4,.6,.8,1]);b.set_title('B   Posterior action',loc='left')
b.legend(loc='lower left',borderaxespad=0)
done(f,'risk')
f,a,b=axes()
cost=rows('sim/cost_curve.csv')
for B,col,m in [(4,rust,'--'),(10,blue,'-.'),(16,green,'-')]:
 s=[i for i in cost if float(i['r'])==1 and float(i['B'])==B and int(i['s'])==1]
 a.plot(series(s,'fraction')*100,series(s,'ratio'),color=col,ls=m,label='B = '+str(B))
a.axhline(1,color=grey,lw=.7,dashes=(3,2))
a.set_xlim(0,60);a.set_ylim(.5,2.5);a.set_yticks([.5,1,1.5,2,2.5]);a.set_xlabel('Feedback share (%)',labelpad=2);a.set_ylabel('Risk / fixed risk',labelpad=2)
a.set_title('A   Cost of a single index',loc='left');a.legend(loc='upper left',borderaxespad=.15)
k=rows('sim/threshold.csv')
for r,col,m in [(1,green,'o'),(.8,blue,'s')]:
 s=[i for i in k if float(i['r'])==r and float(i['W'])==.8]
 b.plot(np.arange(5),series(s,'B_critical'),marker=m,ms=3,color=col,label='Forecast '+('100%' if r==1 else '80%'))
b.set_yscale('log');b.set_ylim(7,87);b.set_yticks([10,20,40,80],labels=[10,20,40,80]);b.minorticks_off()
b.set_xticks(np.arange(5),labels=[2,4,8,16,32]);b.set_xlabel('Number of agents',labelpad=2)
b.axhline(8.76661246,color=rust,lw=1,ls=':')
b.set_title('B   Break-even budget',loc='left');b.legend(loc='upper right',borderaxespad=.05)
done(f,'sensitivity')
