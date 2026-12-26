"""Sanity checks against key numbers in the accompanying manuscript."""
from pathlib import Path
import csv,math
root=Path(__file__).resolve().parent
def read(n):
 with (root/n).open() as f:return list(csv.DictReader(f))
def row(file,**kw):
 rows=[r for r in read(file) if all((r[k]==v if isinstance(v,str) else float(r[k])==v) for k,v in kw.items())]
 assert len(rows)==1,(file,kw)
 return rows[0]
def close(x,y,tol=5e-6):
 assert abs(float(x)-y)<tol,(x,y)
close(read("diagnostics/critical.csv")[0]["B"],8.76661246,1e-7)
close(row('sim/threshold.csv',k=4,W=.8,r=1)['B_critical'],10.593225)
close(row('sim/threshold.csv',k=4,W=.8,r=.8)['B_critical'],22.251837)
for i in read('sim/plans.csv'):
 assert 0<=float(i['c'])<float(i['B']) and float(i['ratio'])<=1.00000001
 close(float(i['s'])*float(i['q_in'])+(int(i['k'])-int(i['s']))*float(i['q_out']),1.,1e-8)
checks=read('sim/checks.csv')
assert len(checks)==77 and max(float(i['relative_mse_discrepancy']) for i in checks)<2.1e-8
assert max(float(i['quadrature_change']) for i in checks)<7e-10
for B,pol,dm,da in [(1.5,'quarter',7.130811,-.010291),(10,'quarter',.028333,.004706),(12,'adaptive',-.020271,.015863),(16,'adaptive',-.029405,.032513)]:
 t=row('sim/summary.csv',case='main',B=B,policy=pol)
 close(t['mse_delta'],dm)
 close(t['accuracy_delta'],da)
 assert max(float(t['mse_holm']),float(t['accuracy_holm']))<1e-7
for B,fix,paid in [(4,.04812449,.04568782),(8,.04180454,.02800016)]:
 t=row('sim/posterior/bounds.csv',B=B,r=1,step=.005)
 close(t['fixed_feasible'],fix)
 close(t['adaptive_feasible'],paid)
 assert float(t['adaptive_feasible'])<float(t['fixed_lower'])
for t in read('diagnostics/diagnostic.csv'):
 assert float(t['max_abs_log_ratio'])<=float(t['B'])+1e-10
for t in read('diagnostics/rounds.csv'):
 if t['policy']=='reuse':
  close(t['mse_ratio'],1.,1e-10);close(t['spread_ratio'],.0625,1e-11)
scores=read('text/scores.csv')
assert len(scores)==128
for ds in ['fpb','pqa']:
 assert [int(i['order']) for i in scores if i['dataset']==ds]==list(range(64))
 for i in [v for v in scores if v['dataset']==ds]:
  for k in ['agent1','agent2','agent3','agent4','full','empty']:
   close(sum(float(i[k+'_'+str(j)]) for j in range(3)),1.,1e-5)
primary=[t for t in read('text/routing.csv') if t['holm']]
assert len(primary)==42 and not any(float(t['holm'])<.05 and float(t['diff'])>0 for t in primary)
close(row('text/routing.csv',ds='pqa',B=1.5,policy='confident0.25')['diff'],-.051218)
close(row('text/ceiling.csv',ds='pqa',B=1.5)['oracle_private'],.452591)
close(row('text/ceiling.csv',ds='fpb',B=4)['oracle_private'],.481572)
print("Verified numerical thresholds, allocations, independent checks, paired results, posterior bounds, privacy diagnostics, refinement and 128 public text cases.")
# Empirical scheduling and monitoring.
assert len(read('scheduling/pairs.csv'))==11840
assert sum(int(x['n']) for x in read('field/splits.csv'))==48751
for name,r in [('fixed',.12937433),('interactive',.11575305),('fixed16',.127648)]:
 a=row('scheduling/results.csv',case='weather',B=8,policy=name)
 assert int(a['n'])==5461
 close(a['regret'],r)
for r in read('scheduling/accounting.csv'):
 assert float(r['max_log_ratio'])<=float(r['B'])+1e-8
close(row('scheduling/nonprivate_bounds.csv',limit=1,quarter='pooled')['regret'],.23094671)
close(row('field/summary.csv',B=8,W=.8,policy='fixed')['mse'],.026385877)
close(row('field/summary.csv',B=8,W=.8,policy='paid')['mse_diff'],.003757805)
close(row('field/clean_subset_floor.csv',W=.8,k=1)['empirical_floor'],.035264)
assert len(read('panel/votes.csv'))==11759
assert sum(int(x['n']) for x in read('panel/models.csv') if x['sample']=='test')==4*9344
for B,fixed,paid,bayes in [(4,.59709879,.42577332,.60845422),(8,.69874088,.65944003,.71039943),(12,.70094336,.71198227,.73013368),(16,.70098383,.73133771,.72854438)]:
 close(row('panel/results.csv',B=B,k=4,method='fixed')['accuracy'],fixed)
 close(row('panel/results.csv',B=B,k=4,method='paid')['accuracy'],paid)
 close(row('panel/bayes.csv',B=B,k=4)['test'],bayes)
for ds,counts in [('fpb',[89,117,91,56,95,93]),('pqa',[66,67,25,68,37,25])]:
 old={i['id'] for i in scores if i['dataset']==ds}
 visible=[]
 for m in ('baselines','qwen','smol'):
  rows=[r for r in read('llm/'+m+'.csv') if r['dataset']==ds]
  assert len(rows)==128 and len({r['id'] for r in rows})==128
  assert old.isdisjoint(r['id'] for r in rows)
  visible.append({(i['order'],i['id'],i['prompt_hash'],i['label']) for i in rows})
  if m!='baselines':
   total=0
   for r in rows:
    pr=[float(r[k]) for k in 'abc']
    close(sum(pr),1.,1e-8)
    total+=int(pr.index(max(pr))==int(r['label']))
   assert total==int(row('llm/accuracy.csv',dataset=ds,method=m)['correct'])
 assert visible[0]==visible[1]==visible[2]
 for m,n in zip(['prior','tfidf','qwen','smol','mean','min_entropy'],counts):
  assert int(row('llm/accuracy.csv',dataset=ds,method=m)['correct'])==n
print('Verified scheduling, monitoring, replay panel, disjoint examples and 512 direct inference outputs.')

for method,acc in [('fixed',.63680355),('single',.50770770),('sequential',.63180122),('fixed16',.64941384)]:
 close(row('desks/results.csv',reader='a',B=8,method=method)['accuracy'],acc)
close(row('desks/permutations.csv',reader='a',B=8,method='sequential')['diff'],.00427063)
for model,risk,corr in [('small',.30654046,14065),('qwen',.29836594,16361),('phi',.19447193,20121)]:
 assert len(read('transfer/'+model+'.csv'))==64
 assert sum(int(r['correct']) for r in read('transfer/readers.csv') if r['model']==model)==corr
 close(row('transfer/results.csv',model=model,B=8,method='interactive')['regret'],risk)
close(row('transfer/sensitivity.csv',model='phi',reference='qwen',B=8)['diff'],.01529105)
print('Verified private-input reader totals and headline comparisons.')
