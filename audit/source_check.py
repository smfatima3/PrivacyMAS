"""Compare Trilemma archive trees and recompute summary-only checks.
python source_check.py path/to/Trilemma-main path/to/documents [path/to/technical_documentation.md]
documents is the parent of the local trilemma directory that holds Results/.
"""
import sys,csv,json,hashlib,math
from pathlib import Path
import numpy as np
from scipy.stats import ttest_ind
root=Path(__file__).resolve().parent
github,local=map(Path,sys.argv[1:3])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,data):
 with (root/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
rows=[]
for file in sorted(github.glob('*')):
 if file.is_file():
  gh=digest(file)
  row=dict(name=file.name,sha256=gh)
  for dirname in ['trilemma','folder_E/Trilemma/files','folder_E/Papers/Trilemma']:
   target=local/dirname/file.name
   row[dirname]=('identical' if gh==digest(target) else 'different') if target.exists() else 'not found'
  rows.append(row)
save('commit_comparison.csv',rows)
res=local/'trilemma/Results'
p=res/'domain_specific_20250902_144000.csv'
out=[]
for row in csv.DictReader(p.open(encoding='utf-8-sig')):
 np.random.seed(42)
 x=np.random.normal(float(row['static']),float(row['static_std']),100)
 y=np.random.normal(float(row['adaptive']),float(row['adaptive_std']),100)
 out.append(dict(domain=row['domain'],metric=row['metric'],generated_ttest_p=ttest_ind(x,y).pvalue))
save('synthetic_test_reconstruction.csv',out)
print(out)
if len(sys.argv)>3:print('documentation sha256',digest(Path(sys.argv[3])))
p=6882/7000
z=1.959963984540054
print('success',p,'Wilson limits under independence',[(p+z*z/14000+s*z*math.sqrt(p*(1-p)/7000+z*z/(4*7000**2)))/(1+z*z/7000) for s in [-1,1]])
print('v2.0 weight sum',.32+.35+.35+.11,'normalized threshold',.7/1.13)
print('mean of listed attack gains',np.mean([107.5,92.8,69.2,52.7]))
print('v2 utility deltas (%)',100*(np.array([.280,.550,.685,.730])/np.array([.308,.442,.442,.472])-1))
print('method multiplier ratio',1.15*.885/.8)
saved=json.loads((res/'ablationandstatistical/statistical_results.json').read_text(encoding='utf-8-sig'))['domain_specific']
for row in out:
 observed=saved[row['domain']][row['metric']]['p_value']
 assert math.isclose(observed,row['generated_ttest_p'],rel_tol=1e-9,abs_tol=0)
 row['archived_p']=observed
save('synthetic_test_reconstruction.csv',out)
print("All six archived p-values match to relative tolerance 1e-9.")
