"""Offline reconstruction on aggregate historical summaries only."""
from pathlib import Path
import csv
import numpy as np
from scipy.stats import ttest_ind
root=Path(__file__).resolve().parent
with (root/'domain_summary.csv').open(encoding='utf-8-sig') as f:
 rows=list(csv.DictReader(f))
with (root/'synthetic_test_reconstruction.csv').open() as f:
 expected={(r['domain'],r['metric']):float(r['archived_p']) for r in csv.DictReader(f)}
assert len(rows)==len(expected)==6
for row in rows:
 rng=np.random.RandomState(42)
 x=rng.normal(float(row['static']),float(row['static_std']),100)
 y=rng.normal(float(row['adaptive']),float(row['adaptive_std']),100)
 p=ttest_ind(x,y).pvalue
 assert np.isclose(p,expected[row['domain'],row['metric']],rtol=1e-9,atol=0)
 print(row['metric'],p)
print('Matched six historical probabilities using synthetic samples. These are not valid inferences on original outcomes.')
