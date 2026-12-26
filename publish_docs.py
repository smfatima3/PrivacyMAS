"""Refresh the GitHub Pages assets from the paper and released scheduling data."""
from pathlib import Path
import csv,json,shutil
ROOT=Path(__file__).resolve().parent
docs=ROOT/'docs'
with (ROOT/'scheduling/results.csv').open() as f:
 rows={(int(row['B']),row['policy']):row for row in csv.DictReader(f) if row['case']=='weather'}
out={}
for B in (1,2,4,8,12,16):
 r=rows[B,'interactive']
 vals=[float(rows[B,k]['regret']) for k in ('single','fixed','pilot_batch','interactive')]
 assert abs(vals[-1]-vals[1]-float(r['regret_vs_fixed']))<1e-10
 out[B]=dict(risks=vals,lo=float(r['lo']),hi=float(r['hi']))
(docs/'comparison.js').write_text("const data="+json.dumps(out,indent=2)+";\n"+(ROOT/'comparison.template.js').read_text(encoding='utf-8-sig'),encoding='utf-8',newline='\n')
shutil.copyfile(ROOT/'paper/PrivacyMAS.pdf',docs/'PrivacyMAS.pdf')
print('Updated site data and manuscript for',len(out),'budgets.')
