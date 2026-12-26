"""Convert letter outputs to per-episode predictions. No training or reference labels needed."""
import csv,sys
from pathlib import Path
R=Path(__file__).resolve().parent
for run in 'ab':
 with (R/(run+'.csv')).open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(['desk','episode','label'])
  for i in range(4):
   text=(Path(sys.argv[1])/f'{run}{i}.txt').read_text(encoding='utf-8-sig').strip().splitlines()
   assert len(text)==16 and all(len(s)==10 and set(s)<=set('UNP') for s in text)
   for j,c in enumerate(''.join(text)):w.writerow([i,j,'UNP'.index(c)])
