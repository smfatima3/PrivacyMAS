"""Rebuild four nonoverlapping, label-blind news feeds and archive public IDs only."""
import csv,hashlib,zipfile,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def build(source,out):
 assert hashlib.sha256(source.read_bytes()).hexdigest()=='0e1a06c4900fdae46091d031068601e3773ba067c7cecb5b0da1dcba5ce989a6'
 lines=zipfile.ZipFile(source).read('FinancialPhraseBank-v1.0/Sentences_AllAgree.txt').decode('latin-1').strip().splitlines()
 seen={}
 for j,line in enumerate(lines):
  x,y=line.rsplit('@',1)
  seen.setdefault(x,(j,y.strip()))
 excluded=set()
 for path in (ROOT.parent/'text/scores.csv',ROOT.parent/'llm/baselines.csv'):
  with path.open() as f:excluded.update(int(row['id']) for row in csv.DictReader(f) if row['dataset']=='fpb')
 assert len(excluded)==192
 cases=[(j,x,y) for x,(j,y) in seen.items() if j not in excluded]
 random.Random(4309127).shuffle(cases)
 assert len(cases)==2067
 out.mkdir(exist_ok=True,parents=True)
 rows=[];digests=[]
 for i in range(4):
  docs=[]
  for t in range(160):
   j,x,y=cases[4*t+i]
   rows.append((i,t,'fit' if t<32 else 'test',j,hashlib.sha256(x.encode()).hexdigest(),['neutral','negative','positive'].index(y)))
   docs.append(f'{t:03d} {x}')
  feed=('\n'.join(docs)+'\n').encode()
  (out/f'desk{i}.txt').write_bytes(feed)
  digests.append(hashlib.sha256(feed).hexdigest())
 with (ROOT/'cases.csv').open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(['desk','episode','split','source_id','text_digest','truth']);w.writerows(rows)
 (ROOT/'feeds.sha256').write_text(''.join(f'{d}  desk{i}.txt\n' for i,d in enumerate(digests)),newline='\n')
if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
