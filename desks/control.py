"""Supervised baseline trained on unused texts only."""
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
import zipfile,hashlib,sys,csv
root=Path(__file__).resolve().parent
def table(f):
 with f.open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
source=Path(sys.argv[1])
assert hashlib.sha256(source.read_bytes()).hexdigest()=='0e1a06c4900fdae46091d031068601e3773ba067c7cecb5b0da1dcba5ce989a6'
cases=table(root/'cases.csv')
skip={int(r['source_id']) for r in cases}
for p in ('text/scores.csv','llm/baselines.csv'):
 skip.update(int(r['id']) for r in table(root.parent/p) if r['dataset']=='fpb')
assert len(skip)==832
lines=zipfile.ZipFile(source).read('FinancialPhraseBank-v1.0/Sentences_AllAgree.txt').decode('latin1').strip().splitlines()
docs={};unique={}
for j,row in enumerate(lines):
 x,y=row.rsplit('@',1);docs[j]=x
 unique.setdefault(x,(j,['neutral','negative','positive'].index(y.strip())))
train=[(x,k) for x,(j,k) in unique.items() if j not in skip]
assert len(train)==1427
vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
x=vec.fit_transform([t[0] for t in train])
model=LogisticRegression(C=4,random_state=0,max_iter=500).fit(x,[t[1] for t in train])
out=model.predict(vec.transform([docs[int(r['source_id'])] for r in cases]))
with (root/'tfidf.csv').open('w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['desk','episode','label'])
 for r,y in zip(cases,out):w.writerow([r['desk'],r['episode'],y])
