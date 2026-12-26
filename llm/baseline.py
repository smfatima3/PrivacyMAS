from pathlib import Path
import json,zipfile,random,csv,hashlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from local_inference import samples
ROOT=Path(__file__).resolve().parent

def main():
 p=ROOT.parent
 fin=zipfile.ZipFile(p/'finance.zip').read('FinancialPhraseBank-v1.0/Sentences_AllAgree.txt').decode('latin1').strip().splitlines()
 unique={}
 for i,s in enumerate(fin):
  x,y=s.rsplit('@',1)
  unique.setdefault(x,(str(i),x,['negative','neutral','positive'].index(y.strip())))
 med=json.loads((p/'pub.json').read_bytes())
 rows={'pqa':[(i,v['QUESTION']+'\nEvidence: '+' '.join(' '.join(v['CONTEXTS']).split()[-48:]),['no','maybe','yes'].index(v['final_decision'])) for i,v in sorted(med.items())], 'fpb':list(unique.values())}
 rng=random.Random(36057)
 examples={(ds,i):(idx,y,hashlib.sha256(pr.encode()).hexdigest()) for ds,i,idx,y,pr in samples(p)}
 results=[]
 for ds,r in rows.items():
  rng.shuffle(r)
  x=[v[1] for v in r];y=np.array([v[2] for v in r])
  prior=int(np.bincount(y[:64]).argmax())
  assert len({a[0] for a in r})==len(r)
  # Keep text duplicates out of the supervised training control.
  unseen=set(x[:192])
  train=[i for i in range(192,len(x)) if x[i] not in unseen]
  vec=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=2)
  features=vec.fit_transform([x[i] for i in train])
  clf=LogisticRegression(C=4,max_iter=500,random_state=0).fit(features,y[train])
  baseline=clf.predict(vec.transform(x[64:192]))
  print(ds,len(train),prior,(baseline==y[64:192]).mean())
  for i,(idx,_,label) in enumerate(r[64:192]):
   record=examples[ds,i]
   assert record[:2]==(idx,label)
   results.append([ds,i,idx,label,prior,baseline[i],len(train),record[2]])
 with (ROOT/'baselines.csv').open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n')
  w.writerow(['dataset','order','id','label','prior','tfidf','n_train','prompt_hash']);w.writerows(results)
if __name__=='__main__':main()
