"""Extract numerical votes only. Exact upstream split and SHA256 checks."""
from pathlib import Path
import csv,json,sys,hashlib,collections
ROOT=Path(__file__).resolve().parent
REV="7ed529332cc75dfa3700ee35cbfb802d54f779a3"
DATASET="gililior/mmlu-prox-eval-predictions"
MODELS=['Qwen__Qwen3.5-27B','google__gemma-3-27b-it','meta-llama__Llama-3.3-70B-Instruct','openai__gpt-oss-120b']
if __name__=="__main__":
 cache=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'inputs'
 index=ROOT/'sources.json'
 if index.exists(): targets=json.loads(index.read_text())['files']
 else:targets={f.relative_to(cache).as_posix():None for f in sorted((cache/'mmlu_prox_en').glob('*/*.jsonl')) if f.parent.name in MODELS}
 assert len(targets)==56
 results={};keys={};count=[0]*4
 for name in targets:
  path=cache/name
  if not path.exists():
   import requests
   path.parent.mkdir(parents=True,exist_ok=True)
   r=requests.get('https://huggingface.co/datasets/'+DATASET+'/resolve/'+REV+'/'+name,timeout=180)
   r.raise_for_status();path.write_bytes(r.content)
  digest=hashlib.sha256(path.read_bytes()).hexdigest()
  if targets[name] is not None:assert targets[name]==digest
  targets[name]=digest
  model=MODELS.index(path.parent.name)
  for line in path.open('rb'):
   row=json.loads(line);doc=row['doc'];key=(doc['category'],doc['question_id'])
   assert keys.setdefault(key,row['doc_hash'])==row['doc_hash']
   gold=row['target'];vote=row['filtered_resps'][0];assert vote in list("ABCDEFGHIJ")+['[invalid]']
   assert gold in list("ABCDEFGHIJ") and int(vote==gold)==int(row['exact_match'])
   item=results.setdefault(key,[gold]+[None]*4)
   assert item[0]==gold and item[model+1] is None
   item[model+1]=vote if vote!='[invalid]' else '?'
   count[model]+=1
 assert len(results)==11759 and count==[11759]*4
 print('Matched',len(results),'items by subject, id, document hash and answer.')
 with (ROOT/'votes.csv').open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n')
  w.writerow(['subject','id','gold']+MODELS)
  for key,item in sorted(results.items()):
   w.writerow([*key,*item])
 index.write_text(json.dumps(dict(dataset=DATASET,revision=REV,files=targets),indent=2)+'\n')
