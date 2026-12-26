"""Run from this folder after fetching public files into .. (see README).
Store no prompts, only public IDs, gold labels and probabilities."""
import os, pathlib, random, json, zipfile, sys, time, csv
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['OMP_NUM_THREADS']='2'
os.environ['USE_TF']='0'
os.environ['USE_FLAX']='0'
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
torch.set_num_threads(2)
p=pathlib.Path('..')
if not (p/"model/model.safetensors").is_file(): raise FileNotFoundError("Run fetch.py from the text folder first.")
t=time.monotonic()
tok=AutoTokenizer.from_pretrained(p/'model',local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(p/'model',local_files_only=True,torch_dtype=torch.float32,attn_implementation='sdpa').eval()
print('loaded',time.monotonic()-t,torch.backends.quantized.supported_engines,flush=True)
print('ready',time.monotonic()-t,flush=True)
def enc(x):return tok.encode(x,add_special_tokens=False)
def examples():
 med=json.loads((p/'pub.json').read_bytes())
 fin=zipfile.ZipFile(p/'finance.zip').read('FinancialPhraseBank-v1.0/Sentences_AllAgree.txt').decode('latin1').strip().splitlines()
 unique={}
 for i,s in enumerate(fin):
  x,y=s.rsplit('@',1)
  if x not in unique: unique[x]=(str(i),x,y.strip())
 rows=[[ (k,' '.join(v['CONTEXTS']),v['final_decision'],v['QUESTION']) for k,v in sorted(med.items())],[(i,x,y,'') for i,x,y in unique.values()]]
 rng=random.Random(36057)
 for r in rows:rng.shuffle(r)
 for j in range(min(map(len,rows))):
  for a in [1,0]:
   i,x,y,question=rows[a][j]
   labels=['negative','neutral','positive'] if a else ['no','maybe','yes']
   before=('Classify financial sentiment as negative, neutral or positive.\nText: ' if a else 'Answer this research question with no, maybe or yes.\nQuestion: '+question+'\nEvidence: ')
   suffix='\nSentiment:' if a else '\nAnswer:'
   start=enc('<|im_start|>user\n'+before)
   end=enc(suffix+'<|im_end|>\n<|im_start|>assistant\n')
   tokens=enc(x)[:(128 if a else 384)]
   ids=[enc(s) for s in labels]; assert all(len(v)==1 for v in ids),ids
   inputs=[start+v+end for v in [tokens[len(tokens)*k//4:len(tokens)*(k+1)//4] for k in range(4)]+[tokens,[]]]
   yield ['fpb' if a else 'pqa',j,i,labels.index(y),len(tokens)],inputs,[v[0] for v in ids]
@torch.inference_mode()
def batch(seqs,ids):
 n=max(map(len,seqs))
 x=torch.tensor([s+[tok.pad_token_id]*(n-len(s)) for s in seqs])
 h=model.model(input_ids=x,use_cache=False).last_hidden_state[torch.arange(len(seqs)),[len(s)-1 for s in seqs]]
 return torch.softmax(h@model.lm_head.weight[ids].T,dim=-1).tolist()
dest=pathlib.Path('scores.csv')
skip=sum(1 for _ in open(dest))-1 if dest.exists() and dest.stat().st_size else 0
cap=int(sys.argv[1]) if len(sys.argv)>1 else 64
with open(dest,'a',newline='') as f:
 w=csv.writer(f)
 if not skip:w.writerow(['dataset','order','id','label','length']+[f'{a}_{c}' for a in ['agent1','agent2','agent3','agent4','full','empty'] for c in range(3)])
 for n,(row,inputs,ids) in enumerate(examples()):
  if n<skip: continue
  if n>=2*cap:break
  out=batch(inputs[:4]+inputs[5:],ids);out.insert(4,batch(inputs[4:5],ids)[0])
  w.writerow(row+sum(out,[]));f.flush()
  if n<4 or n%8==7:print(n+1,row,time.monotonic()-t,flush=True)
