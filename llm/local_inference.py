"""Inference with local llama.cpp b8100 server. No outbound requests except local endpoints.
Usage: python local_inference.py --server /path/llama-server --weights /path/weights --data /path/inputs
"""
import argparse,os,time,json,csv,zipfile,hashlib,random,subprocess,sys,socket,math
from pathlib import Path
import requests
root=Path(__file__).resolve().parent
models={'qwen':('qwen2.5-1.5b-instruct-q4_k_m.gguf',1117320736,'6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e'),
'smol':('SmolLM2-1.7B-Instruct-Q4_K_M.gguf',1055609824,'77665ea4815999596525c636fbeb56ba8b080b46ae85efef4f0d986a139834d7')}
def checksum(f):
 with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def samples(p):
 med=json.loads((p/'pub.json').read_bytes())
 fin=zipfile.ZipFile(p/'finance.zip').read('FinancialPhraseBank-v1.0/Sentences_AllAgree.txt').decode('latin1').strip().splitlines()
 unique={}
 for i,s in enumerate(fin):
  x,y=s.rsplit('@',1)
  if x not in unique:unique[x]=(str(i),x,y.strip())
 rows=[[ (k,' '.join(v['CONTEXTS']),v['final_decision'],v['QUESTION']) for k,v in sorted(med.items())],[(i,x,y,'') for i,x,y in unique.values()]]
 rng=random.Random(36057)
 for r in rows:rng.shuffle(r)
 # Disjoint extension of the previously scored 64 records. Fixed, no outcome filtering.
 for ds,items in [('fpb',rows[1]),('pqa',rows[0])]:
  finance=ds=='fpb'
  labels=['negative','neutral','positive'] if finance else ['no','maybe','yes']
  instruction=('Classify the financial effect of each news item on the company. A = negative (loss or decline), B = neutral (no clear impact), C = positive (growth or benefit).'
   if finance else 'Does the abstract evidence support a yes answer to the question? A = no, B = maybe or inconclusive, C = yes.')
  def content(x,q):return x if finance else q+'\nEvidence: '+' '.join(x.split()[-48:])
  demos=[]
  for klass in labels:
   ID,x,y,q=next(row for row in items[:64] if row[2]==klass)
   demos.append(content(x,q)+'\nAnswer: '+'ABC'[labels.index(y)])
  prefix='<|im_start|>system\nYou are a careful classifier. Return just A, B, or C.<|im_end|>\n<|im_start|>user\n'+instruction+'\n\n'+'\n\n'.join(demos)+'\n\n'
  for order,(i,x,y,q) in enumerate(items[64:192]):
   prompt=prefix+content(x,q)+'\nAnswer:<|im_end|>\n<|im_start|>assistant\n'
   yield ds,order,i,labels.index(y),prompt
def score(model,args):
 path=args.weights/models[model][0]
 assert path.stat().st_size==models[model][1] and checksum(path)==models[model][2]
 dest=root/(model+'.csv')
 seen={(r['dataset'],int(r['order'])) for r in csv.DictReader(dest.open())} if dest.exists() else set()
 with socket.socket() as sock:
  sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
 session=requests.Session();session.trust_env=False
 url=f'http://127.0.0.1:{port}'
 cmd=[str(args.server),'-m',str(path),'--host','127.0.0.1','--port',str(port),'-t','2','-tb','2','-np','1','-c','1536','--no-warmup','--no-webui','--no-mmap'] if args.no_mmap else [str(args.server),'-m',str(path),'--host','127.0.0.1','--port',str(port),'-t','2','-tb','2','-np','1','-c','1536','--no-warmup','--no-webui']
 with (root/(model+'.log')).open('w') as log:
  proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  try:
   for _ in range(300):
    if proc.poll() is not None:raise RuntimeError('server failed, see log')
    try:
     if session.get(url+'/health',timeout=1).ok:break
    except requests.RequestException:pass
    time.sleep(1)
   else:raise TimeoutError()
   ids=[session.post(url+'/tokenize',json={'content':k,'add_special':False}).json()['tokens'] for k in 'ABC']
   assert all(len(i)==1 for i in ids),ids
   start=time.monotonic()
   with open(dest,'a',newline='') as f:
    w=csv.writer(f)
    if dest.stat().st_size==0:w.writerow(['dataset','order','id','label','a','b','c','prompt_hash'])
    for ds,j,i,y,prompt in samples(args.data):
     if (ds,j) in seen or j>=args.n:continue
     inp={'prompt':prompt,'cache_prompt':True,'n_predict':1,'logit_bias':[[i[0],50.] for i in ids],'temperature':1,'top_k':0,'top_p':1,'min_p':0,'n_probs':3,'post_sampling_probs':True,'seed':7045,'repeat_penalty':1.0}
     reply=session.post(url+'/completion',json=inp,timeout=240)
     if not reply.ok:raise RuntimeError(reply.text[:300])
     res=reply.json()
     if j%16==0 or j==1:print(model,ds,j,round(time.monotonic()-start,1),res['timings'],res.get('completion_probabilities'),flush=True)
     pc=res['completion_probabilities'][0]
     pr={v['token']:v['prob'] for v in pc['top_probs']}
     assert all(k in pr for k in 'ABC'),pc
     s=sum(pr[k] for k in 'ABC')
     assert abs(s-1)<1e-4 and not res.get('truncated',False)
     w.writerow([ds,j,i,y,*[pr[k]/s for k in 'ABC'],hashlib.sha256(prompt.encode()).hexdigest()]);f.flush()
  finally:
   proc.terminate()
   try:proc.wait(timeout=10)
   except subprocess.TimeoutExpired:proc.kill()
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--data',type=Path,default=root.parent)
 p.add_argument('--weights',type=Path,default=root.parent/'cache')
 p.add_argument('--server',type=Path,default=root.parent/'cache'/'llama-server.exe')
 p.add_argument('--model',choices=list(models)+['both'],default='both')
 p.add_argument('--n',type=int,default=128)
 p.add_argument('--no-mmap',action='store_true')
 args=p.parse_args()
 for m in (models if args.model=='both' else [args.model]):score(m,args)
