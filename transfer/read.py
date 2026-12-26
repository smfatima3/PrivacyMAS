"""Four isolated site readers. One private note at a time, no tools or other sites' inputs."""
from pathlib import Path
import argparse,csv,hashlib,json,os,socket,subprocess,time
from itertools import product
import requests
ROOT=Path(__file__).resolve().parent
LABELS='ABCD'
WEIGHTS={
 'small':('Qwen/Qwen2.5-1.5B-Instruct-GGUF','91cad51170dc346986eccefdc2dd33a9da36ead9','qwen2.5-1.5b-instruct-q4_k_m.gguf','6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e'),
 'qwen':('bartowski/Qwen2.5-3B-Instruct-GGUF','f302c64a2269a69fb27b2f9473b362f5bb8e78d8','Qwen2.5-3B-Instruct-Q4_K_M.gguf','9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94'),
 'phi':('bartowski/Phi-3.5-mini-instruct-GGUF','6d70da17e749a471ccb62ade694486011a75cda3','Phi-3.5-mini-instruct-Q4_K_M.gguf','e4165e3a71af97f1b4820da61079826d8752a2088e313af0c7d346796c38eff5')}
SITES=['Boston','Atlanta','Portland','Houston']
TEXT=[
 ['open, dry','open, traces','closed, rain','closed, downpour'],
 ['available','light drizzle, available','rain prevents work','too wet to operate'],
 ['full access','access permitted despite mist','no access due to rain','no access, heavy rain'],
 ['dry; ready','still ready','rain delay; unavailable','storm closure']]
INSTRUCTIONS="""You are a local scheduling agent. Read only your site's private note. Identify when work can proceed. Respond with the single letter that exactly matches availability.
A = both days available
B = only Tuesday available
C = only Wednesday available
D = neither day available

Tuesday: available. Wednesday: closed.
Answer: B
Tuesday: cannot work. Wednesday: ready.
Answer: C
Tuesday: clear. Wednesday: open.
Answer: A
Tuesday: closed. Wednesday: closed.
Answer: D

"""
def prompt(model,i,a,b):
 day1='Tuesday: '+TEXT[i][a]+'.'
 day2='Wednesday: '+TEXT[i][b]+'.'
 feed=SITES[i]+' site. '+(day1+' '+day2 if i!=2 else day2+' '+day1)
 message=INSTRUCTIONS+feed+'\nAnswer:'
 if model=='phi':return '<|user|>\n'+message+'<|end|>\n<|assistant|>\n'
 return '<|im_start|>user\n'+message+'<|im_end|>\n<|im_start|>assistant\n'
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def acquire(model,cache,fetch):
 repo,rev,name,digest=WEIGHTS[model];p=cache/name
 if not p.exists() and fetch:
  cache.mkdir(parents=True,exist_ok=True)
  url='https://huggingface.co/'+repo+'/resolve/'+rev+'/'+name
  tmp=p.with_suffix('.part')
  with requests.get(url,stream=True,timeout=240) as r,tmp.open('wb') as out:
   r.raise_for_status()
   for block in r.iter_content(2**20):out.write(block)
  if sha(tmp)!=digest:raise ValueError('Download checksum mismatch')
  tmp.replace(p)
 if sha(p)!=digest:raise ValueError('Weight checksum mismatch')
 return p
def run(model,args):
 path=acquire(model,args.cache,args.fetch)
 dest=ROOT/(model+'.csv')
 seen=set()
 if dest.exists():
  with dest.open() as f:
   for row in csv.DictReader(f):
    key=tuple(int(row[k]) for k in ['site','day1','day2'])
    assert hashlib.sha256(prompt(model,*key).encode()).hexdigest()==row['prompt_sha256']
    assert key not in seen
    seen.add(key)
 if len(seen)==64:return
 with socket.socket() as sock:
  sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
 url='http://127.0.0.1:'+str(port)
 session=requests.Session();session.trust_env=False
 def post(endpoint,params):
  r=session.post(url+'/'+endpoint,json=params,timeout=300)
  if not r.ok:raise RuntimeError(r.text[:200])
  return r.json()
 cmd=[str(args.server),'-m',str(path),'--host','127.0.0.1','--port',str(port),'-t','2','-tb','2','-np','1','-c','512','--no-warmup','--no-webui']
 with (args.cache/(model+'-reader.log')).open('w') as log:
  proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  try:
   for _ in range(450):
    if proc.poll() is not None:raise RuntimeError('local server failed')
    try:
     if session.get(url+'/health',timeout=2).ok:break
    except requests.RequestException:pass
    time.sleep(1)
   else:raise TimeoutError('local server failed to start')
   ids=[post('tokenize',dict(content=c,add_special=False))['tokens'] for c in LABELS]
   print(model,ids,flush=True)
   assert all(len(ls)==1 for ls in ids)
   start=time.monotonic()
   with dest.open('a',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    if not seen:w.writerow(['site','day1','day2','prompt_sha256','A','B','C','D','prediction'])
    for key in product(range(4),repeat=3):
     if key in seen:continue
     message=prompt(model,*key)
     res=post('completion',dict(prompt=message,n_predict=1,cache_prompt=True,temperature=1,top_k=0,top_p=1,min_p=0,repeat_penalty=1.,seed=70021,logit_bias=[[ls[0],50.] for ls in ids],n_probs=4,post_sampling_probs=True))
     top=res['completion_probabilities'][0]['top_probs']
     probs={a['id']:a['prob'] for a in top}
     vec=[probs[t[0]] for t in ids]
     z=sum(vec)
     assert not res.get('truncated',False) and abs(z-1)<1e-4
     w.writerow([*key,hashlib.sha256(message.encode()).hexdigest(),*[v/z for v in vec],vec.index(max(vec))])
     f.flush();seen.add(key)
     if len(seen)%8==0 or len(seen)<=2:print(model,len(seen),round(time.monotonic()-start,1),'seconds',flush=True)
  finally:
   proc.terminate()
   try:proc.wait(timeout=15)
   except subprocess.TimeoutExpired:proc.kill()
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--model',choices=[*WEIGHTS,'all'],default='all')
 parser.add_argument('--cache',type=Path,default=ROOT.parent/'cache')
 parser.add_argument('--server',type=Path,required=True)
 parser.add_argument('--fetch',action='store_true')
 args=parser.parse_args()
 for key in (WEIGHTS if args.model=='all' else [args.model]):run(key,args)
