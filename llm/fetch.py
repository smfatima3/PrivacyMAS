"""Download the data and two pinned quantized checkpoints. Optional for replay."""
import requests
from local_inference import root,models,checksum
def get(f,url,digest):
 f.parent.mkdir(parents=True,exist_ok=True)
 if not f.is_file():
  tmp=f.with_suffix(f.suffix+'.partial')
  with requests.get(url,stream=True,timeout=240) as r, tmp.open('wb') as out:
   r.raise_for_status()
   for block in r.iter_content(1024*1024):out.write(block)
  if checksum(tmp)!=digest:raise ValueError('source checksum changed')
  tmp.replace(f)
 if checksum(f)!=digest:raise ValueError('check file '+str(f))
 print(f.name,digest)
if __name__=='__main__':
 p=root.parent
 get(p/'pub.json','https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json','8b3276be8942ebbd77f3ddcda12c1749bf0e490045a736fd8438ee40cf37a41d')
 get(p/'finance.zip','https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip','0e1a06c4900fdae46091d031068601e3773ba067c7cecb5b0da1dcba5ce989a6')
 for key,prefix in {'qwen':'Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/',
                    'smol':'bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/1f03464768bfcc0319fc50da8ff5fb20b6417ba2/'}.items():
  name,_,sha=models[key]
  get(p/'cache'/name,'https://huggingface.co/'+prefix+name,sha)
