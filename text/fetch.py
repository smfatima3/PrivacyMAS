"""Fetch public sources for optional full FP32 inference. Run in text/."""
from pathlib import Path
import requests,hashlib
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(dest,url,sha=None):
 p=Path('..')/dest
 p.parent.mkdir(parents=True,exist_ok=True)
 if not p.is_file():
  tmp=p.with_suffix(p.suffix+'.partial')
  with requests.get(url,stream=True,timeout=120) as r, tmp.open('wb') as f:
   r.raise_for_status()
   for b in r.iter_content(1024*1024):f.write(b)
  if sha is not None:assert digest(tmp)==sha,'source checksum changed'
  tmp.replace(p)
 if sha is not None:assert digest(p)==sha,'source checksum changed'
 print(p,digest(p))
get('pub.json','https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json','8b3276be8942ebbd77f3ddcda12c1749bf0e490045a736fd8438ee40cf37a41d')
get('finance.zip','https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip','0e1a06c4900fdae46091d031068601e3773ba067c7cecb5b0da1dcba5ce989a6')
prefix='https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/'
for file in ['config.json','generation_config.json','LICENSE','merges.txt','tokenizer.json','tokenizer_config.json','vocab.json','model.safetensors']:
 get('model/'+file,prefix+file,'fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe' if file.endswith('safetensors') else None)
