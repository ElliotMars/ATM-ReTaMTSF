"""Bounded eight-process CPU encoding of immutable monthly unique segments."""
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import multiprocessing as mp
import numpy as np
from .common import DATA,ART,read_json,write_json,sha,new_directory,seal,verify
_ENCODER=None

def initialize():
 global _ENCODER
 from .encoding import Encoder
 _ENCODER=Encoder()

def encode_part(number):
 part=DATA/'nws_parts'/f'part_{number:03d}';destination=DATA/'embedding_parts'/f'part_{number:03d}'
 if (destination/'_SUCCESS.json').exists():
  r=verify(destination)
  assert r['source_templates_sha256']==sha(part/'templates.jsonl')
  return number,r['vectors'],0.0
 rows=[json.loads(x) for x in (part/'templates.jsonl').read_text().splitlines()]
 started=time.perf_counter();vectors=_ENCODER.encode([x['text'] for x in rows]);ids=np.array([x['id'] for x in rows],np.int64)
 assert np.isfinite(vectors).all() and vectors.shape==(len(rows),384)
 with new_directory(destination):
  np.save(destination/'embeddings.npy',vectors);np.save(destination/'template_ids.npy',ids)
  write_json(destination/'encoder.json',_ENCODER.meta)
  seal(destination,{'vectors':len(rows),'source_templates_sha256':sha(part/'templates.jsonl'),'seconds':time.perf_counter()-started})
 return number,len(rows),time.perf_counter()-started

def main(follow=False,workers=8):
 assert read_json(ART/'encoder_acceptance.json')['cosine_min_vs_original_torch_fp32']>.9999
 (DATA/'embedding_parts').mkdir(parents=True,exist_ok=True)
 finished=set();pending={}
 with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=initialize) as pool:
  while True:
   parts=sorted((DATA/'nws_parts').glob('part_*/_SUCCESS.json'))
   for p in parts:
    n=int(p.parent.name.split('_')[1])
    if n not in finished and n not in pending:
     pending[n]=pool.submit(encode_part,n)
   if pending:
    done,_=wait(list(pending.values()),timeout=10,return_when=FIRST_COMPLETED)
    for f in done:
     n,count,seconds=f.result();finished.add(n);pending.pop(n)
     print('Encoded',n,count,'seconds',round(seconds,2),flush=True)
   status={'parts_finished':len(finished),'parts_pending':len(pending),'workers':workers,'precision':'frozen FP32 ONNX'}
   write_json(ART/'embedding_progress.json',status)
   if (ART/'text_segmentation_complete.json').exists():
    goal=read_json(ART/'text_segmentation_complete.json')['batches']
    if len(finished)==goal:break
   if not follow and not pending:break
   if not pending:time.sleep(5)
 print('Embedding worker finished',len(finished),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--follow',action='store_true');p.add_argument('--workers',type=int,default=8);a=p.parse_args();main(a.follow,a.workers)
