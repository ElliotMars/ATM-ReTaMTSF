"""Frozen FP32 MiniLM via official ONNX graph; complete <=128-token chunks."""
import sys,time
import numpy as np
from .common import ROOT,DATA,ART,read_json,sha,write_json

class Encoder:
 def __init__(self):
  sys.path.insert(0,str(DATA/'runtime'))
  import onnxruntime as ort
  from transformers import AutoTokenizer
  source=read_json(ART/'onnx_model_source.json');assert sha(source['path'])==source['sha256']
  opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
  opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
  self.session=ort.InferenceSession(source['path'],sess_options=opts,providers=['CPUExecutionProvider'])
  self.tokenizer=AutoTokenizer.from_pretrained(ROOT/'dataset/PIVOT/stage2_v1/stocknet/text/minilm',local_files_only=True)
  self.inputs=[x.name for x in self.session.get_inputs()]
  self.meta={'name':'sentence-transformers/all-MiniLM-L6-v2','commit':'1110a243fdf4706b3f48f1d95db1a4f5529b4d41','onnx_sha256':source['sha256'],
   'runtime':ort.__version__,'precision':'FP32, no INT8/bfloat16 approximation','max_tokens':128,'dimension':384,'pooling':'attention-mask mean then L2','frozen':True}
 def encode(self,texts):
  rows=[]
  for i in range(0,len(texts),128):
   tokens=self.tokenizer(texts[i:i+128],padding=True,truncation=False,return_tensors='np')
   assert tokens['input_ids'].shape[1]<=128,'Text segmentation failed; no silent truncation'
   feed={k:tokens[k].astype(np.int64) for k in self.inputs}
   hidden=self.session.run(None,feed)[0].astype(np.float32);mask=tokens['attention_mask'][...,None].astype(np.float32)
   pooled=(hidden*mask).sum(1)/mask.sum(1).clip(1)
   rows.append(pooled/np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-12))
  return np.concatenate(rows).astype(np.float32) if rows else np.empty((0,384),np.float32)

if __name__=='__main__':
 import json
 from pivot_stage2.encoding import TextEncoder
 e=Encoder();part=next((DATA/'nws_parts').glob('part_*/templates.jsonl'))
 texts=[json.loads(x)['text'] for x in part.read_text().splitlines()[:256]]
 t=time.perf_counter();out=e.encode(texts);elapsed=time.perf_counter()-t
 import torch
 torch.set_num_threads(4);reference=TextEncoder(ROOT/'dataset/PIVOT/stage2_v1/stocknet/text').encode(texts)
 cosine=(out*reference).sum(1)
 assert cosine.min()>.9999
 write_json(ART/'encoder_acceptance.json',{'encoder':e.meta,'real_NWS_chunks':len(texts),'seconds':elapsed,'cosine_min_vs_original_torch_fp32':float(cosine.min()),
   'cosine_mean':float(cosine.mean()),'outputs_all_finite':bool(np.isfinite(out).all()),'int8_and_bfloat16_benchmarks_not_used':True})
 print('FP32 ONNX encoder accepted',len(texts),elapsed,float(cosine.min()),flush=True)
