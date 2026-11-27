"""Seasonal engineering probes on real sources; never optimize validation/test."""
import time
import numpy as np
import pandas as pd
import torch
from .common import ART, DATA, HORIZONS, read_json, write_json, sha
from .data import MIMODataset, collate
from .models import build_model
from .train import features
from pivot_stage2.metrics import masked_mse

def main():
 torch.set_num_threads(2); rows=[]
 dates=[('winter','train','2020-01-15 12:00'),('summer','validation','2021-07-15 12:00'),
        ('spring_DST','test','2024-03-10 02:00'),('autumn_DST','test','2024-11-03 01:00')]
 for h in HORIZONS:
  path=ART/f'smoke/H{h}/full_pivot/seed2024/best.pt'
  saved=torch.load(path,map_location='cpu',weights_only=False)
  model=build_model(saved['binding']['model']);model.load_state_dict(saved['best_model']);model.eval()
  states={k:v.clone() for k,v in model.state_dict().items()}
  for season,split,desired in dates:
   ds=MIMODataset(DATA/'caiso_pacific',split,h,check_hashes=False)
   ix=int(np.argmin(abs(ds.naive_times[ds.starts+359]-pd.Timestamp(desired).value)))
   s=ds[ix];batch=collate([s]);begin=time.perf_counter();model.zero_grad(set_to_none=True)
   out=model(**features(batch,'cpu'));assert out.shape==(1,h,20) and torch.isfinite(out).all()
   loss=masked_mse(out,batch['y'],batch['y_mask']);loss.backward()
   assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
   flat=[d for channel in s['text_metadata'] for d in channel]
   assert flat and all(d['assumed_available_at_ns']<=s['origin_time'] for d in flat)
   rows.append({'horizon':h,'season':season,'split':split,'requested_raw_history':desired,
     'actual_raw_history':str(pd.Timestamp(s['raw_time'])),'distance_hours':abs(s['raw_time']-pd.Timestamp(desired).value)/3.6e12,
     'selection_rule':'nearest fully legal L+H window; unresolved DST hour and surrounding windows excluded',
     'sample_id':s['sample_id'],'forecast_origin_utc':pd.Timestamp(s['origin_time'],tz='UTC').isoformat(),
     'candidate_chunks':int(s['eligible_document_counts'][0]),'asof_checked':len(flat),'all_channels_forward_backward_finite':True,
     'seconds_including_backward':time.perf_counter()-begin,'optimizer_steps':0,'checkpoint_sha256':sha(path)})
  ds=MIMODataset(DATA/'caiso_pacific','test',h,verified_receipt_only=True,check_hashes=False)
  s=ds[0];assert not s['text_mask'].any() and not s['eligible_document_counts'].any()
  b=collate([s]);f=features(b,'cpu')
  with torch.inference_mode():
   empty=model(**f);numeric=model(x_num=f['x_num'],x_mask=f['x_mask'])
  assert torch.equal(empty,numeric) and torch.isfinite(empty).all()
  strict=MIMODataset(DATA/'caiso_pacific','test',h,input_policy='strict_inputs',check_hashes=False)
  st=strict[0];standard=MIMODataset(DATA/'caiso_pacific','test',h,check_hashes=False)[0]
  assert not st['x_mask'][:,[strict.channels.index('Day ahead forecast'),strict.channels.index('Hour ahead forecast')]].any()
  assert torch.equal(st['y'],standard['y']) and torch.equal(st['y_mask'],standard['y_mask'])
  with torch.inference_mode():assert torch.isfinite(model(**features(collate([st]),'cpu'))).all()
  assert all(torch.equal(v,states[k]) for k,v in model.state_dict().items())
  rows.append({'horizon':h,'zero_eligible_real_source_case':'verified_receipt_only; received_at unknown for every real bulletin',
     'natural_default_archive_gap':False,'empty_exactly_numeric':True,'strict_inputs_forward_finite_and_labels_unchanged':True,
     'weights_unchanged_by_all_probes':True,'optimizer_steps':0})
 write_json(ART/'seasonal_real_smoke.json',{'real_sources':True,'formal_training':False,'probes':rows,'total_optimizer_steps':0})
 print('Real seasonal all-channel forward/backward and receipt-only zero-text checks passed')
if __name__=='__main__':main()
