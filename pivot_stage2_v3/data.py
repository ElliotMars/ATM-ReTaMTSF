"""CAISO last-completed-observation origins and as-of-first NWS retrieval."""
from functools import lru_cache
from collections import OrderedDict
from pathlib import Path
import json,sqlite3
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from pivot_stage2.data import causal_fill,loader,collate,HorizonSampler
from .common import DATA,HOUR,TZS,digest,sha,read_json,verify

class NWSStore:
 def __init__(self,directory):
  self.directory=Path(directory);self.binding=verify(directory);self.meta=read_json(self.directory/'manifest.json')
  for name in ('issued','template_ids','document_indices','chunk_positions','office_indices','doc_times','doc_counts','doc_offices','embeddings','queries','region_weights','doc_embedding_prefix','doc_count_prefix'):
   setattr(self,name,np.load(self.directory/(name+'.npy'),mmap_mode='r'))
  self.db=sqlite3.connect('file:'+str(self.directory/'archive.sqlite')+'?mode=ro',uri=True)
  self.db.execute('PRAGMA query_only=ON');self.semantic_cache=OrderedDict()
 @lru_cache(maxsize=8192)
 def document(self,index):return json.loads(self.db.execute('SELECT metadata FROM documents WHERE id=?',(int(index),)).fetchone()[0])
 @lru_cache(maxsize=16384)
 def template(self,index):return self.db.execute('SELECT text FROM templates WHERE id=?',(int(index),)).fetchone()[0]
 def eligible_bounds(self,origin,lag_hours=3,window_days=30,verified_receipt_only=False):
  if lag_hours not in (1,3,6) or window_days<=0:raise ValueError('Frozen positive NWS policy required')
  if verified_receipt_only:return 0,0 # Actual source has no verified historical reception.
  end=origin-int(lag_hours*HOUR);start=end-int(window_days*24*HOUR)
  return int(np.searchsorted(self.issued,start,side='right')),int(np.searchsorted(self.issued,end,side='right'))
 def mean_embedding(self,origin,lag_hours,window_days):
  cutoff=origin-int(lag_hours*HOUR);lower=cutoff-int(window_days*24*HOUR)
  lo=int(np.searchsorted(self.doc_times,lower,side='right'));hi=int(np.searchsorted(self.doc_times,cutoff,side='right'))
  count=int(self.doc_count_prefix[hi]-self.doc_count_prefix[lo])
  return ((self.doc_embedding_prefix[hi]-self.doc_embedding_prefix[lo])/max(count,1)).astype(np.float32)
 def semantic_scores(self,bin_id,template_ids):
  # Called only after eligibility; cached scalar products remain pure content
  # functions and are read only for the CURRENT legal template IDs.
  if bin_id not in self.semantic_cache:
   if len(self.semantic_cache)>=8:self.semantic_cache.popitem(last=False)
   self.semantic_cache[bin_id]={}
  cache=self.semantic_cache[bin_id];self.semantic_cache.move_to_end(bin_id)
  missing=[int(x) for x in template_ids if int(x) not in cache]
  if missing:
   result=self.queries[:,bin_id]@self.embeddings[missing].T
   for j,idx in enumerate(missing):cache[idx]=result[:,j].copy()
  return np.stack([cache[int(x)] for x in template_ids],axis=1)
 def trace(self,index,origin,lag_hours):
  idx=int(index);doc=self.document(self.document_indices[idx]);available=int(self.issued[idx]+lag_hours*HOUR)
  assert available<=origin
  return {'chunk_id':doc['document_id']+':'+str(int(self.chunk_positions[idx])),'parent_document_id':doc['document_id'],
    'source_product_id':doc['source_product_id'],'issued_at_ns':int(self.issued[idx]),'assumed_available_at_ns':available,
    'received_at':None,'origin_ns':int(origin),'asof_legal':True,'availability_policy':f'WMO_issue_plus_{lag_hours}h_assumption',
    'office':doc['office'],'pil':doc['pil'],'revision':doc['revision'],'raw_body_sha256':doc['raw_body_sha256'],
    'archive_sha256':doc['archive_sha256'],'source_member':doc['source_member'],'source_url':doc['source_url'],
    'text':self.template(self.template_ids[idx]),'strict_verified_receipt':False}

@lru_cache(maxsize=2)
def shared_store(directory):return NWSStore(directory)

def query_bin(history,mask,channels,scaler):
 def mean(name,sl):
  j=channels.index(name);v=history[sl,j][mask[sl,j]]
  return float(v.mean()) if len(v) else None
 demand=mean('Current demand',slice(-24,None));previous=mean('Current demand',slice(-48,-24));j=channels.index('Current demand')
 dref=scaler['mean'][j];dscale=scaler['scale'][j]
 level=0 if demand is not None and demand<dref-.5*dscale else 2 if demand is not None and demand>dref+.5*dscale else 1
 delta=demand-previous if demand is not None and previous is not None else 0
 trend=0 if delta< -500 else 2 if delta>500 else 1
 solar=mean('SOLAR',slice(-6,None));wind=mean('WIND',slice(-6,None));recent=mean('Current demand',slice(-6,None))
 sb=int(solar is not None and recent is not None and solar>.1*max(recent,1));wb=int(wind is not None and recent is not None and wind>.08*max(recent,1))
 values=history[-24:,j][mask[-24:,j]];vol=float(values.std()) if len(values)>1 else 0;vb=int(vol>.5*dscale)
 index=((((level*3+trend)*2+sb)*2+wb)*2+vb)
 return index,{'historical_demand_MW':demand,'demand_change_MW':delta,'historical_solar_MW':solar,'historical_wind_MW':wind,'demand_volatility_MW':vol,
    'temperature_load_pressure':'query relevance hypothesis, not an observed temperature claim','uses_future_y':False}

class Retriever:
 def __init__(self,store,strategy='semantic_temporal',top_k=4,temporal_weight=.2,lag_hours=3,seed=2024,window_days=30,verified_receipt_only=False):
  if strategy not in ('none','missing','mean','latest','semantic','semantic_temporal','random','shuffled'):raise ValueError('Unknown strategy')
  if top_k<1:raise ValueError('Positive top_k required')
  store.eligible_bounds(0,lag_hours,window_days,verified_receipt_only)
  self.store,self.strategy,self.top_k,self.temporal_weight,self.lag_hours,self.seed,self.window_days,self.verified=store,strategy,top_k,temporal_weight,lag_hours,seed,window_days,verified_receipt_only
  self.cache={}
 def get(self,history,mask,origin,channels,scaler):
  s=self.store;bin_id,stats=query_bin(history,mask,channels,scaler)
  lo,hi=s.eligible_bounds(origin,self.lag_hours,self.window_days,self.verified)
  shape=(len(channels),self.top_k);vectors=np.zeros((*shape,384),np.float32);valid=np.zeros(shape,bool);timing=np.zeros((*shape,3),np.float32);traces=[[] for _ in channels]
  pool=digest([s.binding['artifacts'],lo,hi])
  if hi==lo or self.strategy in ('none','missing'):return vectors,valid,timing,traces,hi-lo,pool
  available=s.issued[lo:hi]+int(self.lag_hours*HOUR);assert np.all(available<=origin)
  age=(origin-available)/HOUR
  if self.strategy=='mean':
   vectors[:,0]=s.mean_embedding(origin,self.lag_hours,self.window_days);valid[:,0]=True
   timing[:,0,0]=float(age.mean()/720);timing[:,0,1]=s.region_weights[:,s.office_indices[lo:hi]].mean(1)
   trace={'chunk_id':'pooled_'+pool,'legal_candidate_count':hi-lo,'max_assumed_available_at_ns':int(available[-1]),'origin_ns':int(origin),'asof_legal':True,'pool_sha256':pool,'query':stats}
   return vectors,valid,timing,[[trace] for _ in channels],hi-lo,pool
  key=(int(origin),int(bin_id))
  if key in self.cache:ids,scores=self.cache[key]
  else:
   ids=np.full(shape,-1,np.int64);scores=np.zeros(shape,np.float32);candidates=np.arange(lo,hi,dtype=np.int64)
   if self.strategy in ('semantic','semantic_temporal','shuffled'):
    unique,inverse=np.unique(s.template_ids[lo:hi],return_inverse=True)
    semantics=s.semantic_scores(bin_id,unique)[:,inverse]
   for c,channel in enumerate(channels):
    if self.strategy=='latest':score=-age
    elif self.strategy=='random':score=np.random.default_rng(int(digest([self.seed,origin,c])[:16],16)).random(hi-lo)
    else:
     score=semantics[c]+.05*s.region_weights[c,s.office_indices[lo:hi]]
     if self.strategy in ('semantic_temporal','shuffled'):score=score+self.temporal_weight*np.exp(-age/72)
    order=np.lexsort((candidates,-score))[:self.top_k];ids[c,:len(order)]=candidates[order];scores[c,:len(order)]=score[order]
   if self.strategy=='shuffled':
    perm=np.random.default_rng(int(digest([self.seed,origin,'shuffle'])[:16],16)).permutation(len(channels));ids,scores=ids[perm],scores[perm]
   self.cache[key]=(ids,scores)
  for c in range(len(channels)):
   selected=ids[c][ids[c]>=0];n=len(selected);vectors[c,:n]=s.embeddings[s.template_ids[selected]];valid[c,:n]=True
   timing[c,:n,0]=(origin-s.issued[selected]-self.lag_hours*HOUR)/HOUR/720;timing[c,:n,1]=s.region_weights[c,s.office_indices[selected]]
   for k,index in enumerate(selected):
    row=s.trace(index,origin,self.lag_hours);timing[c,k,2]=float(bool(row['revision']))
    traces[c].append({**row,'score':float(scores[c,k]),'query':stats})
  return vectors,valid,timing,traces,hi-lo,pool

class MIMODataset(Dataset):
 def __init__(self,directory,split,horizon,strategy='semantic_temporal',top_k=4,temporal_weight=.2,lag_hours=3,seed=2024,check_hashes=True,
    nws_directory=None,input_policy='benchmark',common_sensitivity=False,verified_receipt_only=False,window_days=30):
  self.directory=Path(directory);self.bundle=verify(directory) if check_hashes else read_json(self.directory/'_SUCCESS.json');self.meta=read_json(self.directory/'manifest.json')
  if input_policy not in ('benchmark','strict_inputs'):raise ValueError('Unknown numerical information permission')
  if split not in ('train','validation','test') or horizon not in self.meta['horizons']:raise ValueError('Unknown split/horizon')
  self.split,self.horizon,self.lookback,self.channels,self.input_policy=split,horizon,360,self.meta['channels'],input_policy
  a=np.load(self.directory/(split+'.npz'));self.values,self.raw_values,self.mask,self.observed=a['values'],a['raw_values'],a['mask'],a['raw_observed_mask']
  self.times,self.naive_times=a['times'],a['naive_times'];self.starts=np.load(self.directory/f'{split}_H{horizon}_starts.npy')
  if common_sensitivity:
   common=self.starts
   for tz in TZS:common=np.intersect1d(common,np.load(self.directory.parent/('caiso_'+tz)/f'{split}_H{horizon}_starts.npy'))
   self.starts=common
  self.store=shared_store(str(Path(nws_directory or DATA/'nws').resolve()));self.retriever=Retriever(self.store,strategy,top_k,temporal_weight,lag_hours,seed,window_days,verified_receipt_only)
  self.sample_binding=digest([self.meta['source_n2_success_sha256'],split,horizon])
 def __len__(self):return len(self.starts)
 def __getitem__(self,item):
  start=int(self.starts[item]);stop=start+360;physical=int(self.times[stop-1]);completed=physical+5*60*10**9;origin=completed+10*60*10**9
  first=int(self.times[stop]);assert physical<completed<=origin<first+15*60*10**9 and origin<first
  mask=self.mask[start:stop].copy()
  if self.input_policy=='strict_inputs':
   mask &= self.observed[start:stop]
   mask[:,[self.channels.index('Day ahead forecast'),self.channels.index('Hour ahead forecast')]]=False
  vectors,tmask,timing,trace,count,pool=self.retriever.get(self.raw_values[start:stop],mask,origin,self.channels,self.meta['scaler'])
  ym=self.mask[stop:stop+self.horizon];y=np.where(ym,self.values[stop:stop+self.horizon],0).astype(np.float32)
  return {'x_num':torch.from_numpy(causal_fill(self.values[start:stop],mask)),'x_mask':torch.from_numpy(mask),'y':torch.from_numpy(y),'y_mask':torch.from_numpy(ym.copy()),
   'raw_time':int(self.naive_times[stop-1]),'physical_utc_time':physical,'history_end_time':completed,'last_observation_available_at':origin,'forecast_origin':origin,
   'origin_time':origin,'origin_utc_ns':origin,'numeric_time':int(self.naive_times[stop-1]),'first_target_time':first,'first_target_available_time':first+15*60*10**9,
   'first_target_available_time_policy':'observation completion plus latency assumption; forecast-field publication remains unknown','forecast_fields_publication_verified':False,
   'target_times':torch.from_numpy(self.times[stop:stop+self.horizon].copy()),'channel_ids':torch.arange(len(self.channels)),
   'text_embeddings':torch.from_numpy(vectors),'text_mask':torch.from_numpy(tmask),'text_time_features':torch.from_numpy(timing),'text_metadata':trace,
   'eligible_document_counts':torch.full((len(self.channels),),count,dtype=torch.long),'legal_text_pool_sha256':pool,'sample_id':digest([self.sample_binding,start])}
