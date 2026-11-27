import json,sqlite3,socket
import numpy as np
import pandas as pd
import pytest,torch
from pivot_stage2.common import ROOT,seal,write_json
from pivot_stage2.data import valid_windows
from pivot_stage2_v3.common import HOUR

@pytest.fixture(autouse=True)
def offline(monkeypatch):
 torch.set_num_threads(2)
 def no_network(*a,**k):raise AssertionError('Offline unit test attempted network access')
 monkeypatch.setattr(socket.socket,'connect',no_network)
 monkeypatch.setattr(socket,'create_connection',no_network)

@pytest.fixture
def bundle(tmp_path):
 numeric=tmp_path/'caiso_pacific';numeric.mkdir();nws=tmp_path/'nws';nws.mkdir()
 channels=json.loads((ROOT/'dataset/PIVOT/stage2_v1/caiso/manifest.json').read_text())['channels'];assert len(channels)==20
 count=750;t0=pd.Timestamp('2020-01-01',tz='UTC').value;times=t0+np.arange(count*3)*HOUR
 rng=np.random.default_rng(315);raw=rng.normal(size=(count*3,20))*100+500
 raw[:,channels.index('Current demand')]+=20000;raw[:,channels.index('SOLAR')]+=1000
 mask=np.ones(raw.shape,bool);mask[::13,-1]=False;observed=mask.copy();observed[::17,1]=False
 mean=np.where(mask[:count],raw[:count],0).sum(0)/mask[:count].sum(0)
 scale=np.sqrt((np.where(mask[:count],raw[:count]-mean,0)**2).sum(0)/mask[:count].sum(0));scale[scale==0]=1
 values=((raw-mean)/scale).astype(np.float32)
 meta={'dataset':'caiso','channels':channels,'lookback':360,'horizons':[24,72,168],'source_n2_success_sha256':'synthetic_input_only',
  'scaler':{'mean':mean.tolist(),'scale':scale.tolist()},'timezone_hypothesis':'pacific'}
 for i,s in enumerate(('train','validation','test')):
  sl=slice(i*count,(i+1)*count);t=times[sl];seg=np.zeros(count,int)
  np.savez(numeric/(s+'.npz'),values=values[sl],raw_values=raw[sl],mask=mask[sl],raw_observed_mask=observed[sl],times=t,naive_times=t-8*HOUR,segments=seg)
  for h in (24,72,168):np.save(numeric/f'{s}_H{h}_starts.npy',valid_windows(t,seg,mask[sl],360,h,HOUR))
 write_json(numeric/'manifest.json',meta);seal(numeric,{'kind':'synthetic_only'})
 issue=list(t0+np.arange(0,count*3,24)*HOUR-6*HOUR)
 origin=times[359]+15*60*10**9;special=origin+30*60*10**9-3*HOUR;issue.append(special);issue=np.array(sorted(issue),np.int64)
 n=len(issue);vectors=rng.normal(size=(n,384)).astype(np.float32);vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
 db=sqlite3.connect(nws/'archive.sqlite');db.execute('CREATE TABLE documents (id INTEGER PRIMARY KEY, metadata TEXT)');db.execute('CREATE TABLE templates (id INTEGER PRIMARY KEY, text TEXT)')
 for i,t in enumerate(issue):
  row={'document_id':'synthetic_'+str(i),'source_product_id':'TEST'+str(i),'office':'KMTR','pil':'AFDMTR','revision':None,'raw_body_sha256':'synthetic','archive_sha256':'synthetic',
   'source_member':'synthetic.txt','source_url':'https://synthetic.invalid/test_only'}
  db.execute('INSERT INTO documents VALUES (?,?)',(i,json.dumps(row)));db.execute('INSERT INTO templates VALUES (?,?)',(i,'Synthetic unit-test weather passage '+str(i)))
 db.commit();db.close()
 arrays={'issued':issue,'template_ids':np.arange(n),'document_indices':np.arange(n),'chunk_positions':np.zeros(n,int),'office_indices':np.zeros(n,np.int8),
  'doc_times':issue,'doc_counts':np.ones(n,int),'doc_offices':np.zeros(n,int),'embeddings':vectors,'queries':rng.normal(size=(20,72,384)).astype(np.float32),
  'region_weights':np.ones((20,5),np.float32),'doc_embedding_prefix':np.vstack([np.zeros((1,384)),np.cumsum(vectors.astype(np.float64),axis=0)]),'doc_count_prefix':np.arange(n+1)}
 for name,v in arrays.items():np.save(nws/(name+'.npy'),v)
 write_json(nws/'manifest.json',{'source':'synthetic_test_only','received_at_verified':False});seal(nws,{'kind':'synthetic_only'})
 return numeric,nws
