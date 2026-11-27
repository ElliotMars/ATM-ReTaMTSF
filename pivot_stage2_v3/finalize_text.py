"""Seal the complete full-text archive, chronological chunk index and FP32 cache."""
import json,sqlite3,time
import numpy as np
import pandas as pd
from .common import DATA,ART,ROOT,read_json,write_json,verify,sha,new_directory,seal
from .encoding import Encoder

QUERY_STATES=[(level,trend,solar,wind,vol) for level in ('low','typical','high') for trend in ('falling','steady','rising') for solar in ('low','high') for wind in ('low','high') for vol in ('low','high')]

def region_weights(channels):
 weights=np.ones((len(channels),5),np.float32)
 for c,name in enumerate(channels):
  if 'SOLAR' in name:weights[c]=[.8,1,1,.9,1]
  elif 'WIND' in name:weights[c]=[1,.9,1,.85,1]
  elif 'HYDRO' in name:weights[c]=[.6,.5,.6,1,1]
  elif 'Geothermal' in name or 'GEOTHERMAL' in name:weights[c]=[1,.7,.7,.8,1]
 return weights

def main():
 target=DATA/'nws'
 if (target/'_SUCCESS.json').exists():verify(target);return
 started=time.perf_counter();plan=read_json(ART/'nws_acquisition.json');assert plan['full_requested_period_complete']
 progress=read_json(ART/'text_segmentation_complete.json');assert progress['batches']==len(plan['batches'])
 parts=[DATA/'nws_parts'/f'part_{i:03d}' for i in range(len(plan['batches']))]
 from .common import OFFICES
 office_order=list(OFFICES);issued=[];template_ids=[];doc_ids=[];positions=[];office_ids=[];doc_times=[];doc_counts=[];doc_offices=[];n_templates=0;docs_total=0;chunks_total=0;counts={p:0 for p in OFFICES}
 with new_directory(target):
  db=sqlite3.connect(target/'archive.sqlite');db.execute('PRAGMA journal_mode=OFF');db.execute('PRAGMA synchronous=OFF')
  db.execute('CREATE TABLE documents (id INTEGER PRIMARY KEY, document_id TEXT UNIQUE NOT NULL, metadata TEXT NOT NULL, raw_text TEXT NOT NULL)')
  db.execute('CREATE TABLE templates (id INTEGER PRIMARY KEY, text TEXT NOT NULL)')
  for pi,part in enumerate(parts):
   verify(part);verify(DATA/'embedding_parts'/part.name)
   docs=pd.read_parquet(part/'documents.parquet');chunks=pd.read_parquet(part/'chunks.parquet')
   mapping={d:docs_total+i for i,d in enumerate(docs.document_id)}
   for i,row in enumerate(docs.to_dict('records')):
    text=row.pop('text');db.execute('INSERT INTO documents VALUES (?,?,?,?)',(docs_total+i,row['document_id'],json.dumps(row,ensure_ascii=False),text));counts[row['pil']]+=1
   chunk_doc=chunks.document_id.map(mapping).to_numpy(np.int64)
   assert np.all(np.diff(chunk_doc)>=0)
   doc_ids.append(chunk_doc);issued.append(chunks.issued_at_ns.to_numpy(np.int64));template_ids.append(chunks.template_index.to_numpy(np.int64));positions.append(chunks.chunk_position.to_numpy(np.int32))
   office_ids.append(chunks.pil.map({p:i for i,p in enumerate(office_order)}).to_numpy(np.int8))
   doc_times.extend(docs.issued_at_ns.tolist());doc_counts.extend(np.bincount(chunk_doc-docs_total,minlength=len(docs)).tolist());doc_offices.extend(docs.pil.map({p:i for i,p in enumerate(office_order)}).tolist())
   for line in (part/'templates.jsonl').read_text().splitlines():
    row=json.loads(line);assert row['id']==n_templates;db.execute('INSERT INTO templates VALUES (?,?)',(row['id'],row['text']));n_templates+=1
   docs_total+=len(docs);chunks_total+=len(chunks);db.commit()
   print('Indexed source month',pi,'documents',docs_total,'chunks',chunks_total,flush=True)
  db.close()
  arrays={'issued':np.concatenate(issued),'template_ids':np.concatenate(template_ids),'document_indices':np.concatenate(doc_ids),
    'chunk_positions':np.concatenate(positions),'office_indices':np.concatenate(office_ids),'doc_times':np.array(doc_times,np.int64),'doc_counts':np.array(doc_counts,np.int32),'doc_offices':np.array(doc_offices,np.int8)}
  assert np.all(np.diff(arrays['issued'])>=0)
  for name,v in arrays.items():np.save(target/(name+'.npy'),v)
  embeddings=np.lib.format.open_memmap(target/'embeddings.npy',mode='w+',dtype=np.float32,shape=(n_templates,384))
  for part in parts:
   cache=DATA/'embedding_parts'/part.name;ids=np.load(cache/'template_ids.npy');vectors=np.load(cache/'embeddings.npy',mmap_mode='r');embeddings[ids]=vectors
  embeddings.flush()
  # Mean baseline pools ALL eligible chunks using a causal document prefix.
  docsum=np.zeros((docs_total,384),np.float64);bound=np.r_[0,np.cumsum(arrays['doc_counts'])]
  for i in range(docs_total):docsum[i]=embeddings[arrays['template_ids'][bound[i]:bound[i+1]]].sum(0,dtype=np.float64)
  np.save(target/'doc_embedding_prefix.npy',np.vstack([np.zeros((1,384)),np.cumsum(docsum,axis=0)]))
  np.save(target/'doc_count_prefix.npy',np.r_[0,np.cumsum(arrays['doc_counts'])])
  channels=read_json(DATA/'caiso_pacific/manifest.json')['channels'];static=read_json(ROOT/'dataset/Fidel-TS/raw/California_ISO/static_info_except_battery.json')['channel_info']['all_except_battery']
  queries=[]
  for name in channels:
   if name=='SOLAR':relevant='cloud cover, coastal low stratus, sunshine, daylight and solar generation'
   elif name=='WIND':relevant='wind speed, wind direction, storms, mountain passes and wind generation'
   elif 'HYDRO' in name:relevant='precipitation, mountain snow, runoff and hydroelectric generation'
   else:relevant='temperature-related electricity load pressure, heat and cold, regional storms and weather-sensitive electricity supply'
   for level,trend,solar,wind,vol in QUERY_STATES:
    queries.append(f'California power grid: historical demand level {level}, demand trend {trend}, solar generation {solar}, wind generation {wind}, demand volatility {vol}. Channel {name}. Relevant weather: {relevant}. {static[name]}')
  encoder=Encoder()
  # Queries can exceed 128 tokens for descriptive CO2 channels; shorten only
  # source descriptions, never bulletin text, by retaining first 120 wordpieces.
  compact=[]
  for q in queries:
   ids=encoder.tokenizer.encode(q,add_special_tokens=False);compact.append(encoder.tokenizer.decode(ids[:120]))
  np.save(target/'queries.npy',encoder.encode(compact).reshape(len(channels),len(QUERY_STATES),384))
  np.save(target/'region_weights.npy',region_weights(channels))
  write_json(target/'query_templates.json',{'channels':channels,'states':QUERY_STATES,'texts':compact,'uses_future_y':False,'all_regions_legally_accessible':True,
    'region_affinity':'deterministic mild semantic-score prior; no one-to-one channel/office assumption'})
  meta={'source':'IEM historical NWS AFD','offices':office_order,'documents':docs_total,'chunks':chunks_total,'unique_semantic_segments':n_templates,'office_document_counts':counts,
    'issued_first_utc':pd.Timestamp(arrays['issued'][0],tz='UTC').isoformat(),'issued_last_utc':pd.Timestamp(arrays['issued'][-1],tz='UTC').isoformat(),
    'encoder':encoder.meta,'max_chunk_tokens':128,'original_bulletin_preserved':True,'all_body_paragraphs_segmented':True,'revision_versions_preserved':True,
    'received_at_verified':False,'availability':'issued_at + configurable 1/3/6 hours; never a verified historical receipt','default_lag_hours':3,
    'source_acquisition_sha256':sha(ART/'nws_acquisition.json'),'preparation_seconds':time.perf_counter()-started}
  write_json(target/'manifest.json',meta);seal(target,{'kind':'real_historical_NWS_AFD_segments','sources_sha256':sha(ART/'nws_acquisition.json')})
 print('Complete NWS dataset sealed',docs_total,chunks_total,n_templates,flush=True)
if __name__=='__main__':main()
