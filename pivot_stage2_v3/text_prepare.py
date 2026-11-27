"""Incremental full-bulletin/chunk preservation; no first-128-token truncation."""
import argparse,json,re,time
from pathlib import Path
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from .common import ROOT,DATA,ART,OFFICES,sha,digest,read_json,write_json,seal,verify,new_directory
from .nws import parse_zip

REGIONS={'AFDMTR':'San Francisco Bay Area','AFDSGX':'San Diego Southern California','AFDLOX':'Los Angeles Oxnard','AFDSTO':'Sacramento Northern California','AFDHNX':'Hanford Central California'}

def split_bulletin(text,pil,tokenizer):
 # Strip only transport/header metadata. Original bulletin remains untouched.
 match=re.search(r'(?m)^'+pil+r'\s*$',text)
 content=text[match.end():] if match else text
 topic='discussion';parts=[]
 for paragraph in re.split(r'\n\s*\n',content.replace('\r','')):
  paragraph=' '.join(paragraph.split()).strip()
  if not paragraph or paragraph in ('&&','$$') or re.fullmatch(r'[0-9\s]+',paragraph):continue
  if re.match(r'^(Area Forecast Discussion|National Weather Service|\d{3,4} [AP]M [A-Z]{3})',paragraph):continue
  heading=re.match(r'^\.([A-Z][A-Z /-]{2,40})',paragraph)
  if heading:topic=heading[1].lower().strip()[:36]
  tokens=tokenizer(paragraph,add_special_tokens=False,return_offsets_mapping=True)
  spans=tokens['offset_mapping']
  for start in range(0,len(spans),96):
   stop=min(start+96,len(spans));body=paragraph[spans[start][0]:spans[stop-1][1]].strip()
   if not body:continue
   prefix=f'NWS {REGIONS[pil]}; {topic}: '
   # Long headings may have unusually many wordpieces. Reduce only metadata.
   encoded=prefix+body
   if len(tokenizer.encode(encoded,add_special_tokens=True))>128:encoded=f'NWS {REGIONS[pil]}: '+body
   assert len(tokenizer.encode(encoded,add_special_tokens=True))<=128
   parts.append((body,topic,encoded))
 return parts

def main(follow=False):
 target=DATA/'nws_parts';target.mkdir(parents=True,exist_ok=True)
 tokenizer=AutoTokenizer.from_pretrained(ROOT/'dataset/PIVOT/stage2_v1/stocknet/text/minilm',local_files_only=True)
 unique={};texts=[]
 # Reconstruct stable global IDs from already completed monthly pieces.
 for p in sorted(target.glob('part_*/templates.jsonl')):
  for line in p.read_text().splitlines():
   row=json.loads(line);assert row['id']==len(texts) and row['text'] not in unique
   unique[row['text']]=row['id'];texts.append(row['text'])
 started=time.perf_counter()
 while True:
  plan=read_json(ART/'nws_acquisition.json') if (ART/'nws_acquisition.json').exists() else {'batches':[]}
  for bi,b in enumerate(plan['batches']):
   directory=target/f'part_{bi:03d}'
   if (directory/'_SUCCESS.json').exists():continue
   assert sha(b['path'])==b['sha256']
   docs,issues=parse_zip(b['path'],b['url'],b['start'],b['end'])
   if issues:raise ValueError(str(issues[:5]))
   docs=sorted({d['document_id']:d for d in docs}.values(),key=lambda d:(d['issued_at_ns'],d['pil'],d['document_id']))
   chunks=[];newtexts=[]
   for d in docs:
    pieces=split_bulletin(d['text'],d['pil'],tokenizer)
    for ci,(body,topic,encoded) in enumerate(pieces):
     if encoded not in unique:
      idx=len(texts);unique[encoded]=idx;texts.append(encoded);newtexts.append({'id':idx,'text':encoded})
     idx=unique[encoded]
     chunks.append({'chunk_id':digest([d['document_id'],ci,body]),'document_id':d['document_id'],'chunk_position':ci,
       'template_index':idx,'text':body,'topic':topic,'pil':d['pil'],'office':d['office'],'issued_at_ns':d['issued_at_ns'],
       'raw_body_sha256':d['raw_body_sha256'],'source_product_id':d['source_product_id'],'revision':d['revision']})
   with new_directory(directory):
    pd.DataFrame(docs).to_parquet(directory/'documents.parquet',index=False)
    pd.DataFrame(chunks).to_parquet(directory/'chunks.parquet',index=False)
    (directory/'templates.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in newtexts))
    seal(directory,{'batch_index':bi,'archive_sha256':b['sha256'],'documents':len(docs),'chunks':len(chunks),'new_templates':len(newtexts)})
   print('Segmented',bi,b['start'],'docs',len(docs),'chunks',len(chunks),'new',len(newtexts),'unique_total',len(texts),flush=True)
  completed=len(list(target.glob('part_*/_SUCCESS.json')))
  write_json(ART/'text_segmentation_progress.json',{'batches':completed,'unique_semantic_segments':len(texts),'seconds':time.perf_counter()-started})
  if plan.get('full_requested_period_complete') and completed==len(plan['batches']):break
  if not follow:return
  if plan.get('error'):raise RuntimeError(plan['error'])
  time.sleep(10)
 write_json(ART/'text_segmentation_complete.json',{'batches':completed,'unique_semantic_segments':len(texts),'seconds_this_process':time.perf_counter()-started})
 print('Full period segmentation complete',len(texts),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--follow',action='store_true');a=p.parse_args();main(a.follow)
