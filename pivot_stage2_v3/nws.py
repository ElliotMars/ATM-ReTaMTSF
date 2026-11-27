"""Full bulletin preservation and WMO source-time parsing for five offices."""
import hashlib,re,zipfile
import pandas as pd
from .common import OFFICES,digest,sha

def parse_zip(path,url,start,end):
 start,end=pd.Timestamp(start),pd.Timestamp(end);records=[];errors=[]
 archive_hash=sha(path)
 with zipfile.ZipFile(path) as z:
  for member in z.infolist():
   name=member.filename
   if member.is_dir():continue
   body=z.read(member);text=body.decode('utf-8',errors='replace')
   header=re.search(r'(?m)^([A-Z]{4}\d{2})\s+(K[A-Z]{3})\s+(\d{6})(?:\s+([A-Z]{3}))?\s*$',text)
   pil=next((p for p in OFFICES if re.search(r'(?m)^'+p+r'\s*$',text)),None)
   if not header or pil is None:
    errors.append({'member':name,'reason':'missing_expected_WMO_or_AFD_header'});continue
   wmo,center,clock,revision=header.groups()
   if center!=OFFICES[pil]:errors.append({'member':name,'reason':'office_mismatch'});continue
   candidates=[]
   for month in pd.period_range(start.tz_localize(None).to_period('M'),end.tz_localize(None).to_period('M'),freq='M'):
    try:
     t=pd.Timestamp(year=month.year,month=month.month,day=int(clock[:2]),hour=int(clock[2:4]),minute=int(clock[4:]),tz='UTC')
     if start<=t<end:candidates.append(t)
    except ValueError:pass
   if len(candidates)!=1:errors.append({'member':name,'reason':'nonunique_issue_month'});continue
   issued=candidates[0];rawhash=hashlib.sha256(body).hexdigest()
   record_id=f'{issued:%Y%m%d%H%M}-{center}-{wmo}-{pil}'+('-'+revision if revision else '')
   records.append({'document_id':digest([record_id,rawhash]),'source_product_id':record_id,'issued_at_ns':int(issued.value),
    'issued_at':issued.isoformat(),'assumed_available_at_ns':int(issued.value+3*3600e9),'received_at':None,
    'availability_policy':'WMO_issue_plus_3h_assumption_not_verified_receipt','pil':pil,'office':center,'revision':revision,
    'text':text,'raw_body_sha256':rawhash,'archive_sha256':archive_hash,'source_member':name,'source_url':url,'strict_verified_receipt':False})
 return records,errors
