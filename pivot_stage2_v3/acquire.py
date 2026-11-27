"""One bounded verification, then direct monthly multi-office archive requests."""
import argparse
from urllib.parse import urlencode,urljoin
import time,re,io,zipfile
import pandas as pd
from .common import ROOT,DATA,ART,OFFICES,read_json,write_json,sha
from .fetch import Client

DOCS={
 'fidel':'https://huggingface.co/datasets/fidel-ts/California_ISO',
 'outlook':'https://www.caiso.com/todays-outlook/demand',
 'outlook_supply':'https://www.caiso.com/todays-outlook/supply',
 'outlook_emissions':'https://www.caiso.com/todays-outlook/emissions',
 'dst_official':'https://www.caiso.com/documents/daylightsavingtimelongdayinformation.pdf',
 'gridstatus_source':'https://raw.githubusercontent.com/gridstatus/gridstatus/master/gridstatus/caiso/caiso.py',
 'gridstatus_util':'https://raw.githubusercontent.com/gridstatus/gridstatus/master/gridstatus/caiso/caiso_utils.py',
 'iem_help':'https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py?help=',
}
DATES=['2021-01-19','2021-07-20','2024-01-16','2024-07-16','2024-03-09','2024-03-10','2024-03-11','2024-11-02','2024-11-03','2024-11-04']

def source():
 c=Client();out={}
 for k,url in DOCS.items():
  try:
   p,r=c.get(url);out[k]={'path':str(p),**r}
   if k=='outlook':
    html=p.read_text(errors='replace')
    scripts=re.findall(r'<script[^>]*src=["\']([^"\']+)',html,re.I)
    for i,s in enumerate(scripts):
     if any(w in s.lower() for w in ('outlook','demand')):
      u=urljoin(url,s)
      try:
       p2,r2=c.get(u);out[f'official_script_{i}']={'path':str(p2),**r2}
      except Exception as exc:out[f'script_error_{i}']={'url':u,'error':str(exc)}
  except Exception as exc:out[k]={'url':url,'error':str(exc)}
 write_json(ART/'official_evidence.json',out)
 records=[]
 for day in DATES:
  for kind in ('demand','fuelsource','co2'):
   # Current public history path, as used by the public CAISO website/library.
   url=f'https://www.caiso.com/outlook/history/{day.replace("-","")}/{kind}.csv'
   try:
    p,r=c.get(url,2*1024**2);records.append({'date':day,'kind':kind,'path':str(p),**r})
    print('CAISO',day,kind,r['bytes'],flush=True)
   except Exception as exc:
    records.append({'date':day,'kind':kind,'url':url,'error':str(exc)})
    if getattr(getattr(exc,'response',None),'status_code',None) in (401,403,429):
     write_json(ART/'caiso_historical_requests.json',records);return
   time.sleep(.25)
 write_json(ART/'caiso_historical_requests.json',records)

ENDPOINT='https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py'
def nws_url(pils,start,end):
 start,end=pd.Timestamp(start),pd.Timestamp(end)
 if start.tzinfo is None or end.tzinfo is None or not start<end or (end-start)>pd.Timedelta(days=32):raise ValueError('Bounded explicit UTC interval required')
 if not set(pils)<=set(OFFICES):raise ValueError('Unknown office')
 return ENDPOINT+'?'+urlencode({'pil':','.join(pils),'sdate':start.tz_convert('UTC').strftime('%Y-%m-%dT%H:%MZ'),
 'edate':end.tz_convert('UTC').strftime('%Y-%m-%dT%H:%MZ'),'fmt':'zip','limit':9999,'order':'asc'})

def nws():
 from .nws import parse_zip
 c=Client();verification=[]
 for day in ('2024-01-16','2024-07-16','2024-03-10','2024-11-03'):
  start=pd.Timestamp(day,tz='UTC');end=start+pd.Timedelta(days=1);url=nws_url(list(OFFICES),start,end)
  p,r=c.get(url,16*1024**2);docs,issues=parse_zip(p,url,start,end)
  assert docs and not issues,issues
  verification.append({'date':day,'records':len(docs),'pils':sorted({d['pil'] for d in docs}),'path':str(p),**r})
  print('NWS verified',day,len(docs),flush=True);time.sleep(1.05)
 found=set().union(*(set(x['pils']) for x in verification));assert found==set(OFFICES),found
 write_json(ART/'nws_initial_verification.json',verification)
 dates=list(pd.date_range('2018-03-01','2025-01-01',freq='MS',tz='UTC'))
 dates=sorted(set(dates+list(pd.date_range('2025-01-01','2025-03-01',freq='14D',tz='UTC'))+[pd.Timestamp('2025-02-01',tz='UTC'),pd.Timestamp('2025-03-01',tz='UTC'),pd.Timestamp('2025-03-02',tz='UTC')]))
 batches=[]
 for start,end in zip(dates[:-1],dates[1:]):
  url=nws_url(list(OFFICES),start,end)
  try:
   p,r=c.get(url,32*1024**2)
   with zipfile.ZipFile(p) as z:count=len([n for n in z.namelist() if not n.endswith('/')])
   if count>=9999:raise ValueError('Archive reached record cap; refusing silently truncated data')
   batches.append({'start':start.isoformat(),'end':end.isoformat(),'path':str(p),'archive_members':count,**r})
   write_json(ART/'nws_acquisition.json',{'batches':batches,'full_requested_period_complete':end==dates[-1],'pils':list(OFFICES)})
   print('NWS',start.date(),end.date(),count,r['bytes'],flush=True)
   time.sleep(1.05)
  except Exception as exc:
   write_json(ART/'nws_acquisition.json',{'batches':batches,'full_requested_period_complete':False,'pils':list(OFFICES),'stopped_at':start.isoformat(),'error':str(exc)})
   raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--part',choices=['source','nws','all'],default='all');a=p.parse_args()
 if a.part in ('source','all'):source()
 if a.part in ('nws','all'):nws()
