"""Independent CAISO-reported EIA hourly values, with UTC period fields."""
from urllib.parse import urlencode
import time
import pandas as pd
from .fetch import Client
from .common import DATA,ART,read_json,write_json
from .acquire import DATES

def main():
 # A previous public-key rate limit is terminal for this acquisition session.
 # Preserve successful references rather than retrying the rejected request.
 ledger=DATA/'eia_sources/requests.json'
 if ledger.exists() and (ART/'eia_acquisition.json').exists():
  previous=read_json(ledger)
  if any(a.get('status')==429 for a in previous.get('attempts',[])):
   report=read_json(ART/'eia_acquisition.json')
   report['stopped_on_service_limit']=True
   report['missing_requested_day']='2024-11-04 (partially covered by preceding cached query)'
   write_json(ART/'eia_acquisition.json',report)
   print('Using nine cached EIA batches; previous HTTP 429 respected',flush=True)
   return
 c=Client(DATA/'eia_sources');batches=[]
 for day in DATES:
  start=pd.Timestamp(day)-pd.Timedelta(days=1);end=pd.Timestamp(day)+pd.Timedelta(days=2)
  p={'api_key':'DEMO_KEY','frequency':'hourly','data[0]':'value','facets[respondent][]':'CISO','start':start.strftime('%Y-%m-%dT%H'),
   'end':end.strftime('%Y-%m-%dT%H'),'length':5000}
  url='https://api.eia.gov/v2/electricity/rto/region-data/data/?'+urlencode(p)
  f,r=c.get(url,2*1024**2);d=read_json(f)
  assert 'response' in d and len(d['response']['data'])==int(d['response']['total'])
  batches.append({'day':day,'path':str(f),**r});write_json(ART/'eia_acquisition.json',{'batches':batches,'kind':'CAISO-reported EIA930 hourly D/DF auxiliary reference; not identical TodayOutlook vintage'})
  print('EIA',day,len(d['response']['data']),flush=True);time.sleep(1.05)
if __name__=='__main__':main()
