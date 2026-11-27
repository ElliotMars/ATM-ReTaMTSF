"""Exhaustive real-data clock, source, window and text-availability acceptance."""
import numpy as np
import pandas as pd
from .common import ROOT,DATA,ART,HOUR,TZS,HORIZONS,sha,read_json,write_json,verify
from .timezone import to_utc,RAW
from .data import shared_store,MIMODataset
from pivot_stage2.data import valid_windows

def coverage(store,origins,lag):
 cutoff=origins-int(lag*HOUR);lower=cutoff-30*24*HOUR
 hi=np.searchsorted(store.issued,cutoff,side='right');lo=np.searchsorted(store.issued,lower,side='right');count=hi-lo
 if (hi>0).any():assert np.all(store.issued[hi[hi>0]-1]<=cutoff[hi>0])
 offices={}
 for oi,name in enumerate(store.meta['offices']):
  times=store.doc_times[(store.doc_offices==oi)&(store.doc_counts>0)]
  n=np.searchsorted(times,cutoff,side='right')-np.searchsorted(times,lower,side='right')
  offices[name]={'origin_coverage':float((n>0).mean()),'bulletin_count_percentiles':np.quantile(n,[0,.25,.5,.75,1]).tolist()}
 return {'origins':len(origins),'origins_with_legal_text':int((count>0).sum()),'origins_without_text':int((count==0).sum()),
   'origin_and_channel_coverage':float((count>0).mean()),'candidate_chunk_count_percentiles':np.quantile(count,[0,.25,.5,.75,.95,1]).tolist(),
   'office_coverage':offices,'lag_hours':lag,'candidate_window_days':30,'every_origin_asof_boundary_checked':True}

def main():
 store=shared_store(str((DATA/'nws').resolve()));assert not store.meta['received_at_verified']
 assert np.all(np.diff(store.doc_times)>=0)
 assert np.array_equal(store.document_indices,np.repeat(np.arange(len(store.doc_times)),store.doc_counts))
 acq=read_json(ART/'nws_acquisition.json')
 for b in acq['batches']:assert sha(b['path'])==b['sha256']
 n2=ROOT/'dataset/Fidel-TS/processed/caiso/n2_strict_contiguous';verify(n2)
 original={}
 for s in ('train','validation','test'):
  t=pd.read_parquet(n2/s/'timestamps.parquet');v=pd.read_parquet(n2/s/'values.parquet');m=pd.read_parquet(n2/s/'validity_mask.parquet')
  original[s]=(t,v,m)
 primary=pd.read_parquet(RAW/'time_series/all_except_battery.parquet').set_index('Time')
 reports={}
 for tz in TZS:
  directory=DATA/('caiso_'+tz);verify(directory);meta=read_json(directory/'manifest.json');assert len(meta['channels'])==20
  splits={};labels=[]
  for split in ('train','validation','test'):
   a=np.load(directory/(split+'.npz'));t=a['times'];naive=a['naive_times'];mask=a['mask'];o=original[split]
   assert np.array_equal(naive,pd.DatetimeIndex(o[0].timestamp).asi8)
   assert np.array_equal(mask,o[2].to_numpy(bool)) and np.array_equal(a['raw_values'],o[1].to_numpy(),equal_nan=True)
   assert np.array_equal(a['raw_values'],primary.loc[pd.to_datetime(naive),meta['channels']].to_numpy(),equal_nan=True)
   assert np.array_equal(t,to_utc(pd.to_datetime(naive),tz).asi8)
   resolved=t[t!=pd.NaT.value];assert np.all(np.diff(resolved)>0)
   labels.append(set(resolved.tolist()));hs={}
   for h in HORIZONS:
    expected=valid_windows(t,a['segments'],mask,360,h,HOUR)
    invalid=np.r_[0,(t==pd.NaT.value).cumsum()];expected=expected[(invalid[expected+360+h]-invalid[expected])==0]
    starts=np.load(directory/f'{split}_H{h}_starts.npy');assert np.array_equal(starts,expected)
    origins=t[starts+359]+15*60*10**9
    assert np.all(t[starts+359]+5*60*10**9<=origins) and np.all(origins<t[starts+360])
    row={'windows':len(starts),'all_L_H_time_masks_checked':True,'origin_before_first_target_verified':True}
    if tz=='pacific':row['nws_coverage']={str(lag):coverage(store,origins,lag) for lag in (1,3,6)}
    common=starts
    for other in TZS:common=np.intersect1d(common,np.load(DATA/('caiso_'+other)/f'{split}_H{h}_starts.npy'))
    row['common_timezone_windows']=len(common)
    hs[str(h)]=row
   splits[split]={'points':len(t),'unresolved_local_clock_rows':int((t==pd.NaT.value).sum()),'horizons':hs,
      'original_mask_missing_ratio':float((~mask).mean()),'raw_unique_observation_ratio':float(a['raw_observed_mask'].mean()),
      'naive_start':str(pd.Timestamp(naive[0])),'naive_end':str(pd.Timestamp(naive[-1]))}
  assert all(not labels[i]&labels[j] for i,j in ((0,1),(0,2),(1,2)))
  reports[tz]={'splits':splits,'all_N2_values_masks_preserved':True,'N2_hourly_samples_match_native_5minute_primary_values':True,'UTC_mapping_all_rows_verified':True,'split_targets_disjoint':True}
 # Full sources remain readable and unique even with duplicate ZIP names.
 import sqlite3
 db=sqlite3.connect('file:'+str(DATA/'nws/archive.sqlite')+'?mode=ro',uri=True)
 assert db.execute('SELECT COUNT(*) FROM documents').fetchone()[0]==store.meta['documents']
 assert db.execute('SELECT COUNT(DISTINCT document_id) FROM documents').fetchone()[0]==store.meta['documents']
 db.close()
 seasonal=[]
 for split,desired in [('train','2020-01-15 12:00'),('validation','2021-07-15 12:00'),('test','2024-03-09 01:00'),('test','2024-11-02 00:00')]:
  ds=MIMODataset(DATA/'caiso_pacific',split,24,check_hashes=False)
  i=int(np.argmin(abs(ds.naive_times[ds.starts+359]-pd.Timestamp(desired).value)));sample=ds[i]
  assert sample['text_mask'].any()
  lo,hi=store.eligible_bounds(sample['origin_time'],3)
  actual_mean=store.embeddings[store.template_ids[lo:hi]].mean(0,dtype=np.float64)
  assert np.allclose(store.mean_embedding(sample['origin_time'],3,30),actual_mean,rtol=1e-6,atol=1e-7)
  seasonal.append({'split':split,'requested_naive_history':desired,'actual_naive_history':str(pd.Timestamp(sample['raw_time'])),
    'physical_utc':pd.Timestamp(sample['physical_utc_time'],tz='UTC').isoformat(),'forecast_origin_utc':pd.Timestamp(sample['origin_time'],tz='UTC').isoformat(),
    'first_target_utc':pd.Timestamp(sample['first_target_time'],tz='UTC').isoformat(),'legal_candidate_chunks':int(sample['eligible_document_counts'][0]),
    'sample_id':sample['sample_id'],'trace':sample['text_metadata'][8]})
 empty=MIMODataset(DATA/'caiso_pacific','test',24,verified_receipt_only=True,check_hashes=False)[0]
 assert not empty['text_mask'].any() and not empty['eligible_document_counts'].any()
 write_json(ART/'data_acceptance.json',{'datasets':reports,'seasonal_real_samples':seasonal,'full_nws_period_download_complete':acq['full_requested_period_complete'],
   'zero_eligible_case':{'policy':'verified_receipt_only','reason':'all real source received_at unknown; no timestamp invented','sample_id':empty['sample_id'],
     'default_archive_has_natural_zero_text_origins':any(x['nws_coverage']['3']['origins_without_text']>0 for z in reports['pacific']['splits'].values() for x in z['horizons'].values())},
   'strict_input_sensitivity_is_not_verified_realtime_PIT':True,'old_N2_primary_sha256':sha(RAW/'time_series/all_except_battery.parquet')})
 write_json(ART/'admission.json',{'dataset':'caiso','decision':'CONDITIONAL','main_enabled':True,'timezone':'America/Los_Angeles','horizons':list(HORIZONS),'lookback':360,'channels':20,
  'data_bindings':{'nws':sha(DATA/'nws/_SUCCESS.json'),**{tz:sha(DATA/('caiso_'+tz)/'_SUCCESS.json') for tz in TZS}},'strict_verified_t1':False,'formal_training_started_by_agent':False,
  'required_disclosures':['same-vintage official CAISO CSV access denied; EIA independent hourly comparison used','unresolved DST clocks excluded, not silently inferred',
   'numerical archive interpolation and revision risk','forecast column release unknown; strict_inputs controls provided','NWS WMO plus latency is an assumption, not verified receipt',
   'zero-text test uses verified receipt policy; do not mislabel it as a natural default archive gap']})
 print('CAISO v3 real-data acceptance passed, main CONDITIONAL',flush=True)
if __name__=='__main__':main()
