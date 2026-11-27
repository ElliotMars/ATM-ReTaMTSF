"""Preserve N2 values/masks; new UTC maps and an observed-source input mask."""
import numpy as np
import pandas as pd
from .common import ROOT,DATA,ART,HOUR,HORIZONS,TZS,read_json,write_json,sha,verify,new_directory,seal
from .timezone import RAW,to_utc
from pivot_stage2.data import valid_windows

N2=ROOT/'dataset/Fidel-TS/processed/caiso/n2_strict_contiguous'

def main():
 verify(N2);meta=read_json(ROOT/'dataset/PIVOT/stage2_v1/caiso/manifest.json');channels=meta['channels'];assert len(channels)==20
 cols={}
 for name in ('co2','demand','fuelsource'):
  f=pd.read_parquet(RAW/f'raw_data/all_channel_raw/raw_{name}.parquet');subset=[c for c in channels if c in f]
  g=f.groupby('Time',sort=True);first=g[subset].first();unique=g[subset].nunique(dropna=False)==1
  for c in subset:cols[c]=(first[c],unique[c])
 for tz in TZS:
  target=DATA/('caiso_'+tz)
  if (target/'_SUCCESS.json').exists():verify(target);continue
  with new_directory(target):
   splits={}
   for split in ('train','validation','test'):
    tables=pd.read_parquet(N2/split/'timestamps.parquet');v=pd.read_parquet(N2/split/'values.parquet');m=pd.read_parquet(N2/split/'validity_mask.parquet');scaled=pd.read_parquet(N2/split/'scaled.parquet')
    assert list(v)==list(m)==list(scaled)==channels
    naive=pd.DatetimeIndex(tables.timestamp);utc=to_utc(naive,tz).asi8
    observed=np.zeros(v.shape,bool)
    for j,c in enumerate(channels):
     s,u=cols[c];rv=s.reindex(naive).to_numpy();un=u.reindex(naive,fill_value=False).to_numpy()
     observed[:,j]=un&np.isfinite(rv)&np.isclose(rv,v[c].to_numpy(),rtol=0,atol=1e-9)
    np.savez(target/(split+'.npz'),values=scaled.to_numpy(dtype=np.float32),raw_values=v.to_numpy(),mask=m.to_numpy(bool),
      raw_observed_mask=observed,times=utc,naive_times=naive.asi8,segments=tables.native_segment_id.to_numpy())
    hs={}
    for h in HORIZONS:
     starts=valid_windows(utc,tables.native_segment_id.to_numpy(),m.to_numpy(bool),360,h,HOUR)
     p=np.r_[0,(utc==pd.NaT.value).cumsum()];starts=starts[(p[starts+360+h]-p[starts])==0]
     np.save(target/f'{split}_H{h}_starts.npy',starts);hs[str(h)]=len(starts)
    splits[split]={'points':len(naive),'naive_start':str(naive[0]),'naive_end':str(naive[-1]),'unresolved_clock_points':int((utc==pd.NaT.value).sum()),
      'original_mask_missing_ratio':float((~m.to_numpy(bool)).mean()),'raw_observed_match_ratio':float(observed.mean()),'raw_unverified_cells_by_channel':(~observed).sum(0).tolist(),'horizon_samples':hs}
   manifest={'dataset':'caiso','version':'stage2_v3','lookback':360,'horizons':list(HORIZONS),'channels':channels,'scaler':meta['scaler'],
    'timezone_hypothesis':tz,'source_n2':str(N2),'source_n2_success_sha256':sha(N2/'_SUCCESS.json'),'source_primary_sha256':sha(RAW/'time_series/all_except_battery.parquet'),
    'splits':splits,'raw_time_semantics':'naive source grid; source forecast changes support hour-ending boundaries; telemetry endpoint ambiguity retained',
    'interval_completion_minutes':5,'observation_latency_minutes':10,'forecast_origin':'last_raw_physical_time +5min conservative completion +10min reception assumption',
    'first_target_available':'first_target_physical_time +5min completion +10min assumption',
    'source_values_masks_preserved':True,'strict_input_policy':'mask both forecast columns and cells not matched to a unique finite raw-source value; retain original targets/masks and disclose their archival/imputation risk',
    'upstream_future_interpolation_risk':True,'strict_verified_point_in_time':False}
   write_json(target/'manifest.json',manifest);seal(target,{'kind':'caiso_v3_utc_numeric','timezone':tz})
 print('CAISO UTC bundles complete',flush=True)
if __name__=='__main__':main()
