"""Concentrated clock provenance and actual-value matching, never model MSE."""
from datetime import timezone,timedelta
import numpy as np
import pandas as pd
from .common import ROOT,DATA,ART,HOUR,TZS,read_json,write_json,sha
from .acquire import DATES
RAW=ROOT/'dataset/Fidel-TS/raw/California_ISO'

def to_utc(times,hypothesis='pacific'):
 t=pd.DatetimeIndex(times)
 if t.tz is not None:raise ValueError('Original Time must be naive')
 if hypothesis=='utc':return t.tz_localize('UTC')
 if hypothesis=='fixed_pst':return t.tz_localize(timezone(timedelta(hours=-8))).tz_convert('UTC')
 if hypothesis=='pacific':return t.tz_localize('America/Los_Angeles',ambiguous='NaT',nonexistent='NaT').tz_convert('UTC')
 raise ValueError('Unknown clock')

def main():
 eia=read_json(ART/'eia_acquisition.json');reference={}
 for b in eia['batches']:
  assert sha(b['path'])==b['sha256']
  for r in read_json(b['path'])['response']['data']:
   if r['type'] in ('D','DF') and r.get('value') is not None:
    try:reference[(pd.Timestamp(r['period'],tz='UTC').value,r['type'])]=float(r['value'])
    except ValueError:pass
 raw=pd.read_parquet(RAW/'raw_data/all_channel_raw/raw_demand.parquet')
 # Exclude ambiguous duplicate values instead of picking a favorable vintage.
 groups=raw.groupby('Time',sort=True)
 columns=['Current demand','Day ahead forecast','Hour ahead forecast']
 unique=groups[columns].first().where(groups[columns].nunique(dropna=False)==1)
 hourly=unique['Current demand'].resample('1h',closed='right',label='right').agg(['mean','count'])
 report=[];pairs=[]
 for day in DATES:
  lo=pd.Timestamp(day);hi=lo+pd.Timedelta(days=1)
  for tz in TZS:
   for name,kind in [('Day ahead forecast','DF'),('Current demand','D')]:
    if kind=='DF':s=unique[name];s=s[(s.index.minute==0)&(s.index>=lo)&(s.index<hi)]
    else:s=hourly.loc[(hourly.index>=lo)&(hourly.index<hi)&(hourly['count']==12),'mean']
    ts=to_utc(s.index,tz)
    for shift in (-1,0,1):
     errors=[];same=[]
     for naive,utc,value in zip(s.index,ts,s.values):
      if pd.isna(utc) or not np.isfinite(value):continue
      key=(int(utc.value+shift*HOUR),kind)
      if key not in reference:continue
      err=abs(value-reference[key]);errors.append(err);same.append(err<=1.0)
      if shift==0:pairs.append({'source_day':day,'hypothesis':tz,'channel':name,'fidel_raw_time':str(naive),'mapped_utc':str(utc),'fidel_value':float(value),
          'reference_value':reference[key],'absolute_error':float(err),'reference_type':'EIA930_CISO_'+kind,'matched_within_1MW':bool(err<=1)})
     report.append({'day':day,'hypothesis':tz,'channel':name,'aggregation':'stored_hour_boundary_snapshot' if kind=='DF' else 'mean_12_original_5min_samples_right_closed',
       'additional_hour_shift':shift,'paired_values':len(errors),'within_1MW_count':int(sum(same)),'within_1MW_rate':float(np.mean(same)) if same else None,
       'mean_absolute_error':float(np.mean(errors)) if errors else None,'max_absolute_error':float(np.max(errors)) if errors else None})
 pd.DataFrame(pairs).to_parquet(ART/'real_numeric_pairs.parquet',index=False)
 write_json(ART/'numeric_reference_comparison.json',{'comparisons':report,'reference_scope':'Independent CAISO-reported EIA930 hourly values; revision/telemetry definition differs from TodayOutlook',
   'same_vintage_official_csv_retrieved':False,'same_vintage_official_csv_failure':'HTTP403; no further requests to denied service',
   'hour_ahead_forecast_external_reference':'not available in this independent hourly product; not falsely marked verified'})
 primary=pd.read_parquet(RAW/'time_series/all_except_battery.parquet');details=[]
 for kind,imputed in [('co2','co2'),('demand','demand'),('fuelsource','fuelsource')]:
  p=RAW/f'raw_data/all_channel_imputed/{imputed}.parquet';f=pd.read_parquet(p);source=RAW/f'raw_data/all_channel_raw/raw_{kind}.parquet'
  aligned=np.array_equal(f.Time.to_numpy(),primary.Time.to_numpy())
  cols=[c for c in f if c!='Time' and c in primary]
  exact=aligned and np.array_equal(f[cols].to_numpy(),primary[cols].to_numpy(),equal_nan=True)
  original=pd.read_parquet(source);t=pd.DatetimeIndex(original.Time);delta=np.diff(t.asi8)
  details.append({'group':kind,'raw_path':str(source),'raw_sha256':sha(source),'imputed_path':str(p),'imputed_sha256':sha(p),'columns':cols,
    'raw_rows':len(t),'primary_rows':len(primary),'raw_duplicate_extras':int(t.duplicated().sum()),'raw_backward_edges':int((delta<0).sum()),
    'raw_non_5minute_edges':int((delta!=300*10**9).sum()),'imputed_time_equals_primary':aligned,'all_group_values_equal_primary':bool(exact)})
  assert exact,'Positional concatenation does not preserve common clocks: '+kind
 diagnostics=[]
 for year in (2021,2024):
  for date in ([f'{year}-03-'+('14' if year==2021 else '10'),f'{year}-11-'+('07' if year==2021 else '03')]):
   t=pd.DatetimeIndex(raw.Time);day=pd.Timestamp(date);s=t[(t>=day)&(t<day+pd.Timedelta(days=1))]
   p=pd.DatetimeIndex(primary.Time);ps=p[(p>=day)&(p<day+pd.Timedelta(days=1))]
   diagnostics.append({'date':date,'raw_rows':len(s),'raw_duplicate_extras':int(s.duplicated().sum()),'raw_Pacific_unresolved':int(to_utc(s).isna().sum()),
       'imputed_rows':len(ps),'imputed_Pacific_unresolved':int(to_utc(ps).isna().sum()),'interpretation':'missing/duplicate civil times may have been interpolated or removed by source cleaning'})
 write_json(ART/'source_provenance.json',{'groups':details,'source_revision':'75f74f556edd5fbdd080c4db6d4b7547fc331f39','primary_sha256':sha(RAW/'time_series/all_except_battery.parquet'),
  'cleaning_script_sha256':sha(RAW/'scripts/clean_and_impute.py'),'merging_script_sha256':sha(RAW/'scripts/merge_all_channel.py'),
  'source_operations':['remove non-increasing original rows','resample 5-minute grid with asfreq','long null runs >=24 samples filled zero','remaining gaps linear interpolation','positional concatenate common verified grids'],
  'published_raw_Time_generation_code_found':False,'explicit_timezone_conversion_in_published_clean_merge_scripts':False,'dst_diagnostics':diagnostics,
  'forecast_field_release_times_verified':False,'upstream_future_interpolation_risk_confirmed':True})
 # Evidence was fixed before any supervised model fitting.
 no_shift=[x for x in report if x['additional_hour_shift']==0 and x['channel']=='Day ahead forecast']
 summarize={tz:{'pairs':sum(x['paired_values'] for x in no_shift if x['hypothesis']==tz),
   'within_1MW':sum(x['within_1MW_count'] for x in no_shift if x['hypothesis']==tz)} for tz in TZS}
 decision={'selected':'pacific','iana_zone':'America/Los_Angeles','decision':'CONDITIONAL','confidence':'source-chain and direct hourly forecast-value corroboration; same-vintage official CSV unavailable',
   'candidate_reference_summary':summarize,'not_selected_by_forecast_model_MSE':True,'all_20_channels_share_verified_imputed_grid':True,
   'raw_interval_label':'hourly day-ahead steps support right-closed/hour-ending bucket; load 5-minute endpoint convention not independently fully proven',
   'completion_policy':'conservative raw_time+5min regardless start/end ambiguity, then +10min receipt assumption',
   'raw_to_utc':'tz_localize America/Los_Angeles, ambiguous/nonexistent -> NaT; exclude unresolved whole L+H windows',
   'unverified':['original raw Time creation code not published','point-in-time versions and receipts not archived','HA forecast external numeric match unavailable','EIA and TodayOutlook scope/vintage differ']}
 write_json(ART/'timezone_decision.json',decision);print('Clock decision',summarize,flush=True)
if __name__=='__main__':main()
