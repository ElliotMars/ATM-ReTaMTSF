import yaml
from .common import ROOT,DATA,HORIZONS
MAIN=['naive','dlinear','patchtst','numeric_backbone','text_mean','latest','semantic','semantic_temporal','full_pivot']
ABLATIONS=['without_ctsr','without_str','without_temporal','without_fusion','random_eligible','shuffled_eligible','text_missing','topk1','topk8','lag1','lag6',
 'timezone_pacific_common','timezone_utc','timezone_fixed_pst','strict_inputs_full','strict_inputs_numeric']

def configuration(horizon,variant='full_pivot',seed=2024):
 if horizon not in HORIZONS or variant not in MAIN+ABLATIONS:raise ValueError('Unknown experiment')
 model={'name':'pivot','dim':32,'layers':1,'heads':4,'patch':16,'stride':8,'dropout':.1,'use_ctsr':True,'channel_top_k':4,'fusion':'cross_attention'}
 retrieval={'strategy':'semantic_temporal','top_k':4,'temporal_weight':.2,'lag_hours':3,'window_days':30,'input_policy':'benchmark'};tz='pacific'
 numerical=variant in ('naive','dlinear','patchtst','numeric_backbone','without_fusion','text_missing','strict_inputs_numeric')
 if numerical:model['fusion']='none';retrieval['strategy']='none'
 if variant=='naive':model['name']='persistence'
 if variant in ('dlinear','patchtst'):model['name']=variant
 if variant in ('text_mean','latest','semantic','semantic_temporal','without_ctsr'):model['use_ctsr']=False
 if variant in ('text_mean','without_str'):retrieval['strategy']='mean'
 if variant=='text_mean':model['fusion']='mean'
 if variant in ('latest','semantic'):retrieval['strategy']=variant
 if variant=='without_temporal':retrieval['strategy']='semantic'
 if variant=='random_eligible':retrieval['strategy']='random'
 if variant=='shuffled_eligible':retrieval['strategy']='shuffled'
 if variant in ('topk1','topk8'):retrieval['top_k']=int(variant[-1])
 if variant in ('lag1','lag6'):retrieval['lag_hours']=int(variant[-1])
 if variant.startswith('timezone_'):
  retrieval['common_sensitivity']=True;tz='utc' if variant=='timezone_utc' else 'fixed_pst' if variant=='timezone_fixed_pst' else 'pacific'
 if variant.startswith('strict_inputs'):retrieval['input_policy']='strict_inputs'
 return {'dataset':'caiso','data_directory':str(DATA/('caiso_'+tz)),'horizon':horizon,'variant':variant,'enabled':True,'seed':seed,'formal_seeds':[2024,2025,2026],
  'device':'auto','cpu_threads':2,'batch_size':8,'learning_rate':.001,'weight_decay':.0001,'epochs':30,'patience':5,'amp':True,'selection_metric':'mse_standardized',
  'model':model,'retrieval':retrieval,'timezone_hypothesis':tz,'comparison_scope':'common_timezone_rows' if retrieval.get('common_sensitivity') else 'default_pacific_rows',
  'information_permission':'WMO issue + lag; original numerical archives conditional; strict_inputs is a sensitivity, not verified historical receipt'}

def generate():
 d=ROOT/'configs/pivot_stage2_v3/caiso';d.mkdir(parents=True,exist_ok=True)
 for h in HORIZONS:
  for v in MAIN+ABLATIONS:
   p=d/f'H{h}_{v}.yaml';s=yaml.safe_dump(configuration(h,v),sort_keys=False,allow_unicode=True)
   if p.exists() and p.read_text()!=s:raise ValueError('Changed frozen config '+str(p))
   p.write_text(s)
if __name__=='__main__':generate()
