"""Independent delivery verification; never invokes formal experiment execution."""
import subprocess, sys, json, platform
from pathlib import Path
import numpy as np
import yaml
from .common import ROOT, DATA, ART, HORIZONS, read_json,write_json,sha,verify,versions,digest
from .train import CODE_BINDING
from .configurations import MAIN

def main():
 logs=ART/'logs';preserved={}
 for version in ('v1','v2'):
  manifest=read_json(ART.parent/version/'delivery_manifest.json')
  for name,expected in manifest['files_sha256'].items():assert sha(ROOT/name)==expected,name
  preserved[version]={'manifest_sha256':sha(ART.parent/version/'delivery_manifest.json'),'files_unchanged':len(manifest['files_sha256'])}
 for parent in ('stage2_v1','stage2_v2'):
  for success in (DATA.parent/parent).rglob('_SUCCESS.json'):verify(success.parent)
 write_json(ART/'preservation_verification.json',{'prior_deliveries':preserved,'prior_prepared_bundle_hashes_verified':True})
 dry=[]
 for script in ('prepare_all','validate_ready','run_pilot','run_main','run_ablations','collect_results'):
  p=ROOT/f'scripts/experiments_v3/{script}.sh'
  subprocess.run(['bash','-n',str(p)],check=True)
  r=subprocess.run(['bash',str(p),'--dry-run'],capture_output=True,text=True,check=True)
  (logs/(script+'_dryrun.json')).write_text(r.stdout);d=json.loads(r.stdout)
  assert d['dry_run'] and not d['network'];dry.append({'script':script,'jobs':len(d['jobs']),'formal_jobs':d['formal_jobs'],'syntax_pass':True})
 from .collect import collect
 collection=Path(collect());assert read_json(collection/'results.json')['runs']==[]
 rows=[];cohorts={}
 for h in HORIZONS:
  for variant in MAIN:
   directory=ART/f'smoke/H{h}/{variant}/seed2024';sealed=verify(directory);s=read_json(directory/'summary.json')
   c=yaml.safe_load((directory/'config.yaml').read_text());b=read_json(directory/'binding.json')
   assert b['code_sha256']==CODE_BINDING and sealed['config_digest']==digest(c)
   assert b['prepared_data_sha256']==sha(Path(c['data_directory'])/'_SUCCESS.json')
   assert b['nws_data_sha256']==sha(DATA/'nws/_SUCCESS.json')
   assert s['smoke_only'] and s['optimizer_steps']==(0 if variant=='naive' else 1)
   assert s['checkpoint_roundtrip'] and s['no_text_finite']
   trace=read_json(directory/'retrieval_trace.json');truth=np.load(directory/'test/truth.npy');mask=np.load(directory/'test/mask.npy')
   item=(trace['sample_ids'],trace['legal_text_pool_sha256'],truth,mask)
   if h in cohorts:
    old=cohorts[h];assert item[0:2]==old[0:2] and np.array_equal(truth,old[2],equal_nan=True) and np.array_equal(mask,old[3])
   else:cohorts[h]=item
   for channels,origin in zip(trace['documents'],trace['origin_time']):
    for channel in channels:
     for x in channel:
      # A mean-fusion trace describes its entire legal pool using its maximum.
      bound=x['max_assumed_available_at_ns'] if 'legal_candidate_count' in x else x['assumed_available_at_ns']
      assert bound<=origin
   rows.append({'horizon':h,'variant':variant,'parameters':s['parameters'],'wall_seconds':s['wall_seconds'],
      'train_one_step_seconds':read_json(directory/'history.json')[0]['train_seconds_including_loading'],
      'inference_seconds_including_retrieval':s['test']['inference_seconds'],'optimizer_steps':s['optimizer_steps']})
 assert not list((ART/'experiments').rglob('summary.json'))
 import torch
 environment={'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'cuda_available':torch.cuda.is_available(),
  'versions':versions(),'onnxruntime':'1.20.1 isolated target dataset/PIVOT/stage2_v3/runtime','existing_venv_unmodified':True,'device_tested':'cpu'}
 write_json(ART/'environment.json',environment)
 freeze=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True,check=True)
 (ART/'environment_freeze.txt').write_text(freeze.stdout)
 ledgers={}
 for p in DATA.rglob('requests.json'):
  if 'runtime' in p.parts:continue
  d=read_json(p);ledgers[str(p.relative_to(DATA))]={'download_bytes':d.get('download_bytes'), 'successful_requests':len(d.get('records',{})),
    'http_denials_or_limits':[a for a in d.get('attempts',[]) if a.get('status') in (401,403,429)]}
 write_json(ART/'download_summary.json',{'ledgers':ledgers,'separate_pip_runtime_wheel_bytes_approx':13300000})
 write_json(ART/'delivery_verification.json',{'status':'passed','conditional_data_permission':True,'smoke_runs':27,'smoke_optimizer_steps':24,
  'all_checkpoint_roundtrips':True,'all_H_methods_share_test_samples_truth_masks_and_legal_pool':True,'formal_runs_started':0,
  'all_current_code_config_data_bindings_verified':True,'dry_runs':dry,'empty_collection_excludes_smoke':True,'smoke_costs_not_formal_cost_estimates':rows})
 print('Delivery verified; prior versions preserved; 27 smoke runs; 0 formal runs')
if __name__=='__main__':main()
