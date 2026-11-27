from pivot_stage2_v3.train import run
from pivot_stage2_v3.configurations import configuration
from pivot_stage2_v3.suite import plans

def test_single_real_shape_step_checkpoint_resume(bundle,tmp_path):
 n,w=bundle;c=configuration(24);c.update(data_directory=str(n),device='cpu');c['retrieval']['nws_directory']=str(w)
 a=run(c,tmp_path/'run1',smoke=True);b=run(c,tmp_path/'run2',smoke=True,resume=tmp_path/'run1/latest.pt')
 assert a['optimizer_steps']==b['optimizer_steps']==1
 assert a['checkpoint_roundtrip'] and b['checkpoint_roundtrip'] and b['no_text_finite']

def test_frozen_experiment_matrix_and_independent_controls():
 assert len(plans('main'))==81 and len(plans('ablations'))==144 and len(plans('pilot'))==27
 assert all(j['seed']==2024 and not j['formal_training'] for j in plans('pilot'))
 assert configuration(24,'strict_inputs_full')['retrieval']['input_policy']=='strict_inputs'
 assert configuration(24,'without_temporal')['retrieval']['strategy']=='semantic'
 assert configuration(24,'without_fusion')['model']['fusion']=='none'
 assert configuration(24,'timezone_utc')['retrieval']['common_sensitivity']
