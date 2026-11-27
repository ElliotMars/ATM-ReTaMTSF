import numpy as np
import pytest,torch
from pivot_stage2_v3.data import MIMODataset
from pivot_stage2_v3.models import build_model
from pivot_stage2.metrics import masked_mse

@pytest.mark.parametrize('horizon',[24,72,168])
@pytest.mark.parametrize('strategy',['none','mean','latest','semantic','semantic_temporal','random','shuffled'])
def test_all_methods_share_numerical_windows_and_asof_pool(bundle,horizon,strategy):
 n,w=bundle;ds=MIMODataset(n,'train',horizon,nws_directory=w,strategy=strategy);a=ds[0]
 b=MIMODataset(n,'train',horizon,nws_directory=w,strategy='none')[0]
 assert a['sample_id']==b['sample_id'] and a['legal_text_pool_sha256']==b['legal_text_pool_sha256']
 for k in ('x_num','x_mask','y','y_mask'):assert torch.equal(a[k],b[k])
 assert a['last_observation_available_at']<=a['forecast_origin']<a['first_target_available_time']
 assert a['origin_time']<a['first_target_time']
 for row in a['text_metadata']:
  for d in row:assert d.get('assumed_available_at_ns',d.get('max_assumed_available_at_ns'))<=a['origin_time']

@pytest.mark.parametrize('horizon',[24,72,168])
def test_full_channel_batch_one_backward(bundle,horizon):
 n,w=bundle;a=MIMODataset(n,'train',horizon,nws_directory=w)[0]
 m=build_model({'name':'pivot','lookback':360,'horizon':horizon,'channels':20,'dim':16,'heads':4,'patch':16,'stride':8,'dropout':0})
 features={k:a[k][None] for k in ('x_num','x_mask','text_embeddings','text_mask','text_time_features')}
 p=m(**features);assert p.shape==(1,horizon,20) and torch.isfinite(p).all()
 loss=masked_mse(p,a['y'][None],a['y_mask'][None]);loss.backward()
 assert any(x.grad is not None and torch.isfinite(x.grad).all() for x in m.parameters())

def test_first_target_cutoff_would_admit_late_text_but_actual_origin_rejects(bundle):
 n,w=bundle;ds=MIMODataset(n,'train',24,nws_directory=w,strategy='latest');a=ds[0]
 actual=ds.store.eligible_bounds(a['origin_time'],3)[1];wrong=ds.store.eligible_bounds(a['first_target_time'],3)[1]
 assert wrong>actual
 for row in a['text_metadata']:
  assert all(x['assumed_available_at_ns']<=a['origin_time'] for x in row)

def test_strict_input_permission_masks_forecasts_and_imputed_cells_only(bundle):
 n,w=bundle;a=MIMODataset(n,'train',24,nws_directory=w,input_policy='benchmark')[0]
 ds=MIMODataset(n,'train',24,nws_directory=w,input_policy='strict_inputs');b=ds[0]
 cols=[ds.channels.index('Day ahead forecast'),ds.channels.index('Hour ahead forecast')]
 assert not b['x_mask'][:,cols].any()
 assert not b['x_mask'][::17,1].any()
 assert torch.equal(a['y'],b['y']) and torch.equal(a['y_mask'],b['y_mask']) and a['sample_id']==b['sample_id']

def test_verified_receipt_policy_is_naturally_empty_without_fabricating_timestamp(bundle):
 n,w=bundle;a=MIMODataset(n,'train',24,nws_directory=w,verified_receipt_only=True)[0]
 assert not a['text_mask'].any() and int(a['eligible_document_counts'].sum())==0
 assert all(not x for x in a['text_metadata'])

def test_future_labels_cannot_change_query_or_retrieval(bundle):
 n,w=bundle;ds=MIMODataset(n,'train',24,nws_directory=w);a=ds[0]
 ds.raw_values[360:]+=100000;ds.values[360:]+=100000
 b=ds[0]
 for k in ('x_num','text_embeddings','text_time_features','text_mask'):assert torch.equal(a[k],b[k])
 assert a['text_metadata']==b['text_metadata']

def test_future_embeddings_not_scored_before_filter(bundle):
 n,w=bundle;ds=MIMODataset(n,'train',24,nws_directory=w);origin=int(ds.times[359]+15*60*10**9)
 lo,hi=ds.store.eligible_bounds(origin,3);legal=set(ds.store.template_ids[lo:hi].tolist());base=ds.store.embeddings
 class Guard:
  def __getitem__(self,ids):
   assert set(np.asarray(ids).ravel().tolist())<=legal
   return base[ids]
 ds.store.embeddings=Guard();ds.store.semantic_cache.clear()
 try:assert ds[0]['text_mask'].any()
 finally:ds.store.embeddings=base
