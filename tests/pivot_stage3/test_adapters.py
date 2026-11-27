"""Probe the actual read-only Stage 2 candidate stores without fitting models."""
import numpy as np
import pytest
import torch

from pivot_stage3.data import Windows, batchify, HOUR, PAD_TIME
from pivot_stage3.models import PIVOT
from pivot_stage3.settings import config


@pytest.mark.parametrize('name,horizon',[('stocknet',5),('jena',168),('caiso',168)])
def test_real_candidate_legality_and_target_identity(name,horizon):
    c=config(name,horizon,'full_pivot')
    data=Windows(c,'test')
    sample=data[len(data)//2]
    pool=sample['candidates']
    valid=pool['ids']>=0
    assert valid.any()
    assert np.all(pool['available'][valid]<=sample['origin'])
    if name=='stocknet':
        docs,_,_,available,_=data.store
        for channel in range(c['channels']):
            ids=pool['ids'][0,channel][valid[0,channel]]
            assert all(docs[i].get('entity_id') in (data.channels[channel],None) for i in ids)
            assert np.all(available[ids]>sample['origin']-720*HOUR)
        assert np.all(pool['valid_time'][valid]==PAD_TIME)
    elif name=='jena':
        values,legal,_,rows=data.store.pool(sample['origin'],sample['targets'],12)
        assert np.array_equal(valid.sum(-1),np.repeat(legal.sum(-1)[:,None],c['channels'],axis=1))
        assert not valid[-1].any()
        expected=np.broadcast_to(sample['targets'][:,None,None],valid.shape)
        assert np.array_equal(pool['valid_time'][valid],expected[valid])
        assert np.array_equal(pool['ids'][valid]//7,np.broadcast_to(rows[:,None,None],valid.shape)[valid])
    else:
        lo,hi=data.store.eligible_bounds(sample['origin'],3,30)
        assert np.all((pool['ids'][valid]>=lo)&(pool['ids'][valid]<hi))
        assert np.all(pool['valid_time'][valid]==PAD_TIME)


def test_real_jena_missing_tail_is_numerical():
    torch.set_num_threads(2)
    c=config('jena',168,'semantic_temporal')
    data=Windows(c,'test')
    b=batchify([data[len(data)//2]],'cpu')
    model=PIVOT(c).eval()
    with torch.inference_mode():
        p=model(b);numeric=model(b|{'candidates':None})
    assert torch.equal(p[:,-13:],numeric[:,-13:])


def test_real_stocknet_lag_sensitivities_preserve_samples_and_permission():
    baseline=Windows(config('stocknet',1,'full_pivot'),'test')
    ix=len(baseline)//2
    for v,lag in [('lag0',0),('lag3',3)]:
        data=Windows(config('stocknet',1,v),'test')
        a=data[ix]
        assert a['sample_id']==baseline.numeric(ix)['sample_id']
        p=a['candidates']; valid=p['ids']>=0
        docs=data.store[0]
        assert all(p['available'][valid]==np.array([docs[i]['issued_at_ns']+lag*HOUR for i in p['ids'][valid]]))
