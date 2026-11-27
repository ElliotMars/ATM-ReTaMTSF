import numpy as np
import pytest
import torch

from pivot_stage3.coherence import coherence, select
from pivot_stage3.models import PIVOT, UtilityScorer, NumericalEncoder, rank, candidate_view, MIN_TIME
from pivot_stage3.settings import config, teacher_policy
from pivot_stage3.workflow import folds, utility_targets, resume, save_epoch
from pivot_stage3.metrics import ranking_metrics


@pytest.fixture(autouse=True)
def cpu():
    torch.set_num_threads(2)


@pytest.mark.parametrize('length',[20,360])
def test_welch_exact_scale_invariant_and_degenerate(length):
    g=torch.Generator().manual_seed(100)
    x=torch.randn(1,length,1,generator=g)
    x=torch.cat((x,-4*x+20,torch.ones_like(x),torch.randn(x.shape,generator=g)),dim=-1)
    m=torch.ones_like(x,dtype=torch.bool)
    a,valid=coherence(x,m)
    assert valid[0,0,1] and a[0,0,1]==pytest.approx(1,abs=1e-5)
    assert a[0,0,1]>a[0,0,3]
    assert not valid[0,:,2].any()
    ids,mask,_=select(x,m)
    assert ids[0,0,0]==1 and mask[0,0,0]
    assert not ((ids==torch.arange(4)[None,:,None]) & mask).any()
    m[:,4:,1]=False
    assert not coherence(x,m)[1][0,0,1]


def make(c,explicit=False):
    h,channels,length=c['horizon'],c['channels'],c['lookback']
    g=h if explicit else 1
    local=torch.arange(3).expand(1,g,channels,3).clone()
    mask=torch.tensor([4,5,100]).expand_as(local).clone()
    vt=torch.arange(20,20+h).reshape(1,h,1,1).expand_as(local).clone() if explicit else torch.full_like(local,MIN_TIME)
    pool=dict(local=local,ids=local.clone(),body_ids=local.clone(),available=mask,valid_time=vt,
              scores=torch.zeros((*local.shape,3)),metadata=torch.zeros((*local.shape,6)),
              descriptions=torch.randn(1,channels,384),raw=torch.zeros_like(local,dtype=torch.float32),
              bank=torch.randn(1,3,384))
    pool['scores'][...,0]=torch.tensor([.9,.8,100.])
    return dict(x=torch.randn(1,length,channels),xmask=torch.ones(1,length,channels,dtype=torch.bool),
                y=torch.randn(1,h,channels),ymask=torch.ones(1,h,channels,dtype=torch.bool),
                origins=torch.tensor([10]),targets=torch.arange(20,20+h)[None],candidates=pool)


@pytest.mark.parametrize('explicit',[False,True])
def test_future_text_and_labels_cannot_change_reranking_or_forecast(explicit):
    c=config('stocknet',3,'full_pivot')|dict(channels=3,k=4)
    b=make(c,explicit)
    model=PIVOT(c).eval()
    scorer=UtilityScorer(c).eval().requires_grad_(False)
    feature=NumericalEncoder(c).eval().requires_grad_(False)
    initial, ids=model(b,scorer,feature,True)
    assert all((x!=2).all() and x.shape[-1]==4 for x in ids)
    b['candidates']['bank'][:,2]=float('nan')
    b['candidates']['metadata'][...,2,:]=float('nan')
    b['y']*=500
    b['ymask'].zero_()
    prediction,new_ids=model(b,scorer,feature,True)
    assert torch.equal(initial,prediction)
    assert all(torch.equal(a,z) for a,z in zip(ids,new_ids))


def test_target_time_exact_and_empty_identity():
    c=config('stocknet',3,'semantic_temporal')|dict(channels=3)
    b=make(c,True)
    b['candidates']['valid_time'][:,1,:]+=1
    assert not candidate_view(b['candidates'],b,slice(0,3))['mask'][:,1].any()
    m=PIVOT(c).eval()
    p=m(b);num=m(b|{'candidates':None})
    assert torch.equal(p[:,1],num[:,1])
    b['candidates']['local'].fill_(-1)
    assert torch.equal(m(b),num)


def test_signed_error_improvement_changes_order():
    y=torch.tensor([[[1.]]])
    n=torch.tensor([[[0.]]])
    t=torch.tensor([[[[3.,1.]]]])
    actual=utility_targets(n,t,y,torch.ones_like(t,dtype=torch.bool))
    assert actual.tolist()==[[[[-3.,1.]]]]
    semantic=torch.tensor([.9,.8])
    assert rank(semantic,torch.ones(2,dtype=torch.bool),1).item()==0
    reordered=rank(semantic+actual.flatten()/3,torch.ones(2,dtype=torch.bool),1)
    assert reordered.item()==1
    m=ranking_metrics(actual.flatten().numpy(),np.array([-1,2]),semantic.numpy(),1)
    assert m['ndcg']==m['positive_precision']==m['pairwise_accuracy']==1


def test_chronological_oof_purges_target_availability_and_holds_out_warmup():
    class Clock:
        split='train'
        origin_times=np.arange(100)*10
        target_end=origin_times+24
        target_available=target_end+8
        def __len__(self):return 100
    clock=Clock()
    output=list(folds(clock))
    assert [sup[0] for _,_,sup in output]==[40,60,80]
    for _,pre,sup in output:
        assert clock.target_available[pre].max()<clock.origin_times[sup].min()
        assert not set(pre)&set(sup)
    clock.split='test'
    with pytest.raises(ValueError,match='require Train'):
        list(folds(clock))


def test_scorer_gradients_and_checkpoint_resume(tmp_path):
    c=config('stocknet',3,'full_pivot')|dict(channels=3)
    b=make(c)
    m=PIVOT(c)
    scorer=UtilityScorer(c)
    enc=m.encoder.eval().requires_grad_(False)
    opt=torch.optim.AdamW(scorer.parameters(),lr=.01)
    nparam=sum(p.numel() for p in m.parameters())
    with torch.no_grad():
        z=enc(b['x'],b['xmask'])
    u,view=m.utilities(b,scorer,enc,b['candidates'],slice(0,3),z)
    assert u.shape==(1,3,3,3) and u.isfinite().all()
    (u[view['mask']]-1.).abs().mean().backward()
    assert scorer.horizon.weight.grad.abs().sum()>0
    opt.step()
    path=tmp_path/'state.pt'
    save_epoch(path,scorer,opt,0,{'steps':1})
    clone=UtilityScorer(c)
    optimizer=torch.optim.AdamW(clone.parameters(),lr=.01)
    assert resume(path,clone,optimizer,'cpu')==(1,{'steps':1})
    assert all(torch.equal(a,b) for a,b in zip(scorer.parameters(),clone.parameters()))
    assert sum(p.numel() for p in m.parameters())==nparam


@pytest.mark.parametrize('dataset', ['stocknet','jena','caiso'])
def test_policy_sharing_is_explicit(dataset):
    h=3 if dataset=='stocknet' else 24
    base=teacher_policy(config(dataset,h,'full_pivot'))
    assert base==teacher_policy(config(dataset,h,'without_synthesis'))
    assert base!=teacher_policy(config(dataset,h,'semantic_utility'))
    assert base!=teacher_policy(config(dataset,h,'metadata_only'))
    assert base!=teacher_policy(config(dataset,h,'shuffled_content'))
    if dataset=='caiso':
        assert base!=teacher_policy(config(dataset,h,'strict_inputs_full'))
        assert base!=teacher_policy(config(dataset,h,'lag6'))


def test_estimated_coherence_agrees_with_independent_welch():
    from scipy.signal.windows import hann
    rng=np.random.default_rng(77)
    a=rng.normal(size=360).astype(np.float32)
    b=np.roll(a,6)+rng.normal(scale=.2,size=360)
    # Match the implementation's per-segment energy scaling before an
    # independent scalar calculation of the component estimates.
    def frames(x):
        return np.lib.stride_tricks.sliding_window_view(x,64)[::32]
    def spectrum(x):
        parts=frames(x)
        normalized=(parts-parts.mean(-1,keepdims=True))/parts.std(-1,keepdims=True)
        return np.fft.rfft(normalized*hann(64,sym=False),axis=1)[:,1:]
    A,B=spectrum(a),spectrum(b)
    expected=np.mean(np.abs((A.conj()*B).mean(0))**2/
                     ((np.abs(A)**2).mean(0)*(np.abs(B)**2).mean(0)))
    x=torch.tensor(np.stack((a,b),-1))[None]
    got,valid=coherence(x,torch.ones_like(x,dtype=torch.bool))
    assert valid[0,0,1] and float(got[0,0,1])==pytest.approx(expected,abs=1e-6)


def test_learned_utility_reorders_semantically_higher_harmful_text():
    torch.manual_seed(15)
    c=config('stocknet',1,'full_pivot')|dict(channels=1,width=8,k=1)
    scorer=UtilityScorer(c)
    z=torch.zeros(1,1,8);description=torch.zeros(1,1,384);steps=torch.tensor([0])
    metadata=torch.zeros(1,1,1,2,6)
    text=torch.zeros(1,1,1,2,384)
    text[...,0,0]=1;text[...,1,1]=1
    target=torch.tensor([[[[-1.,1.]]]])
    opt=torch.optim.AdamW(scorer.parameters(),lr=.04)
    for _ in range(35):
        u=scorer(z,description,scorer.text(text),metadata,steps)
        loss=torch.nn.functional.huber_loss(u,target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.inference_mode():
        u=scorer(z,description,scorer.text(text),metadata,steps).flatten()
    assert u[0]<0<u[1]
    score=torch.tensor([.9,.8])+u.clamp(-3,3)/3
    assert score.argmax()==1
