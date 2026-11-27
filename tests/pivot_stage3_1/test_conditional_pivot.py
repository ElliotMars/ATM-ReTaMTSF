import itertools

import numpy as np
import pytest
import torch

from pivot_stage3.models import MIN_TIME
from pivot_stage3.workflow import utility_targets
from pivot_stage3_1.coherence import pairwise_pearson, reliability_weight, scores, select
from pivot_stage3_1.models import PIVOT, ConditionalScorer, NumericalEncoder
from pivot_stage3_1.retrieval import greedy, legal_view
from pivot_stage3_1.settings import config, policy
from pivot_stage3_1.teacher import attention_terms, extensions, set_baseline, teacher_loss
from pivot_stage3_1.train import inputs
from pivot_stage3_1.workflow import sparse_labels, check_records, folds


@pytest.fixture(autouse=True)
def seeded():
    torch.set_num_threads(2)
    torch.manual_seed(19)


def make(c,explicit=False):
    h,n,L=c['horizon'],c['channels'],c['lookback']
    g=h if explicit else 1
    shape=(1,g,n,5)
    ids=torch.arange(5).expand(shape).clone()
    targets=torch.arange(20,20+h)[None]
    valid=(targets[:,:,None,None].expand(shape).clone() if explicit else torch.full(shape,MIN_TIME))
    supplied=torch.randn(1,5,384)
    scores=torch.zeros((*shape,3))
    scores[...,0]=torch.tensor([.9,.8,.6,.4,100.])
    pool=dict(local=ids,ids=ids.clone(),body_ids=ids.clone(),valid_time=valid,
              available=torch.tensor([1,2,3,4,100]).expand(shape).clone(),scores=scores,raw=torch.zeros(shape),
              metadata=torch.randn((*shape,6)),bank=supplied,descriptions=torch.randn(1,n,384))
    return dict(x=torch.randn(1,L,n),xmask=torch.ones(1,L,n,dtype=torch.bool),
                y=torch.randn(1,h,n),ymask=torch.ones(1,h,n,dtype=torch.bool),
                origins=torch.tensor([10]),targets=targets,candidates=pool)


@pytest.mark.parametrize('u,expected',[
    ([.2,.4,.3,.1,100.],4),
    ([.2,-3.,.1,-.1,100.],2),
    ([-1.,-2.,-3.,-4.,100.],0),
    ([0.,0.,0.,0.,100.],0),
])
def test_admission_ignores_high_semantics_and_illegal_utility(u,expected):
    legal=torch.tensor([1,1,1,1,0],dtype=torch.bool)
    prior=torch.tensor([.1,99.,.2,.4,1e5])
    score=torch.tensor(u)
    idx,valid=greedy(prior,legal,4,lambda _:score,threshold=0.)
    assert int(valid.sum())==expected
    assert all(legal[idx[valid]]) and all(score[idx[valid]]>0)
    assert len(set(idx[valid].tolist()))==expected


def test_stopping_per_row_and_padding():
    legal=torch.tensor([[1,1,0],[1,0,0]],dtype=torch.bool)
    t=torch.zeros(2,dtype=torch.long)
    def update(i,take):
        t.add_(1)
    def estimate(allowed):
        return torch.stack((torch.full((3,),float(t[0])-1),torch.ones(3)))
    ind,v=greedy(torch.zeros_like(legal,dtype=torch.float32),legal,4,estimate,update,threshold=0.)
    assert v.sum(-1).tolist()==[0,1] and v.shape[-1]==4


@pytest.mark.parametrize('explicit',[False,True])
def test_horizon_switch_checkpoint_and_future_permissions(explicit,tmp_path):
    c=config('stocknet',3)|{'channels':3}
    b=make(c,explicit)
    if not explicit:
        # Each implicit group must carry identical metadata across forecast steps.
        assert b['candidates']['local'].size(1)==1
    if explicit:
        b['candidates']['valid_time'][:,1]+=1
        assert not legal_view(b['candidates'],b,slice(0,3))['mask'][:,1].any()
    m=PIVOT(c).eval()
    scorer=ConditionalScorer(c).eval()
    with torch.no_grad():
        scorer.offset.bias.fill_(4.)
    encoder=m.encoder
    with torch.inference_mode():
        result,ids=m(b,scorer,encoder,True)
        b['candidates']['bank'][:,4]=float('nan')
        b['candidates']['metadata'][...,4,:]=float('nan')
        b['y']*=500
        assert torch.equal(result,m(b,scorer,encoder))
        assert all((z!=4).all() for z in ids)
        numerical=m({k:v for k,v in b.items() if k!='candidates'})
        if explicit:
            assert torch.equal(result[:,1],numerical[:,1])
        ctrl=config('stocknet',3,'channelwise_retrieval')|{'channels':3}
        other=PIVOT(ctrl).eval()
        path=tmp_path/'forecast.pt'
        torch.save(m.state_dict(),path)
        other.load_state_dict(torch.load(path,weights_only=True))
        s=ConditionalScorer(ctrl).eval()
        s.load_state_dict(scorer.state_dict())
        pred,selection=other(b,s,other.encoder,True)
        assert set(m.state_dict())==set(other.state_dict())
        assert torch.equal(other({k:v for k,v in b.items() if k!='candidates'}),numerical)
        assert not torch.equal(pred[:,0],pred[:,2])
        if not explicit:
            assert torch.equal(selection[0][:,0],selection[0][:,2])
        zero=PIVOT(c|{'utility_threshold':1e6}).eval()
        zero.load_state_dict(m.state_dict())
        assert torch.equal(zero(b,scorer,encoder),numerical)


def test_teacher_incremental_attention_matches_direct_and_has_qk_gradients():
    c=config('stocknet',3)|{'channels':3}
    b=make(c)
    m=PIVOT(c)
    z,bank=m.prepare(b)
    view,_,base,text=m.region(b,z,bank,slice(0,3))
    logits,value=attention_terms(m,base,text,view['metadata'])
    for size in (0,1,2,3):
        shape=view['mask'].shape[:-1]
        ctx=torch.arange(size).expand((*shape,size))
        cm=ctx>=0
        before,v,log_mass=set_baseline(m,base,logits,value,ctx,cm)
        extra=torch.full((*shape,1),size,dtype=torch.long)
        after=extensions(m,base,logits,value,extra,v,log_mass)[...,0]
        direct=m.set_forecast(base,text,view['metadata'],torch.cat((ctx,extra),-1),
                              torch.cat((cm,extra>=0),-1))
        assert torch.allclose(after,direct,atol=1e-7,rtol=1e-6)
        if not size:
            assert torch.equal(before,m.head(base).squeeze(-1))
    loss,counts=teacher_loss(m,b,torch.zeros(3),torch.ones(3),torch.Generator().manual_seed(9))
    loss.backward()
    assert (counts>0).all()
    assert m.fusion.q.weight.grad.norm()>0 and m.fusion.k.weight.grad.norm()>0
    arrays=sparse_labels(m.eval(),b,{'mean':[0]*3,'scale':[1]*3},torch.Generator().manual_seed(1))
    check_records(arrays)
    assert (arrays['context']>=0).any() and (arrays['context']<0).all(-1).any()
    assert (arrays['added']<4).all() and (arrays['context']<4).all()
    assert not (arrays['context']==arrays['added'][:,None]).any()
    for row in [0,len(arrays['utility'])//2,len(arrays['utility'])-1]:
        t,ch=arrays['step'][row],arrays['channel'][row]
        choice=torch.as_tensor(arrays['context'][row].astype(np.int64))
        target=torch.as_tensor(arrays['added'][row].astype(np.int64))
        a=choice.clamp_min(0).expand(1,3,3,-1)
        am=(choice>=0).expand_as(a)
        d=target.expand(1,3,3,1)
        n=m.set_forecast(base,text,view['metadata'],a,am)
        m1=m.set_forecast(base,text,view['metadata'],torch.cat((a,d),-1),torch.cat((am,d>=0),-1))
        expected=(n-b['y']).square()-(m1-b['y']).square()
        assert arrays['utility'][row]==pytest.approx(float(expected[0,t,ch].detach()),abs=2e-6)


def test_learned_redundancy_changes_choice_with_same_scorer():
    # An oracle Teacher predicts 2 if A or B are present, plus 1 when C is present.
    def loss(s):
        y=2*bool(set(s)&{0,1})+int(2 in s)
        return (3-y)**2
    c=config('stocknet',1)|{'width':16}
    m=ConditionalScorer(c)
    embeddings=torch.zeros(3,384)
    embeddings[:,:3]=torch.eye(3)
    contexts=[s for n in range(3) for s in itertools.combinations(range(3),n)]
    h=torch.zeros(len(contexts),48)
    ctx=torch.tensor([list(s)+[0]*(2-len(s)) for s in contexts])
    mask=torch.arange(2)[None,:]<torch.tensor([len(s) for s in contexts])[:,None]
    valid=torch.tensor([[k not in s for k in range(3)] for s in contexts])
    target=torch.tensor([[loss(s)-loss((*s,k)) for k in range(3)] for s in contexts]).float()/4
    opt=torch.optim.AdamW(m.parameters(),lr=.025)
    for _ in range(150):
        tokens=m.text(embeddings)
        pred=m.from_context(h,tokens.expand(len(contexts),-1,-1),tokens[ctx],mask)
        obj=torch.nn.functional.huber_loss(pred[valid],target[valid])
        opt.zero_grad(set_to_none=True)
        obj.backward()
        opt.step()
    with torch.inference_mode():
        tokens=m.text(embeddings)
        p=m.from_context(h,tokens.expand(len(contexts),-1,-1),tokens[ctx],mask)
        perm=m.from_context(h,tokens.expand(len(contexts),-1,-1),tokens[ctx.flip(-1)],mask.flip(-1))
        assert torch.allclose(p,perm)
        after_a=contexts.index((0,))
        assert p[0,1]>p[0,2] and p[after_a,1]<p[after_a,2]
        prior=torch.tensor([.1,.07,.01])
        def retrieve(conditional):
            selected=[]
            return greedy(prior,torch.ones(3,dtype=torch.bool),2,
                lambda mask:p[contexts.index(tuple(sorted(selected)))],
                lambda slot,take:selected.append(int(slot)) if take else None,
                conditional=conditional)[0].tolist()
        assert set(retrieve(False))=={0,1}
        assert set(retrieve(True)) in ({0,2},{1,2})


def test_pairwise_pearson_matches_masked_numpy_and_constants():
    rng=np.random.default_rng(3)
    x=rng.normal(size=(1,20,4))
    x[0,:,3]=1
    mask=rng.random(x.shape)>.15
    x[0,3,2]=np.nan
    result,valid,count=pairwise_pearson(torch.tensor(x),torch.tensor(mask))
    for i,j in itertools.product(range(4),repeat=2):
        select=mask[0,:,i]&mask[0,:,j]&np.isfinite(x[0,:,i])&np.isfinite(x[0,:,j])
        u,v=x[0,select,i],x[0,select,j]
        assert int(count[0,i,j])==len(u)
        if len(u)>=8 and u.std()>0 and v.std()>0:
            assert valid[0,i,j] and float(result[0,i,j])==pytest.approx(np.corrcoef(u,v)[0,1],abs=1e-6)
        else:
            assert not valid[0,i,j]


def test_reliability_weights_and_fallback():
    assert torch.allclose(reliability_weight(torch.arange(2,6)),torch.tensor([0.,1/3,1/2,3/5]))
    c=config('stocknet',1)
    x=torch.randn(1,20,3)
    x[...,1]=-x[...,0]
    m=torch.ones_like(x,dtype=torch.bool)
    m[:,7,1]=m[:,11,1]=False
    score,valid,stats=scores(x,m,c)
    assert stats['pearson_only'][0,0,1] and score[0,0,1]==pytest.approx(1.)
    assert valid[0,0,1] and not valid[0,0,0]
    ids,ok,_=select(x,m,c)
    assert ids.shape[-1]==4 and ids[0,0,0]==1 and not ok[...,2:].any()
    m.zero_()
    model=NumericalEncoder(c)
    assert torch.equal(model(x,m),model.patch(x,m))


def test_policy_sharing_and_crossfit_purge():
    c=config('caiso',24)
    for variant in ('singleton_fixed','singleton_adaptive','conditional_fixed'):
        other=config('caiso',24,variant)
        assert policy(c,'teacher')==policy(other,'teacher')
        assert policy(c,'scorer')==policy(other,'scorer')
    assert policy(c,'teacher')==policy(config('caiso',24,'without_retrieval_horizon'),'teacher')
    assert policy(c,'scorer')!=policy(config('caiso',24,'without_retrieval_horizon'),'scorer')
    assert policy(c,'labels')!=policy(config('caiso',24,'strict_inputs_full'),'labels')
    class Series:
        split='train'
        origin_times=np.arange(100)*10
        target_available=origin_times+35
        def __len__(self):return 100
    s=Series()
    result=list(folds(s,False))
    assert [o[0] for _,p,o in result]==[40,60,80]
    for _,p,o in result:
        assert set(p).isdisjoint(o) and s.target_available[p].max()<s.origin_times[o].min()
    s.split='test'
    with pytest.raises(ValueError):
        list(folds(s,False))


def test_explicit_time_required_for_jena_before_label_and_inference():
    c=config('jena',24)|{'channels':3}
    b=make(c,True)
    pool=b['candidates']
    pool['valid_time'][...,0]=MIN_TIME
    view=legal_view(pool,b,slice(0,24),True)
    assert not view['mask'][...,0].any()
    model=PIVOT(c)
    labels=sparse_labels(model,b,{'mean':[0]*3,'scale':[1]*3},torch.Generator().manual_seed(1))
    assert not (labels['added']==0).any()
    assert not (labels['context']==0).any()
    scorer=ConditionalScorer(c)
    with torch.no_grad():
        scorer.offset.bias.fill_(4.)
        _,picked=model(inputs(b),scorer,model.encoder,True)
    assert all((ids!=0).all() for ids in picked)
