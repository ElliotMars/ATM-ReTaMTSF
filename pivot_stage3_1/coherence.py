"""Pairwise Pearson and reliability shrinkage of common-segment Welch coherence."""
import torch

from pivot_stage3.coherence import coherence as welch
from pivot_stage3.coherence import select as legacy_select


@torch.no_grad()
def pairwise_pearson(x, mask, minimum=8):
    observed = (mask & x.isfinite()).transpose(1,2)
    w = observed.double()
    x = torch.where(observed,x.transpose(1,2).double(),0.)
    # Subtracting an arbitrary per-channel constant improves numerical stability.
    x = torch.where(observed, x-x.sum(-1,keepdim=True)/w.sum(-1,keepdim=True).clamp_min(1),0.)
    count = w @ w.transpose(1,2)
    sums = x @ w.transpose(1,2)
    safe_count = count.clamp_min(1)
    ss = (x.square() @ w.transpose(1,2) - sums.square()/safe_count).clamp_min(0)
    cov = x @ x.transpose(1,2) - sums*sums.transpose(1,2)/safe_count
    denominator = (ss*ss.transpose(1,2)).sqrt()
    valid = (count>=minimum) & (denominator>1e-12)
    score = torch.where(valid,(cov/denominator.clamp_min(1e-12)).clamp(-1,1),0.)
    return score.float(), valid, count


@torch.no_grad()
def common_segments(x, mask, segment=None):
    length=x.size(1)
    segment=segment or (8 if length<=32 else min(64,length//2))
    if segment<4 or length<segment:
        return x.new_zeros(x.size(0),x.size(2),x.size(2))
    eligible=(mask & x.isfinite()).transpose(1,2).unfold(-1,segment,segment//2).all(-1)
    values=torch.where(mask & x.isfinite(),x.float(),0.).transpose(1,2)
    frames=values.unfold(-1,segment,segment//2)
    eligible=eligible & ((frames-frames.mean(-1,keepdim=True)).square().mean(-1)>1e-12)
    valid=eligible.float()
    return valid @ valid.transpose(1,2)


def reliability_weight(segments, shrinkage=2.):
    support=(segments-2).clamp_min(0)
    return torch.where(segments>=3,support/(support+shrinkage).clamp_min(1e-12),0.)


@torch.no_grad()
def scores(x,mask,c,segment=None):
    corr,pvalid,observations=pairwise_pearson(x,mask,c['min_pair_observations'])
    coh,cvalid=welch(x,mask,segment)
    seg=common_segments(x,mask,segment)
    weight=reliability_weight(seg,c['reliability_lambda'])
    weight=torch.where(cvalid,torch.where(pvalid,weight,1.),0.)
    valid=cvalid | pvalid
    ranking=weight*coh+(1-weight)*corr.abs()
    method=c['coherence']
    if method=='coherence':
        ranking,valid=coh,cvalid
    if method=='pairwise_pearson':
        ranking,valid=corr.abs(),pvalid
    diagonal=torch.eye(x.size(-1),dtype=torch.bool,device=x.device)
    return ranking,valid & ~diagonal,dict(pearson=corr,coherence=coh,weight=weight,segments=seg,
        observations=observations,pearson_only=pvalid & ~cvalid & ~diagonal,
        coherence_only=cvalid & ~pvalid & ~diagonal)


@torch.no_grad()
def select(x,mask,c):
    k=c['ctsr_k']
    if c['coherence'] in ('stage2','random'):
        mask=mask & x.isfinite()
        x=torch.where(mask,x,0.)
        ids,valid,rank=legacy_select(x,mask,c['coherence'],k,torch.Generator().manual_seed(c['seed']))
    else:
        ranking,allowed,_=scores(x,mask,c)
        ids=ranking.masked_fill(~allowed,-torch.inf).argsort(dim=-1,descending=True,stable=True)[...,:k]
        valid=allowed.gather(-1,ids)
        rank=ranking.gather(-1,ids)
    padding=k-ids.size(-1)
    if padding:
        ids=torch.nn.functional.pad(ids,(0,padding))
        valid=torch.nn.functional.pad(valid,(0,padding),value=False)
        rank=torch.nn.functional.pad(rank,(0,padding))
    # A constant coefficient across variants controls attention scale. Default zero
    # isolates reference selection from similarity calibration in the fusion network.
    bias=rank.clamp(0,1)*c['synthesis_score_bias']
    if c['signed_pearson_synthesis_weight']:
        signed=pairwise_pearson(x,mask,c['min_pair_observations'])[0]
        bias=bias+c['signed_pearson_synthesis_weight']*signed.gather(-1,ids)
    return ids,valid,bias
