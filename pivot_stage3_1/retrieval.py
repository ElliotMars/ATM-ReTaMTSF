"""Deterministic legal greedy evidence selection with per-target stopping."""
import torch

from pivot_stage3.models import MIN_TIME, candidate_view, permitted_bank


def allowed_bank(pool,batch,explicit_required=False):
    if explicit_required:
        pool=pool | {'local':pool['local'].masked_fill(pool['valid_time']==MIN_TIME,-1)}
    return permitted_bank(pool,batch)


def legal_view(pool,batch,region,explicit_required=False):
    view=candidate_view(pool,batch,region)
    # Canonicalize any repeated global source IDs to their first legal slot.
    mask=view['mask']
    if explicit_required:
        mask=mask & (view['valid_time']!=MIN_TIME)
    ids=view['ids'].masked_fill(~mask,torch.iinfo(torch.int64).max)
    order=ids.argsort(dim=-1,stable=True)
    sorted_ids=ids.gather(-1,order)
    repeated=sorted_ids[...,1:]==sorted_ids[...,:-1]
    keep=~torch.nn.functional.pad(repeated,(1,0))
    view['mask']=mask & torch.zeros_like(mask).scatter(-1,order,keep)
    view['metadata']=torch.where(view['mask'].unsqueeze(-1),view['metadata'],0.)
    return view


def greedy(prior,legal,max_k,estimate=None,advance=None,*,threshold=None,conditional=True,observe=None,utility_weight=1.):
    """Return slots and their masks; impossible slots are padded, never evidence."""
    selected=[]
    remaining=legal.clone()
    active=remaining.any(-1)
    cached=None
    for _ in range(max_k):
        if not active.any():
            break
        eligible=remaining & active.unsqueeze(-1)
        utility=None
        if estimate is not None:
            if conditional or cached is None:
                cached=estimate(eligible)
            utility=cached
            admitted=eligible & utility.isfinite()
            if threshold is not None:
                admitted=admitted & (utility>threshold)
        else:
            admitted=eligible
        total=prior if utility is None else prior+utility_weight*utility.clamp(-3,3)/3
        slot=total.masked_fill(~admitted,-torch.inf).argmax(-1)
        take=admitted.any(-1)
        if observe is not None:
            observe(eligible,admitted,utility,slot,take)
        selected.append((slot,take))
        chosen=torch.nn.functional.one_hot(slot,legal.size(-1)).bool() & take.unsqueeze(-1)
        remaining=remaining & ~chosen
        active=active & take & remaining.any(-1)
        if advance is not None and conditional:
            advance(slot,take)
    if len(selected)<max_k:
        pad=(torch.zeros_like(active,dtype=torch.long), torch.zeros_like(active))
        selected.extend([pad]*(max_k-len(selected)))
    order,valid=zip(*selected)
    return torch.stack(order,-1),torch.stack(valid,-1)
