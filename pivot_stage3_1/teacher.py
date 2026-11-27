"""Set sampling, direct multikey training and vectorized single-addition labels."""
import math

import torch

from pivot_stage3.models import blocks
from pivot_stage3.workflow import masked_mse, utility_targets


def random_order(legal,generator=None):
    draw=torch.rand(legal.shape,device=legal.device,generator=generator)
    return draw.masked_fill(~legal,-1.).argsort(dim=-1,descending=True,stable=True)


def teacher_loss(model,batch,mean,scale,generator):
    z,bank=model.prepare(batch)
    number_loss=z.new_zeros(())
    text_loss=z.new_zeros(())
    n=z.new_zeros(())
    ntext=z.new_zeros(())
    counts=torch.zeros(model.c['max_k']+1,dtype=torch.long,device=z.device)
    for r in blocks(model.c['horizon'],model.c['horizon_block']):
        view,_,base,text=model.region(batch,z,bank,r)
        eligible=view['mask']
        y=(batch['y'][:,r]-mean)/scale
        ym=batch['ymask'][:,r]
        p=model.head(base).squeeze(-1)
        number_loss=number_loss+torch.where(ym,(p-y).square(),0.).sum()
        n=n+ym.sum()
        order=random_order(eligible,generator)[...,:model.c['max_k']]
        available=eligible.gather(-1,order)
        counts[0]+=ym.sum()
        # Stratify over 1..K on each update, with independent legal draws per target.
        for size in range(1,model.c['max_k']+1):
            mask=available[...,:size]
            target=ym & mask.any(-1)
            p=model.set_forecast(base,text,view['metadata'],order[...,:size],mask)
            text_loss=text_loss+torch.where(target,(p-y).square(),0.).sum()
            ntext=ntext+target.sum()
            counts.scatter_add_(0,mask.sum(-1)[target],torch.ones_like(mask.sum(-1)[target]))
    return .5*(number_loss/n.clamp_min(1)+text_loss/ntext.clamp_min(1)),counts


def context_orders(c,legal,generator):
    """One empty context, then bounded mixed/random/coarse contexts."""
    width=legal.size(-1)
    budget=c['max_context_size']
    blank=torch.zeros((*legal.shape[:-1],budget),device=legal.device,dtype=torch.long)
    yield 0,blank,torch.zeros_like(blank,dtype=torch.bool),None
    coarse=legal.to(torch.int8).argsort(dim=-1,descending=True,stable=True)
    seen=[]
    for index in range(c['nonempty_contexts_per_target'] if budget else 0):
        size=1+index%budget
        if size>=width:
            continue
        use_coarse=(c['context_sampling']=='coarse_prefix' or
                    (c['context_sampling']=='mixed' and index%2==1))
        order=coarse if use_coarse else random_order(legal,generator)
        slots=order[...,:size]
        pad=torch.nn.functional.pad(slots,(0,budget-size))
        exact=legal.sum(-1)>size
        canonical=slots.sort(-1).values
        for old_size,old_slots in seen:
            if old_size==size:
                exact=exact & (canonical!=old_slots).any(-1)
        seen.append((size,canonical))
        selmask=(torch.arange(budget,device=legal.device)<size) & exact.unsqueeze(-1)
        membership=(torch.nn.functional.one_hot(pad,width).bool() & selmask.unsqueeze(-1)).any(-2)
        remaining=legal & ~membership & exact.unsqueeze(-1)
        extras=random_order(remaining,generator)[...,:min(c['marginal_candidates_per_context'],width)]
        yield size,pad,selmask,(extras,remaining.gather(-1,extras))


def attention_terms(model,base,text,metadata):
    tokens=text+model.fusion.metadata(metadata)
    logits=(model.fusion.q(base).unsqueeze(-2)*model.fusion.k(tokens)).sum(-1)/math.sqrt(base.size(-1))
    return logits, model.fusion.v(tokens)


def set_baseline(model,base,logits,values,slots,mask):
    picked=logits.gather(-1,slots).masked_fill(~mask,-torch.inf)
    if picked.size(-1):
        log_mass=picked.logsumexp(-1)
        weight=picked.masked_fill(~mask,-1e9).softmax(-1)*mask
        selected=values.gather(-2,slots.unsqueeze(-1).expand(*slots.shape,values.size(-1)))
        attended=(selected*weight.unsqueeze(-1)).sum(-2)
    else:
        log_mass=torch.full_like(base[...,0],-torch.inf)
        attended=torch.zeros_like(base)
    y=model.head(base+model.fusion.delta(base,attended)).squeeze(-1)
    return y,attended,log_mass


def extensions(model,base,logits,values,slots,attended,log_mass):
    extra=values.gather(-2,slots.unsqueeze(-1).expand(*slots.shape,values.size(-1)))
    proportion=(logits.gather(-1,slots)-log_mass.unsqueeze(-1)).sigmoid()
    updated=torch.lerp(attended.unsqueeze(-2),extra,proportion.unsqueeze(-1))
    z=base.unsqueeze(-2).expand_as(updated)
    return model.head(z+model.fusion.delta(z,updated)).squeeze(-1)


@torch.no_grad()
def marginal_blocks(model,batch,mean,scale,generator):
    z,bank=model.prepare(batch)
    c=model.c
    for r in blocks(c['horizon'],c['horizon_block']):
        view,_,base,text=model.region(batch,z,bank,r)
        legal=view['mask']
        logits,values=attention_terms(model,base,text,view['metadata'])
        for size,context,mask,added in context_orders(c,legal,generator):
            if size==0 and not c['empty_context_supervision']:
                continue
            if added is None:
                order=torch.arange(legal.size(-1),device=legal.device).expand_as(legal)
                valid=legal
            else:
                order,valid=added
            before,attended,mass=set_baseline(model,base,logits,values,context,mask)
            for s in blocks(order.size(-1),c['candidate_block']):
                chosen=order[...,s]
                candidate=valid[...,s] & batch['ymask'][:,r].unsqueeze(-1)
                after=extensions(model,base,logits,values,chosen,attended,mass)
                u=utility_targets(before*scale+mean,after*scale[:,None]+mean[:,None],
                                  batch['y'][:,r],candidate)
                yield r,size,context,mask,chosen,candidate,u
