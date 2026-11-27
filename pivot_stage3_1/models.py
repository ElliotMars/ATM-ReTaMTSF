"""Independent forecast horizon and a permutation-invariant marginal Utility scorer."""
import math

import torch
from torch import nn

from pivot_stage3.models import (NumericalEncoder as OldEncoder,
                                 PIVOT as OldModel, gather_bank, blocks)
from .coherence import select
from .retrieval import allowed_bank, legal_view, greedy


def gather_slots(values, slots):
    return values.gather(-2,slots.unsqueeze(-1).expand(*slots.shape,values.size(-1)))


class NumericalEncoder(OldEncoder):
    def __init__(self,c):
        super().__init__(c)
        self.protocol=c

    def forward(self,x,mask):
        z=self.patch(x,mask)
        if self.method=='none' or not self.synthesize:
            return z
        ids,valid,scores=select(x,mask,self.protocol)
        return self.synthesis(z,ids,valid,scores)


class ConditionalScorer(nn.Module):
    def __init__(self,c):
        super().__init__()
        d=c['width']
        self.text=nn.Linear(384,d,bias=False)
        self.channel=nn.Linear(384,d,bias=False)
        self.steps=nn.Embedding(c['horizon'],d)
        self.text_metadata=nn.Linear(6,d,bias=False)
        self.set_element=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))
        self.condition=nn.Sequential(nn.Linear(4*d+2,d),nn.GELU(),nn.Linear(d,d))
        self.offset=nn.Linear(d,1)
        self.c=c

    def history_context(self,z,desc,steps):
        z=z[:,None].expand(-1,len(steps),-1,-1)
        channel=self.channel(desc)[:,None].expand_as(z)
        h=self.steps(steps)[None,:,None].expand_as(z)
        if not self.c['retrieval_horizon_condition']:
            h=torch.zeros_like(h)
        return torch.cat((z,channel,h),-1)

    def tokens(self,bank,metadata):
        if not self.c['utility_valid_time_features']:
            metadata=torch.cat((metadata[...,:3],torch.zeros_like(metadata[...,3:])),dim=-1)
        elif self.c['retrieval_scope']=='channelwise':
            metadata=torch.cat((metadata[...,:3],torch.zeros_like(metadata[...,3:4]),metadata[...,4:]),dim=-1)
        return bank+self.text_metadata(metadata)

    def score(self,history,tokens,total,count):
        # Empty and equal-mean unequal-size sets stay distinguishable.
        if not self.c['set_features']:
            total,count=torch.zeros_like(total),torch.zeros_like(count)
        count=count.to(total.dtype).unsqueeze(-1)
        condition=self.condition(torch.cat((history,total/count.clamp_min(1),
                               count/self.c['max_k'],(count==0).to(total.dtype)),-1))
        return (tokens*condition.unsqueeze(-2)).sum(-1)/math.sqrt(condition.size(-1)) + self.offset(condition)

    def from_context(self,history,candidates,context,mask):
        features=self.set_element(context)
        total=torch.where(mask.unsqueeze(-1),features,0.).sum(-2)
        return self.score(history,candidates,total,mask.sum(-1))


class PIVOT(OldModel):
    def __init__(self,c):
        super().__init__(c)
        self.encoder=NumericalEncoder(c)

    def context(self,z,steps):
        z=z[:,None].expand(-1,len(steps),-1,-1)
        h=self.steps(steps)[None,:,None].expand_as(z)
        if not self.c['decoder_horizon_condition']:
            h=torch.zeros_like(h)
        return z+self.condition(torch.cat((z,h),-1))

    def prepare(self,batch):
        z=self.encoder(batch['x'],batch['xmask'])
        pool=batch.get('candidates')
        bank=self.text(allowed_bank(pool,batch,self.c['dataset']=='jena')) if pool is not None and self.c['fusion'] else None
        return z,bank

    def region(self,batch,z,bank,region):
        pool=batch['candidates']
        view=legal_view(pool,batch,region,self.c['dataset']=='jena')
        steps=torch.arange(region.start,region.stop,device=z.device)
        base=self.context(z,steps)
        text=gather_bank(bank,view['local'])
        text=torch.where(view['mask'].unsqueeze(-1),text,0.)
        return view,steps,base,text

    def set_forecast(self,base,text,meta,order,mask):
        tokens=torch.where(mask.unsqueeze(-1),gather_slots(text,order),0.)
        metadata=torch.where(mask.unsqueeze(-1),gather_slots(meta,order),0.)
        return self.head(self.fusion(base,tokens,metadata,mask)).squeeze(-1)

    def select(self,view,hist,scorer,tokens,observe=None):
        scores=view['scores']
        coarse=self.c['alpha']*scores[...,0] + self.c['beta']*scores[...,1] + self.c['eta']*scores[...,2]
        if scorer is None:
            return greedy(coarse,view['mask'],self.c['max_k'])
        # Admission operates on unshifted normalized utility; rank uses clipped
        # utility and the original coarse terms. Pass the bounded score separately.
        total=torch.zeros_like(tokens[...,0,:])
        count=torch.zeros_like(view['mask'][...,0],dtype=torch.int64)
        elements=scorer.set_element(tokens) if self.c['conditional'] else None

        def estimate(eligible):
            u=scorer.score(hist,tokens,total,count)
            return u

        def advance(slot,take):
            nonlocal total,count
            picked=gather_slots(elements,slot.unsqueeze(-1)).squeeze(-2)
            total=total+torch.where(take.unsqueeze(-1),picked,0.)
            count=count+take

        return greedy(coarse,view['mask'],self.c['max_k'],estimate,advance,
              threshold=self.c['utility_threshold'] if self.c['adaptive'] else None,
              conditional=self.c['conditional'],observe=observe,utility_weight=self.c['gamma'])

    def forward(self,batch,scorer=None,feature_encoder=None,return_selection=False,observer=None):
        z,bank=self.prepare(batch)
        pool=batch.get('candidates') if bank is not None else None
        if pool is not None and self.c['utility'] and scorer is None:
            raise ValueError('Use the matching frozen Utility checkpoint')
        scorer=scorer if self.c['utility'] else None
        z_at=None
        if pool is not None and scorer is not None:
            with torch.no_grad():
                z_at=feature_encoder(batch['x'],batch['xmask'])
                projected=scorer.text(allowed_bank(pool,batch,self.c['dataset']=='jena'))
        result=[]
        selected=[]
        implicit_shared=(pool is not None and pool['local'].size(1)==1 and
                         self.c['retrieval_scope']=='channelwise' and observer is None)
        shared=None
        for r in blocks(self.c['horizon'],self.c['horizon_block']):
            steps=torch.arange(r.start,r.stop,device=z.device)
            base=self.context(z,steps)
            if pool is None:
                result.append(self.head(base).squeeze(-1))
                continue
            view=legal_view(pool,batch,r,self.c['dataset']=='jena')
            text=gather_bank(bank,view['local'])
            with torch.no_grad():
                if shared is None:
                    sr=slice(r.start,r.start+1) if implicit_shared else r
                    sv=legal_view(pool,batch,sr,self.c['dataset']=='jena') if implicit_shared else view
                    hsteps=steps[:1] if implicit_shared else steps
                    hist=scorer.history_context(z_at,pool['descriptions'],hsteps) if scorer is not None else None
                    tokens=scorer.tokens(gather_bank(projected,sv['local']),sv['metadata']) if scorer is not None else None
                    callback=(None if observer is None else
                      lambda eligible,admitted,u,slot,take: observer(r,sv,eligible,admitted,u,slot,take))
                    order,mask=self.select(sv,hist,scorer,tokens,callback)
                    if implicit_shared:
                        shared=(order,mask)
                if implicit_shared:
                    order,mask=(v.expand(-1,len(steps),-1,-1) for v in shared)
            result.append(self.set_forecast(base,text,view['metadata'],order,mask))
            if return_selection:
                selected.append(view['ids'].gather(-1,order).masked_fill(~mask,-1))
        output=torch.cat(result,dim=1)
        return (output,selected) if return_selection else output
