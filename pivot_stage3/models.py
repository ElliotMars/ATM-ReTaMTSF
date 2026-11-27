"""Shared history encoder, negative-capable utility scorer and horizon decoder."""
import math

import torch
from torch import nn

from pivot_stage2.models import PatchEncoder
from .coherence import select

MIN_TIME = torch.iinfo(torch.int64).min


def gather_bank(bank, ids):
    shape = (bank.size(0),) + (1,) * (ids.ndim - 1)
    batch = torch.arange(bank.size(0), device=bank.device).reshape(shape)
    return bank[batch, ids.clamp_min(0)]


def blocks(length, width):
    for start in range(0,length,width):
        yield slice(start,min(start+width,length))


def candidate_view(pool, batch, region):
    steps = batch['targets'][:,region]
    count = steps.size(1)
    result = {}
    for key in ('local','available','valid_time','scores','metadata','raw','ids','body_ids'):
        value = pool[key]
        result[key] = value[:,region] if value.size(1)>1 else value.expand(-1,count,*value.shape[2:])
    origin = batch['origins'][:,None,None,None]
    explicit = result['valid_time'] != MIN_TIME
    result['mask'] = ((result['local']>=0) & (result['available']<=origin) &
                      (~explicit | (result['valid_time']==steps[:,:,None,None])))
    return result


class ContentSynthesis(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.query = nn.Linear(width,width,bias=False)
        self.key = nn.Linear(width,width,bias=False)
        self.value = nn.Linear(width,width,bias=False)
        self.gate = nn.Linear(2*width,width)

    def forward(self, z, ids, valid, similarity):
        peer = gather_bank(z,ids)
        logits = (self.query(z).unsqueeze(-2)*self.key(peer)).sum(-1)/math.sqrt(z.size(-1))
        logits = (logits+similarity).masked_fill(~valid,-1e9)
        attention = logits.softmax(-1)*valid
        update = (self.value(peer)*attention.unsqueeze(-1)).sum(-2)
        return z + torch.sigmoid(self.gate(torch.cat((z,update),-1)))*update


class NumericalEncoder(nn.Module):
    def __init__(self,c):
        super().__init__()
        patch = 8 if c['lookback']==20 else 16
        self.patch = PatchEncoder(c['lookback'],c['width'],patch,patch//2,dropout=0.)
        self.synthesis = ContentSynthesis(c['width'])
        self.method = c['coherence']
        self.synthesize = c['synthesis']
        self.seed = c['seed']

    def forward(self,x,mask):
        z = self.patch(x,mask)
        if self.method=='none' or not self.synthesize or z.size(1)<2:
            return z
        ids, valid, score = select(x,mask,self.method,generator=torch.Generator().manual_seed(self.seed))
        return self.synthesis(z,ids,valid,score)


class UtilityScorer(nn.Module):
    def __init__(self,c):
        super().__init__()
        width=c['width']
        self.text=nn.Linear(384,width,bias=False)
        self.channel=nn.Linear(384,width,bias=False)
        self.horizon=nn.Embedding(c['horizon'],width)
        self.context=nn.Sequential(nn.Linear(3*width,width),nn.GELU(),nn.Linear(width,width))
        self.meta=nn.Sequential(nn.Linear(6,width),nn.GELU(),nn.Linear(width,1))
        self.bias=nn.Linear(width,1)
        self.use_horizon=c['utility_horizon']
        self.use_valid=c['utility_valid']
        self.channelwise=c['channelwise']

    def forward(self,z,description,text,metadata,steps):
        h=self.horizon(steps)
        if not self.use_horizon:
            h=torch.zeros_like(h)
        z=z[:,None].expand(-1,len(steps),-1,-1)
        d=self.channel(description)[:,None].expand_as(z)
        context=self.context(torch.cat((z,d,h[None,:,None].expand_as(z)),-1))
        if not self.use_valid:
            metadata=torch.cat((metadata[...,:3],torch.zeros_like(metadata[...,3:])),dim=-1)
        if self.channelwise:
            metadata=torch.cat((metadata[...,:3],torch.zeros_like(metadata[...,3:4]),metadata[...,4:]),dim=-1)
        interaction=(context.unsqueeze(-2)*text).sum(-1)/math.sqrt(context.size(-1))
        return interaction+self.bias(context)+self.meta(metadata).squeeze(-1)


class HorizonFusion(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.q=nn.Linear(width,width,bias=False)
        self.k=nn.Linear(width,width,bias=False)
        self.v=nn.Linear(width,width,bias=False)
        self.metadata=nn.Linear(6,width,bias=False)
        self.gate=nn.Linear(2*width,width)

    def delta(self,z,update):
        return torch.sigmoid(self.gate(torch.cat((z,update),-1)))*update

    def single(self,z,text,metadata,mask):
        # Single-key softmax is one. Evaluate all single-text interventions at once.
        base=z.unsqueeze(-2).expand_as(text)
        update=self.v(text+self.metadata(metadata))
        return base + torch.where(mask.unsqueeze(-1),self.delta(base,update),0)

    def forward(self,z,text,metadata,mask):
        tokens=text+self.metadata(metadata)
        logits=(self.q(z).unsqueeze(-2)*self.k(tokens)).sum(-1)/math.sqrt(z.size(-1))
        probabilities=logits.masked_fill(~mask,-1e9).softmax(-1)*mask
        update=(self.v(tokens)*probabilities.unsqueeze(-1)).sum(-2)
        return z+self.delta(z,update)


def permitted_bank(pool,batch):
    # Compatibility checks precede document projection, even for externally supplied batches.
    ids=pool['local']
    visible=(ids>=0) & (pool['available']<=batch['origins'][:,None,None,None])
    explicit=pool['valid_time']!=MIN_TIME
    visible &= ~explicit | (pool['valid_time']==batch['targets'][:,:ids.size(1),None,None])
    counts=torch.zeros(pool['bank'].shape[:2],device=ids.device,dtype=torch.long)
    counts.scatter_add_(1,ids.flatten(1).clamp_min(0),visible.flatten(1).long())
    return torch.where(counts.unsqueeze(-1)>0,pool['bank'],0)


def rank(score, valid, k):
    return torch.argsort(score.masked_fill(~valid,-torch.inf),descending=True,stable=True)[...,:k]


class PIVOT(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c=c
        width=c['width']
        self.encoder=NumericalEncoder(c)
        self.steps=nn.Embedding(c['horizon'],width)
        self.condition=nn.Linear(2*width,width)
        self.text=nn.Linear(384,width,bias=False)
        # Equal projection capacity for scalar GFS controls, using a fixed feature lift.
        self.register_buffer('raw_basis',torch.linspace(.5,2.,384))
        self.fusion=HorizonFusion(width)
        self.head=nn.Linear(width,1)

    def context(self,z,steps):
        z=z[:,None].expand(-1,len(steps),-1,-1)
        h=self.steps(steps)[None,:,None].expand_as(z)
        if not self.c['horizon_condition']:
            h=torch.zeros_like(h)
        return z+self.condition(torch.cat((z,h),-1))

    def tokens(self, projected, view):
        if self.c['representation']=='raw':
            raw=view['raw'].unsqueeze(-1)
            lifted=torch.sin(raw*self.raw_basis)
            return self.text(lifted)
        return gather_bank(projected,view['local'])

    def utilities(self,batch,scorer,feature_encoder,pool,region,utility_z=None,projected=None):
        if utility_z is None:
            utility_z=feature_encoder(batch['x'],batch['xmask'])
        if projected is None:
            projected=scorer.text(permitted_bank(pool,batch))
        view=candidate_view(pool,batch,region)
        steps=torch.arange(region.start,region.stop,device=utility_z.device)
        text=gather_bank(projected,view['local'])
        text=torch.where(view['mask'].unsqueeze(-1),text,0)
        metadata=torch.where(view['mask'].unsqueeze(-1),view['metadata'],0)
        return scorer(utility_z,pool['descriptions'],text,metadata,steps),view

    def forward(self,batch,scorer=None,feature_encoder=None,return_selection=False):
        c=self.c
        z=self.encoder(batch['x'],batch['xmask'])
        pool=batch.get('candidates') if c['fusion'] else None
        if c['utility'] and pool is not None and scorer is None:
            raise ValueError('Utility checkpoint required for this variant')
        if pool is not None:
            bank=permitted_bank(pool,batch)
            projected=self.text(bank)
            if scorer is not None:
                with torch.no_grad():
                    utility_z=feature_encoder(batch['x'],batch['xmask'])
                    utility_tokens=scorer.text(bank)
        results=[]; selections=[]
        for region in blocks(c['horizon'],c['horizon_block']):
            steps=torch.arange(region.start,region.stop,device=z.device)
            numeric=self.context(z,steps)
            fused=numeric
            if pool is not None:
                view=candidate_view(pool,batch,region)
                scores=view['scores']
                total=c['alpha']*scores[...,0]+c['beta']*scores[...,1]+c['eta']*scores[...,2]
                if c['variant']=='random_eligible':
                    total=scores[...,0]
                if scorer is not None:
                    with torch.no_grad():
                        utility,_=self.utilities(batch,scorer,feature_encoder,pool,region,utility_z,utility_tokens)
                    total=total+c['gamma']*utility.clamp(-3,3)/3
                k=view['mask'].size(-1) if c['variant']=='gfs_raw_all' else c['k']
                order=rank(total,view['mask'],k)
                mask=view['mask'].gather(-1,order)
                if order.size(-1)<k:
                    missing=k-order.size(-1)
                    order=torch.nn.functional.pad(order,(0,missing),value=0)
                    mask=torch.nn.functional.pad(mask,(0,missing),value=False)
                if return_selection:
                    selected=view['ids'].gather(-1,order).masked_fill(~mask,-1)
                    selections.append(selected)
                # Gather K IDs before the final model's projection for raw controls.
                picked={key:view[key].gather(-1,order) for key in ('local','raw')}
                timing=view['metadata'].gather(-2,order.unsqueeze(-1).expand(*order.shape,6))
                tokens=self.tokens(projected,picked)
                tokens=torch.where(mask.unsqueeze(-1),tokens,0)
                timing=torch.where(mask.unsqueeze(-1),timing,0)
                if not c['horizon_condition']:
                    timing[...,3]=0
                fused=self.fusion(numeric,tokens,timing,mask)
            results.append(self.head(fused).squeeze(-1))
        prediction=torch.cat(results,dim=1)
        return (prediction,selections) if return_selection else prediction

    def teacher_blocks(self,batch, sample_one=False, generator=None):
        pool=batch['candidates']
        z=self.encoder(batch['x'],batch['xmask'])
        projected=self.text(permitted_bank(pool,batch))
        for region in blocks(self.c['horizon'],self.c['horizon_block']):
            steps=torch.arange(region.start,region.stop,device=z.device)
            base=self.context(z,steps)
            view=candidate_view(pool,batch,region)
            mask=view['mask']
            if sample_one:
                random=torch.rand(mask.shape,generator=generator,device=mask.device)
                index=rank(random,mask,1)
                mask=mask.gather(-1,index)
                view={**view,'local':view['local'].gather(-1,index),
                      'metadata':view['metadata'].gather(-2,index.unsqueeze(-1).expand(*index.shape,6))}
            texts=gather_bank(projected,view['local'])
            texts=torch.where(mask.unsqueeze(-1),texts,0)
            fused=self.fusion.single(base,texts,view['metadata'],mask)
            yield region,self.head(base).squeeze(-1),self.head(fused).squeeze(-1),mask


class ITransformer(nn.Module):
    """Variate-token iTransformer adaptation with mask and reversible history normalization."""
    def __init__(self,c):
        super().__init__()
        width=c['width']
        self.token=nn.Linear(2*c['lookback'],width)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,2*width,
                    dropout=.1,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.head=nn.Linear(width,c['horizon'])

    def forward(self,batch):
        x,m=batch['x'],batch['xmask']
        n=m.sum(1,keepdim=True).clamp_min(1)
        mean=(x*m).sum(1,keepdim=True)/n
        v=torch.where(m,x-mean,0)
        scale=((v.square().sum(1,keepdim=True)/n)+1e-5).sqrt()
        tokens=torch.cat((v/scale,m),dim=1).transpose(1,2)
        return self.head(self.encoder(self.token(tokens))).transpose(1,2)*scale+mean
