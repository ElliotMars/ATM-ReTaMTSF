"""Sealed and resumable conditional Teacher, sparse OOF labels, and Scorer phases."""
from contextlib import contextmanager
from functools import lru_cache
from itertools import islice
import time

import numpy as np
import torch
from torch.nn import functional as F

from pivot_stage2.common import digest, read_json, sha, verify, write_json
from pivot_stage3.workflow import (folds as old_folds, chunks, coordinates, fit_prefix_scale,
    FrozenHistory, fingerprint, minibatch, resume, save_epoch, seed_all, task,
    torch_load, write_shard)
from pivot_stage3.models import blocks
from .models import PIVOT, ConditionalScorer
from .retrieval import allowed_bank, legal_view
from .teacher import teacher_loss, marginal_blocks
from .data import windows, binding as data_binding
from .settings import ART, code_binding, policy

HISTOGRAM=(-10.,-3.,-1.,-.3,-.1,-.01,0.,.01,.1,.3,1.,3.,10.)
FIELDS=('sample','step','channel','context','added','utility')


def path_for(c,phase,tiny):
    binding=dict(phase=phase,policy=policy(c,phase),code=code_binding(),data=data_binding(c),smoke=tiny)
    if phase=='forecast':
        binding['configuration']=c
    path=ART/('smoke' if tiny else 'formal')/c['dataset']/f"H{c['horizon']}"/f"seed{c['seed']}"/phase
    if phase=='forecast':
        path=path/c['variant']
    return path/digest(binding)[:24],binding


@lru_cache(maxsize=256)
def checked_seal(directory,seal):
    if sha(directory/'_SUCCESS.json')!=seal:
        raise ValueError(f'Seal changed: {directory}')
    return verify(directory)['binding']


def dependency(c,phase,tiny):
    path,expected=path_for(c,phase,tiny)
    if not (path/'_SUCCESS.json').exists():
        raise FileNotFoundError(f'Complete the compatible {phase} phase first: {path}')
    actual=checked_seal(path,sha(path/'_SUCCESS.json'))
    if any(actual.get(key)!=value for key,value in expected.items()):
        raise ValueError(f'Unexpected phase binding at {path}')
    if phase in ('labels','scorer','calibration'):
        parent={'labels':'teacher','scorer':'labels','calibration':'scorer'}[phase]
        if actual.get(parent+'_seal')!=sha(dependency(c,parent,tiny)/'_SUCCESS.json'):
            raise ValueError(f'Mismatched {parent} dependency at {path}')
    return path


def teacher_config(c):
    return c | dict(ranking=True,fusion=True,decoder_horizon_condition=True)


def folds(data,tiny):
    if not tiny:
        yield from old_folds(data)
        return
    if data.split!='train':
        raise ValueError('Teacher and Utility require Train')
    edge=int(len(data)*.4)
    def has_context(i):
        return (data[int(i)]['candidates']['ids']>=0).sum(-1).max()>=2
    held=np.array(list(islice((i for i in range(edge,min(len(data),edge+96)) if has_context(i)),2)))
    if len(held)<2:
        raise ValueError('Unable to locate two real OOF multi-candidate samples')
    prefix=np.flatnonzero((np.arange(len(data))<edge)&(data.target_available<data.origin_times[held[0]]))
    fitted=sorted(islice((int(i) for i in prefix[-96:][::-1] if has_context(i)),2))
    if len(fitted)<2:
        raise ValueError('Unable to locate two real Teacher multi-candidate samples')
    yield 0,np.array(fitted),held


def generator(device,seed):
    return torch.Generator(device=device).manual_seed(seed)


def load_teacher(c,directory,fold,device):
    p=directory/f'fold{fold}.pt'
    model=PIVOT(teacher_config(c)).to(device)
    state=torch_load(p,device)
    model.load_state_dict(state['model'])
    return model.eval(),state['extra']['normalization']


def train_teachers(c,device,tiny=False):
    path,record=path_for(c,'teacher',tiny)
    with task(path,record) as work:
        if not work:
            return path
        tc=teacher_config(c)
        data=windows(tc,'train')
        rows=[]
        for fold,prefix,supervision in folds(data,tiny):
            seed_all(c['seed']+fold)
            model=PIVOT(tc).to(device)
            optimizer=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=1e-4)
            checkpoint=path/f'fold{fold}.pt'
            first,extra=resume(checkpoint,model,optimizer,device)
            norm=fit_prefix_scale(data,prefix[-1])
            stats=extra or dict(steps=0,counts=[0]*(c['max_k']+1),q_gradient=0.,k_gradient=0.,
                                seconds=0.,normalization=norm)
            if norm!=stats['normalization']:
                raise ValueError('Teacher prefix normalization changed')
            for epoch in range(first,1 if tiny else c['teacher_epochs']):
                start=time.perf_counter()
                seed=c['seed']+1000*fold+epoch
                rng=np.random.default_rng(seed)
                sampler=generator(device,seed)
                for ids in chunks(rng.permutation(prefix),c['batch_size']):
                    b,mean,scale=coordinates(minibatch(data,ids,device),norm)
                    loss,counts=teacher_loss(model,b,mean,scale,sampler)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    for key,p in [('q_gradient',model.fusion.q.weight),('k_gradient',model.fusion.k.weight)]:
                        if p.grad is not None:
                            stats[key]=max(stats[key],float(p.grad.norm()))
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    optimizer.step()
                    stats['steps']+=1
                    stats['counts']=(np.asarray(stats['counts'])+counts.cpu().numpy()).tolist()
                stats['seconds']+=time.perf_counter()-start
                save_epoch(checkpoint,model,optimizer,epoch,stats)
            if tiny and not (stats['q_gradient']>0 and stats['k_gradient']>0 and sum(stats['counts'][2:])>0):
                raise ValueError('Smoke did not train multikey attention')
            rows.append(dict(fold=fold,train_count=len(prefix),oof_count=len(supervision),
                train_origins_ns=data.origin_times[prefix[[0,-1]]].tolist(),
                oof_origins_ns=data.origin_times[supervision[[0,-1]]].tolist(),
                max_target_available_ns=int(data.target_available[prefix].max()),
                min_oof_origin_ns=int(data.origin_times[supervision].min()),sha256=sha(checkpoint),**stats))
        write_json(path/'report.json',{'folds':rows})
    return path


@torch.no_grad()
def sparse_labels(model,batch,normalization,g):
    b,mean,scale=coordinates(batch,normalization)
    columns={k:[] for k in FIELDS}
    for r,size,ctx,ctxmask,added,mask,u in marginal_blocks(model,b,mean,scale,g):
        bi,hi,ci,ki=mask.nonzero(as_tuple=True)
        if not len(bi):
            continue
        context=ctx[bi,hi,ci].masked_fill(~ctxmask[bi,hi,ci],-1)
        # Canonical ordering encodes a set. -1 denotes a masked context slot.
        context=context.sort(dim=-1,descending=True).values
        values=(bi,hi+r.start,ci,context,added[bi,hi,ci,ki],u[bi,hi,ci,ki])
        types=(np.uint8,np.uint16,np.uint16,np.int8,np.uint8,np.float32)
        for key,v,dtype in zip(FIELDS,values,types):
            columns[key].append(v.cpu().numpy().astype(dtype,copy=False))
    result={}
    for key,dtype in zip(FIELDS,(np.uint8,np.uint16,np.uint16,np.int8,np.uint8,np.float32)):
        shape=(0,model.c['max_context_size']) if key=='context' else (0,)
        result[key]=np.concatenate(columns[key]) if columns[key] else np.empty(shape,dtype)
    if not np.isfinite(result['utility']).all():
        raise ValueError('Nonfinite OOF utility')
    return result


def check_records(arrays):
    if not len(arrays['sample']):
        return
    keys=[arrays[k] for k in ('sample','step','channel','added')]+list(arrays['context'].T)
    order=np.lexsort(keys)
    repeated=np.ones(len(order)-1,dtype=bool)
    for key in keys:
        ordered=key[order]
        repeated &= ordered[1:]==ordered[:-1]
    if repeated.any():
        raise ValueError('Duplicate (sample, horizon, channel, context set, document) record')


def label_stats(c):
    return [dict(size=i,count=0,positive=0,negative=0,zero=0,sum=0.,square_sum=0.,
                 histogram=[0]*(len(HISTOGRAM)+1),per_step_channel=np.zeros((c['horizon'],c['channels']),np.int64))
            for i in range(c['max_k'])]


def summarize(arrays,summary):
    sizes=(arrays['context']>=0).sum(-1)
    for row in summary:
        mask=sizes==row['size']
        v=arrays['utility'][mask].astype(np.float64)
        row['count']+=len(v)
        row['positive']+=int((v>0).sum())
        row['negative']+=int((v<0).sum())
        row['zero']+=int((v==0).sum())
        row['sum']+=float(v.sum())
        row['square_sum']+=float(v@v)
        row['histogram']=(np.array(row['histogram'])+np.histogram(v,bins=(-np.inf,*HISTOGRAM,np.inf))[0]).tolist()
        np.add.at(row['per_step_channel'],(arrays['step'][mask],arrays['channel'][mask]),1)


def build_labels(c,device,tiny=False):
    teachers=dependency(c,'teacher',tiny)
    path,record=path_for(c,'labels',tiny)
    record['teacher_seal']=sha(teachers/'_SUCCESS.json')
    with task(path,record) as work:
        if not work:
            return path
        data=windows(teacher_config(c),'train')
        summary=label_stats(c)
        entries=[]
        fold_rows=[]
        seen=set()
        start=time.perf_counter()
        for fold,prefix,supervision in folds(data,tiny):
            model,norm=load_teacher(c,teachers,fold,device)
            stored=read_json(teachers/'report.json')['folds'][fold]
            if int(data.target_available[prefix].max())>=int(data.origin_times[supervision].min()):
                raise ValueError('OOF target embargo violated')
            if stored['min_oof_origin_ns']!=int(data.origin_times[supervision].min()):
                raise ValueError('Teacher was not fitted for this OOF fold')
            observed=0
            count=0
            for i,ids in enumerate(chunks(supervision,c['batch_size'])):
                shard=path/f'fold{fold}_{i:05d}.npz'
                side=shard.with_suffix('.json')
                sample_ids=[data.numeric(int(j))['sample_id'] for j in ids]
                if not side.exists():
                    batch=minibatch(data,ids,device)
                    a=sparse_labels(model,batch,norm,generator(device,c['seed']+100003*fold+i))
                    check_records(a)
                    write_shard(shard,a | dict(indices=ids,sample_ids=np.asarray(sample_ids),
                        fingerprint=np.asarray(fingerprint(batch)),fold=np.asarray(fold)))
                    write_json(side,dict(sha256=sha(shard),teacher_sha256=stored['sha256'],fold=fold))
                meta=read_json(side)
                if meta['sha256']!=sha(shard) or meta['teacher_sha256']!=stored['sha256']:
                    raise ValueError(f'Shard integrity or Teacher identity failed: {shard}')
                with np.load(shard,allow_pickle=False) as a:
                    if not np.array_equal(a['indices'],ids) or a['sample_ids'].tolist()!=sample_ids or int(a['fold'])!=fold:
                        raise ValueError('OOF shard does not match its original Train cohort')
                    if seen.intersection(sample_ids):
                        raise ValueError('Overlapping OOF sample IDs')
                    seen.update(sample_ids)
                    summarize(a,summary)
                    observed+=len(np.unique(a['sample']))
                    count+=len(a['utility'])
                entries.append(dict(file=shard.name,sha256=meta['sha256'],bytes=shard.stat().st_size,
                                    fold=fold,samples=len(ids)))
            fold_rows.append(dict(fold=fold,origins=len(supervision),origins_with_labels=observed,
                                  coverage=observed/len(supervision),records=count))
        total=sum(s['count'] for s in summary)
        if total==0 or (tiny and c['max_k']>1 and not sum(s['count'] for s in summary[1:])):
            raise ValueError('No required conditional Utility records')
        for row in summary:
            n=max(1,row['count'])
            row.update(positive_fraction=row['positive']/n,negative_fraction=row['negative']/n,
                       mean=row['sum']/n,per_step_channel=row['per_step_channel'].tolist())
        rms=(sum(s['square_sum'] for s in summary)/total)**.5
        write_json(path/'report.json',dict(split='train',scale=max(rms,.0001),records=total,by_size=summary,
                   histogram_edges=['-inf',*HISTOGRAM,'inf'],folds=fold_rows,channels=data.channels,
                   shards=entries,seconds=time.perf_counter()-start))
    return path


def frozen_history(c,teachers,device):
    model,norm=load_teacher(c,teachers,0,device)
    return FrozenHistory(model.encoder,norm).eval().requires_grad_(False)


def score_records(c,model,feature,batch,arrays,device):
    """Yield bounded record chunks after replaying source masks and slot identities."""
    pool=batch['candidates']
    projected=model.text(allowed_bank(pool,batch,c['dataset']=='jena'))
    with torch.no_grad():
        z=feature(batch['x'],batch['xmask'])
    steps=arrays['step']
    for r in blocks(c['horizon'],c['horizon_block']):
        subset=np.flatnonzero((steps>=r.start)&(steps<r.stop))
        if not len(subset):
            continue
        view=legal_view(pool,batch,r,c['dataset']=='jena')
        hist=model.history_context(z,pool['descriptions'],torch.arange(r.start,r.stop,device=device))
        for index in chunks(subset,8192):
            b,h,ch,ctx,add=(torch.as_tensor(arrays[name][index].astype(np.int64),device=device)
                            for name in FIELDS[:-1])
            h=h-r.start
            valid=ctx>=0
            slots=ctx.clamp_min(0)
            common=(b,h,ch)
            legal=view['mask'][common]
            if not (legal.gather(-1,add[:,None]).all() and (legal.gather(-1,slots)|~valid).all()):
                raise ValueError('Stored context or candidate is no longer legal')
            if ((ctx==add[:,None]) & valid).any():
                raise ValueError('Candidate repeats a selected document')
            if not batch['ymask'][b,h+r.start,ch].all():
                raise ValueError('Stored OOF row lacks an observed target')
            local=view['local'][common]
            meta=view['metadata']
            extra=model.tokens(projected[b,local.gather(-1,add[:,None]).squeeze(-1)],meta[b,h,ch,add])
            ctx_local=local.gather(-1,slots).clamp_min(0)
            ctx_emb=projected[b[:,None],ctx_local]
            ctx_meta=meta[b[:,None],h[:,None],ch[:,None],slots]
            members=model.tokens(ctx_emb,ctx_meta)
            u=model.from_context(hist[common],extra.unsqueeze(-2),members,valid).squeeze(-1)
            expected=torch.as_tensor(arrays['utility'][index],device=device)
            yield index,u,expected,valid.sum(-1)


def train_scorer(c,device,tiny=False):
    labels=dependency(c,'labels',tiny)
    teachers=dependency(c,'teacher',tiny)
    path,record=path_for(c,'scorer',tiny)
    record['labels_seal']=sha(labels/'_SUCCESS.json')
    with task(path,record) as work:
        if not work:
            return path
        seed_all(c['seed'])
        label_report=read_json(labels/'report.json')
        if label_report['split']!='train':
            raise ValueError('Scorer accepts Train OOF only')
        data=windows(teacher_config(c),'train')
        feature=frozen_history(c,teachers,device)
        model=ConditionalScorer(c).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=1e-4)
        checkpoint=path/'scorer.pt'
        first,prior=resume(checkpoint,model,optimizer,device)
        stats=prior or dict(steps=0,history=[])
        scale=label_report['scale']
        for epoch in range(first,1 if tiny else c['scorer_epochs']):
            order=np.random.default_rng(c['seed']+epoch).permutation(len(label_report['shards']))
            totals=np.zeros(c['max_k']); counts=np.zeros(c['max_k'],np.int64)
            absolute=np.zeros(c['max_k'])
            for i in order:
                entry=label_report['shards'][i]
                with np.load(labels/entry['file'],allow_pickle=False) as a:
                    arrays={name:a[name] for name in (*FIELDS,'indices','fingerprint')}
                size=(arrays['context']>=0).sum(-1)
                if not len(size):
                    continue
                b=minibatch(data,arrays['indices'],device)
                if str(arrays['fingerprint'])!=fingerprint(b):
                    raise ValueError('Candidate order, timestamps or IDs changed after OOF labeling')
                n=np.bincount(size,minlength=c['max_k'])
                weight=torch.as_tensor(1/(np.count_nonzero(n)*n.clip(1)),device=device,dtype=torch.float32)
                optimizer.zero_grad(set_to_none=True)
                for _,u,true,k in score_records(c,model,feature,b,arrays,device):
                    loss=F.huber_loss(u,(true/scale).clamp(-3,3),reduction='none')
                    (loss*weight[k]).sum().backward(retain_graph=True)
                    k=k.cpu().numpy()
                    np.add.at(totals,k,loss.detach().cpu().numpy())
                    np.add.at(absolute,k,(u.detach()*scale-true).abs().cpu().numpy())
                    np.add.at(counts,k,1)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                stats['steps']+=1
            if not counts.sum():
                raise ValueError('No OOF records consumed by Scorer')
            stats['history'].append(dict(records_by_size=counts.tolist(),
                normalized_huber_by_size=(totals/counts.clip(1)).tolist(),
                raw_proxy_mae_by_size=(absolute/counts.clip(1)).tolist()))
            save_epoch(checkpoint,model,optimizer,epoch,stats)
        write_json(path/'report.json',stats | dict(scale=scale,frozen_history_fold=0,
            normalization='Train OOF shared RMS, clip ±3',loss='equal weight per represented context size per batch'))
    return path


def load_scorer(c,device,tiny):
    scorer_path=dependency(c,'scorer',tiny)
    teacher_path=dependency(c,'teacher',tiny)
    model=ConditionalScorer(c).to(device)
    model.load_state_dict(torch_load(scorer_path/'scorer.pt',device)['model'])
    return model.eval().requires_grad_(False),frozen_history(c,teacher_path,device),scorer_path


@contextmanager
def isolated_legacy():
    """Run unmodified Stage 3 logic, directing all writes to a new Stage 3.1 path."""
    import pivot_stage3.train as train
    import pivot_stage3.workflow as workflow
    old=(train.ART,workflow.ART)
    train.ART=workflow.ART=ART/'stage3_legacy'
    try:
        yield train,workflow
    finally:
        train.ART,workflow.ART=old
