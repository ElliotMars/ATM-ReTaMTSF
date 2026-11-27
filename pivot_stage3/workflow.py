"""Chronological teacher fitting, immutable OOF shards and frozen utility training."""
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
import fcntl
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from pivot_stage2.common import digest, read_json, seal, sha, verify, write_json
from .data import Windows, batchify, data_binding
from .models import NumericalEncoder, PIVOT, UtilityScorer, blocks, permitted_bank
from .settings import ART, code_binding, scorer_policy, teacher_policy

SHARD = 16
HISTOGRAM = np.array([-np.inf,-10,-3,-1,-.3,-.1,-.01,0,.01,.1,.3,1,3,10,np.inf])


def folds(data, tiny=False):
    if data.split != 'train':
        raise ValueError('Teacher and Utility supervision require Train')
    n = len(data)
    edges = [int(n*f) for f in (.4,.6,.8)] + [n]
    for fold,(first,end) in enumerate(zip(edges,edges[1:])):
        supervised=np.arange(first,end)
        if tiny:
            # Pick actual text-bearing supervision while remaining in this block.
            supervised=np.array([i for i in supervised[:32] if data[int(i)]['candidates']['legal_count']][:2])
            if not len(supervised):
                supervised=np.array([i for i in range(first,end) if data[i]['candidates']['legal_count']][:2])
            if not len(supervised):
                raise ValueError(f'No real text found in smoke fold {fold}')
        boundary=int(data.origin_times[supervised[0]])
        prefix=np.flatnonzero((np.arange(n)<first)&(data.target_available<boundary))
        if tiny:
            eligible=[int(i) for i in prefix[-64:][::-1] if data[int(i)]['candidates']['legal_count']][:2]
            if not eligible:
                raise ValueError(f'No legal Teacher text in smoke fold {fold}')
            prefix=np.array(sorted(eligible),np.int64)
        if not len(prefix) or not len(supervised):
            raise ValueError(f'Empty chronological fold {fold}')
        if data.target_available[prefix].max()>=data.origin_times[supervised].min():
            raise ValueError('Teacher target overlaps utility origin')
        yield fold,prefix,supervised


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True,warn_only=True)


def chunks(indices,size):
    for offset in range(0,len(indices),size):
        yield indices[offset:offset+size]


def minibatch(data,ids,device):
    return batchify([data[int(i)] for i in ids],device)


def torch_save(path,record):
    tmp=path.with_suffix('.tmp')
    torch.save(record,tmp)
    tmp.replace(path)


def torch_load(path,device):
    # All artifacts are local and integrity bound. State payloads contain tensors/scalars only.
    return torch.load(path,map_location=device,weights_only=True)


@contextmanager
def task(path,binding):
    path.mkdir(parents=True,exist_ok=True)
    with (path/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        marker=path/'_SUCCESS.json'
        if marker.exists():
            if verify(path)['binding']!=binding:
                raise ValueError(f'Completed task binding changed: {path}')
            yield False
            return
        if (path/'binding.json').exists() and read_json(path/'binding.json')!=binding:
            raise ValueError(f'Incomplete task binding changed: {path}')
        write_json(path/'binding.json',binding)
        try:
            yield True
        except BaseException as e:
            write_json(path/f'failure_{time.time_ns()}.json',{'type':type(e).__name__,'message':str(e)})
            raise
        else:
            seal(path,{'binding':binding})


def bindings(c,phase,tiny):
    policy=scorer_policy(c) if phase=='scorer' else teacher_policy(c)
    return {'phase':phase,'policy':policy,'data':data_binding(c),'code':code_binding(),'smoke':tiny}


def phase_path(c,phase,tiny):
    binding=bindings(c,phase,tiny)
    return ART/('smoke' if tiny else 'formal')/c['dataset']/f"H{c['horizon']}"/f"seed{c['seed']}"/phase/digest(binding)[:24],binding


def dependency(c,phase,tiny):
    path,binding=phase_path(c,phase,tiny)
    if not (path/'_SUCCESS.json').is_file():
        raise FileNotFoundError(f'Complete Phase {phase} first: {path}')
    record=verify(path)
    if any(record['binding'].get(k)!=v for k,v in binding.items()):
        raise ValueError(f'Dependency mismatch: {path}')
    if phase in ('labels','scorer'):
        ancestor='teacher' if phase=='labels' else 'labels'
        parent=dependency(c,ancestor,tiny)
        if record['binding'].get(ancestor+'_seal')!=sha(parent/'_SUCCESS.json'):
            raise ValueError(f'Ancestor mismatch: {path}')
    return path


def fit_prefix_scale(data,j):
    # Use unique observed historical rows only, before this fold's OOF boundary.
    values,mask=(data.values,data.mask) if data.name=='stocknet' else (data.native.values,data.native.mask)
    stop=int(data.starts[j])+data.l
    a=values[:stop].astype(np.float64)
    valid=mask[:stop].copy()
    if data.config['inputs']=='strict_inputs':
        valid &= data.native.observed[:stop]
        valid[:,[data.channels.index(x) for x in ('Day ahead forecast','Hour ahead forecast')]]=False
    count=valid.sum(0)
    mean=np.where(valid,a,0).sum(0)/count.clip(1)
    scale=np.sqrt(np.where(valid,(a-mean)**2,0).sum(0)/count.clip(1))
    scale=np.where(scale>1e-5,scale,1)
    return dict(mean=mean.tolist(),scale=scale.tolist(),last_history_source_row=stop-1)


def coordinates(batch,normalization):
    x=batch['x']
    mean=torch.as_tensor(normalization['mean'],dtype=x.dtype,device=x.device)
    scale=torch.as_tensor(normalization['scale'],dtype=x.dtype,device=x.device)
    observed=batch['xmask'].cumsum(1)>0
    return {**batch,'x':torch.where(observed,(x-mean)/scale,0)},mean,scale


class FrozenHistory(torch.nn.Module):
    def __init__(self,encoder,normalization):
        super().__init__()
        self.encoder=encoder
        self.normalization=normalization

    def forward(self,x,mask):
        normalized,_,_=coordinates({'x':x,'xmask':mask},self.normalization)
        return self.encoder(normalized['x'],mask)


def teacher_config(c):
    return c | {'coherence':'coherence','synthesis':True,'horizon_condition':True,'fusion':True,
                'representation': 'metadata' if c['representation']=='metadata' else
                                  'content' if c['representation']=='content' else 'text'}


def data_config(c):
    # Raw-selected controls learn from the same text Teacher and use the same scorer.
    return teacher_config(c) | {'ranking':True}


def save_epoch(path,model,opt,epoch,extra=None):
    torch_save(path, dict(model=model.state_dict(), optimizer=opt.state_dict() if opt else None,
                          epoch=epoch, cpu_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [], extra=extra))


def resume(path,model,opt,device):
    if not path.exists():
        return 0,None
    ckpt=torch_load(path,device)
    model.load_state_dict(ckpt['model'])
    if opt:
        opt.load_state_dict(ckpt['optimizer'])
    torch.set_rng_state(ckpt['cpu_rng'].cpu())
    if torch.device(device).type=='cuda' and ckpt['cuda_rng']:
        torch.cuda.set_rng_state_all([s.cpu() for s in ckpt['cuda_rng']])
    return ckpt['epoch']+1,ckpt['extra']


def masked_mse(p,y,mask):
    return (torch.where(mask,p-y,0).square().sum()/mask.sum().clamp_min(1))


def utility_targets(num,text,y,mask):
    return torch.where(mask,(num-y).square().unsqueeze(-1)-(text-y.unsqueeze(-1)).square(),0)


def train_teachers(c,device,tiny=False):
    path,binding=phase_path(c,'teacher',tiny)
    with task(path,binding) as work:
        if not work:
            return path
        data=Windows(data_config(c),'train')
        records=[]
        start=time.perf_counter()
        for fold,pre,sup in islice(folds(data,tiny),1 if tiny else 3):
            seed_all(c['seed']+fold)
            teacher=PIVOT(teacher_config(c)).to(device)
            opt=torch.optim.AdamW(teacher.parameters(),lr=c['lr'],weight_decay=1e-4)
            output=path/f'fold{fold}.pt'
            first,prior=resume(output,teacher,opt,device)
            steps=prior['steps'] if prior else 0
            normalization=fit_prefix_scale(data,pre[-1])
            if prior is not None and normalization!=prior['normalization']:
                raise ValueError('Teacher prefix scaler changed')
            for epoch in range(first,1 if tiny else c['teacher_epochs']):
                rng=np.random.default_rng(c['seed']+fold*1000+epoch)
                g=torch.Generator(device=device).manual_seed(c['seed']+fold*1000+epoch)
                for ids in chunks(rng.permutation(pre),c['batch_size']):
                    b,mean,scale=coordinates(minibatch(data,ids,device),normalization)
                    losses=[]
                    for region,num,text,legal in teacher.teacher_blocks(b,True,g):
                        y,ym=(b['y'][:,region]-mean)/scale,b['ymask'][:,region]
                        losses.append((masked_mse(num,y,ym) +
                                       masked_mse(text[...,0],y,ym & legal[...,0]))/2)
                    loss=torch.stack(losses).mean()
                    if not loss.isfinite():
                        raise ValueError('Nonfinite Teacher loss')
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(teacher.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    steps+=1
                save_epoch(output,teacher,opt,epoch,{'steps':steps,'loss':float(loss.detach()),'normalization':normalization})
            records.append({'fold':fold,'train_count':len(pre),'supervision_count':len(sup),
                            'train_indices':[int(pre.min()),int(pre.max())],
                            'supervision_indices':[int(sup.min()),int(sup.max())],
                            'train_origin_range_ns':data.origin_times[pre[[0,-1]]].tolist(),
                            'supervision_origin_range_ns':data.origin_times[sup[[0,-1]]].tolist(),
                            'supervision_target_range_ns':[int(data.target_start[sup[0]]),int(data.target_end[sup[-1]])],
                            'max_teacher_target_ns':int(data.target_end[pre].max()),
                            'max_teacher_target_available_ns':int(data.target_available[pre].max()),
                            'min_utility_origin_ns':int(data.origin_times[sup].min()),
                            'purge':'max Teacher target strictly before earliest OOF forecast origin',
                            'optimizer_steps':steps,'sha256':sha(output),'normalization':normalization})
        write_json(path/'report.json',{'folds':records,'seconds':time.perf_counter()-start,'tiny':tiny})
    return path


def fingerprint(batch):
    import hashlib
    p=batch['candidates']
    h=hashlib.sha256()
    for k in ('ids','body_ids','available','valid_time'):
        h.update(p[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def label_batches(data,teacher,normalization,indices,device,bsize):
    for ids in chunks(indices,bsize):
        b,mean,scale=coordinates(minibatch(data,ids,device),normalization)
        labels=[]; masks=[]
        with torch.no_grad():
            for r,num,text,legal in teacher.teacher_blocks(b):
                mask=legal & b['ymask'][:,r].unsqueeze(-1)
                u=utility_targets(num*scale+mean,text*scale[:,None]+mean[:,None],b['y'][:,r],mask)
                if not u.isfinite().all():
                    raise ValueError('Nonfinite Utility label')
                labels.append(u.cpu().numpy());masks.append(mask.cpu().numpy())
        yield np.concatenate(labels,1),np.concatenate(masks,1),fingerprint(b)


def write_shard(path,arrays):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream,**arrays)
    tmp.replace(path)


def build_labels(c,device,tiny=False):
    teacher_path=dependency(c,'teacher',tiny)
    path,binding=phase_path(c,'labels',tiny)
    binding['teacher_seal']=sha(teacher_path/'_SUCCESS.json')
    with task(path,binding) as work:
        if not work:
            return path
        data=Windows(data_config(c),'train')
        stats=dict(positive=0,negative=0,zero=0,sum=0.,squares=0.,labels=0,origins=0,origins_with_labels=0,
                   total_observed_targets=0,targets_with_labels=0)
        counts=np.zeros((c['horizon'],c['channels']),np.int64)
        histogram=np.zeros(len(HISTOGRAM)-1,dtype=np.int64)
        seen=set();start=time.perf_counter();entries=[]
        for fold,_,indices in islice(folds(data,tiny),1 if tiny else 3):
            model=PIVOT(teacher_config(c)).to(device).eval()
            checkpoint=torch_load(teacher_path/f'fold{fold}.pt',device)
            model.load_state_dict(checkpoint['model'])
            normalization=checkpoint['extra']['normalization']
            for part,ids in enumerate(chunks(indices,SHARD)):
                out=path/f'fold{fold}_{part:05d}.npz'
                if not out.exists():
                    batches=list(label_batches(data,model,normalization,ids,device,c['batch_size']))
                    values=np.concatenate([b[0] for b in batches])
                    masks=np.concatenate([b[1] for b in batches])
                    write_shard(out,dict(indices=ids,values=values,mask=masks,
                                         fingerprints=np.array([b[2] for b in batches]),
                                         sample_ids=np.array([data.numeric(i)['sample_id'] for i in ids])))
                with np.load(out,allow_pickle=False) as a:
                    if not np.array_equal(a['indices'],ids) or seen.intersection(ids):
                        raise ValueError('OOF sample mismatch or duplicate')
                    if a['sample_ids'].tolist()!=[data.numeric(i)['sample_id'] for i in ids]:
                        raise ValueError('OOF sample ID mismatch')
                    seen.update(ids.tolist())
                    mask=a['mask']
                    v=a['values'][mask].astype(np.float64)
                    counts+=mask.sum(axis=(0,3))
                    stats['origins']+=len(ids)
                    stats['origins_with_labels']+=int(mask.any((1,2,3)).sum())
                    stats['targets_with_labels']+=int(mask.any(-1).sum())
                    targets=data.starts[ids,None]+data.l+np.arange(data.h)[None]
                    source_mask=data.mask if data.name=='stocknet' else data.native.mask
                    stats['total_observed_targets']+=int(source_mask[targets].sum())
                    stats['labels']+=len(v)
                    stats['positive']+=int((v>0).sum())
                    stats['negative']+=int((v<0).sum())
                    stats['zero']+=int((v==0).sum())
                    stats['sum']+=float(v.sum());stats['squares']+=float(v@v)
                    histogram+=np.histogram(v,bins=HISTOGRAM)[0]
                entries.append({'file':out.name,'sha256':sha(out),'samples':len(ids),'fold':fold})
        if not stats['labels']:
            raise ValueError('Training supervision contains no valid Utility labels')
        n=stats['labels']
        stats.update(scale=max(1e-4,(stats['squares']/n)**.5), mean=stats['sum']/n,
                     positive_fraction=stats['positive']/n,negative_fraction=stats['negative']/n,
                     origin_coverage=stats['origins_with_labels']/stats['origins'],
                     target_coverage=stats['targets_with_labels']/max(1,stats['total_observed_targets']),
                     candidate_target_coverage=n/(stats['total_observed_targets']*
                         (min(c['m'],7) if c['dataset']=='jena' else c['m'])),
                     train_origin_coverage=stats['origins_with_labels']/len(data),
                     per_horizon_channel_count=counts.tolist(), channels=data.channels,
                     histogram=histogram.tolist(), histogram_edges=['-inf',*HISTOGRAM[1:-1].tolist(),'inf'],
                     seconds=time.perf_counter()-start, shards=entries, split='train')
        write_json(path/'report.json',stats)
    return path


def frozen_encoder(c,teacher_path,device):
    teacher=PIVOT(teacher_config(c)).to(device)
    checkpoint=torch_load(teacher_path/'fold0.pt',device)
    teacher.load_state_dict(checkpoint['model'])
    teacher.encoder.method=c['coherence']
    teacher.encoder.synthesize=c['synthesis']
    return FrozenHistory(teacher.encoder,checkpoint['extra']['normalization']).eval().requires_grad_(False)


def train_scorer(c,device,tiny=False):
    labels=dependency(c,'labels',tiny)
    teachers=dependency(c,'teacher',tiny)
    path,binding=phase_path(c,'scorer',tiny)
    binding.update(labels_seal=sha(labels/'_SUCCESS.json'),teacher_seal=sha(teachers/'_SUCCESS.json'))
    with task(path,binding) as work:
        if not work:
            return path
        started=time.perf_counter()
        seed_all(c['seed'])
        report=read_json(labels/'report.json')
        data=Windows(data_config(c),'train')
        features=frozen_encoder(c,teachers,device)
        scorer=UtilityScorer(c).to(device)
        opt=torch.optim.AdamW(scorer.parameters(),lr=c['lr'],weight_decay=1e-4)
        first,prior=resume(path/'scorer.pt',scorer,opt,device)
        history=prior['history'] if prior else []
        steps=prior['steps'] if prior else 0
        model=PIVOT(teacher_config(c))
        for epoch in range(first,1 if tiny else c['scorer_epochs']):
            epoch_sum=0.; count=0
            rng=np.random.default_rng(c['seed']+epoch)
            for i in rng.permutation(len(report['shards'])):
                entry=report['shards'][int(i)]
                with np.load(labels/entry['file'],allow_pickle=False) as a:
                    for chunk,offset in enumerate(range(0,len(a['indices']),c['batch_size'])):
                        ids=a['indices'][offset:offset+c['batch_size']]
                        b=minibatch(data,ids,device)
                        if fingerprint(b)!=a['fingerprints'][chunk]:
                            raise ValueError('Candidate identities differ from OOF labels')
                        y=torch.as_tensor(a['values'][offset:offset+len(ids)],device=device)
                        mask=torch.as_tensor(a['mask'][offset:offset+len(ids)],device=device)
                        targets=(y/report['scale']).clamp(-3,3)
                        if not mask.any():
                            continue
                        with torch.no_grad():
                            z=features(b['x'],b['xmask'])
                        pool=b['candidates']
                        projected=scorer.text(permitted_bank(pool,b))
                        total=0.
                        for r in blocks(c['horizon'],c['horizon_block']):
                            pred,view=model.utilities(b,scorer,features,pool,r,z,projected)
                            if (mask[:,r]&~view['mask']).any():
                                raise ValueError('OOF label lacks legal candidate')
                            total=total+(F.huber_loss(pred,targets[:,r],reduction='none')*mask[:,r]).sum()
                        n=int(mask.sum())
                        loss=total/n
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(scorer.parameters(),1.,error_if_nonfinite=True)
                        opt.step()
                        epoch_sum+=float(total.detach());count+=n;steps+=1
            if not count:
                raise ValueError('No Utility labels read')
            history.append(epoch_sum/count)
            save_epoch(path/'scorer.pt',scorer,opt,epoch,{'history':history,'steps':steps})
        write_json(path/'report.json',{'history_huber':history,'optimizer_steps':steps,
                   'normalization':'Train OOF RMS, clip ±3, no centering', 'scale':report['scale'],
                   'scorer_frozen_at_forecast':True,'feature_encoder':'earliest Teacher fold0 frozen',
                   'seconds':time.perf_counter()-started})
    return path


def load_utility(c,device,tiny=False):
    scorer_path=dependency(c,'scorer',tiny)
    teacher_path=dependency(c,'teacher',tiny)
    model=UtilityScorer(c).to(device)
    model.load_state_dict(torch_load(scorer_path/'scorer.pt',device)['model'])
    return model.eval().requires_grad_(False),frozen_encoder(c,teacher_path,device),sha(scorer_path/'_SUCCESS.json')
