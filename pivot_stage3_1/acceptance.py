"""Read-only cohort preservation, synthetic stability, and measured real cost."""
from collections import defaultdict
from io import BytesIO
from pathlib import Path
import resource
import time

import numpy as np
import torch

from pivot_stage2.common import read_json,sha,write_json
from pivot_stage3.data import Windows,batchify
from pivot_stage3.models import PIVOT as LegacyModel, blocks as old_blocks
from pivot_stage3.settings import config as old_config
from pivot_stage3.workflow import coordinates, fit_prefix_scale, FrozenHistory, masked_mse, utility_targets
from .data import windows
from .coherence import scores, select
from .models import PIVOT, ConditionalScorer
from .settings import ART,ROOT,TASKS,config
from .teacher import teacher_loss
from .train import inputs
from .workflow import (FIELDS, folds, generator, load_teacher, dependency, sparse_labels, score_records,
                       teacher_config)


def validate():
    prior={}
    for version in ('v1','v2','v3','stage3'):
        directory=(ROOT/'artifacts/pivot_stage3' if version=='stage3' else ROOT/f'artifacts/pivot_stage2/{version}')
        manifest=read_json(directory/'delivery_manifest.json')
        for name,expected in manifest['files_sha256'].items():
            if sha(ROOT/name)!=expected:
                raise ValueError(f'Previous artifact changed: {name}')
        prior[version]=len(manifest['files_sha256'])
    rows=[]
    timefold=[]
    for d,(_,hs,_) in TASKS.items():
        for h in hs:
            c=config(d,h,'numerical_only')
            o=old_config(d,h,'full_pivot')
            for split in ('train','validation','test'):
                a=windows(c,split)
                b=Windows(o|{'ranking':False},split)
                if not np.array_equal(a.starts,b.starts) or a.meta['scaler']!=b.meta['scaler']:
                    raise ValueError('Frozen Stage 3 cohort changed')
                for i in (0,len(a)//2,len(a)-1):
                    x,y=a[i],b[i]
                    for key in ('x','xmask','y','ymask'):
                        assert torch.equal(x[key],y[key]),(d,h,split,key)
                    assert x['origin']==y['origin'] and x['sample_id']==y['sample_id']
                rows.append(dict(dataset=d,horizon=h,split=split,windows=len(a),exact_starts=True))
                if split=='train' and h in hs[:3]:
                    for f,train,oof in folds(a,False):
                        assert a.target_available[train].max()<a.origin_times[oof].min()
                        timefold.append(dict(dataset=d,horizon=h,fold=f,teacher=len(train),
                            oof=len(oof),last_teacher_target_available=int(a.target_available[train].max()),
                            first_oof_origin=int(a.origin_times[oof].min())))
    sensitivity=[]
    for name,variants in {
        'stocknet':('lag0','lag3'),
        'jena':('lag3','lag6','timezone_cet_common','timezone_berlin','timezone_utc'),
        'caiso':('lag1','lag6','strict_inputs_full','strict_inputs_numeric',
                 'timezone_pacific_common','timezone_utc','timezone_fixed_pst')}.items():
        for v in variants:
            h=5 if name=='stocknet' else 24
            c=config(name,h,v)
            d=windows(c,'test')
            legacy=Windows(old_config(name,h,v)|{'ranking':False},'test')
            k=len(d)//2
            now=d.numeric(k); before=legacy.numeric(k)
            assert np.array_equal(d.starts,legacy.starts)
            assert now['origin']==before['origin'] and now['sample_id']==before['sample_id']
            for key in ('x','xmask','y','ymask'):
                assert torch.equal(now[key],before[key])
            sensitivity.append(dict(dataset=name,variant=v,windows=len(d)))
    write_json(ART/'data_acceptance.json',dict(previous_manifest_files_unchanged=prior,
        cohorts=rows,formal_fold_boundaries=timefold,sensitivities=sensitivity,cuda=torch.cuda.is_available()))


def stability():
    """Fixed synthetic signals and noise; results are descriptive, not selection criteria."""
    rows=[]
    for length in (20,360):
        rng=np.random.default_rng(867)
        n=64
        t=np.arange(length)
        phase=rng.uniform(0,2*np.pi,(n,1))
        latent=np.sin(2*np.pi*t/(8 if length==20 else 24)+phase)
        cases=np.stack((latent,np.roll(latent,2,axis=1),latent,-latent,latent**2,
            np.ones_like(latent),*(rng.normal(size=latent.shape) for _ in range(6))),-1)
        conditions={'complete':np.ones_like(cases,bool),
            'independent_missing':rng.random(cases.shape)>.12,
            'blocked_missing':np.ones_like(cases,bool)}
        conditions['blocked_missing'][:,length//3:length//2,1:4]=False
        for tag,mask in conditions.items():
            for noise in (.05,.3,.8):
                y=cases+rng.normal(scale=noise,size=cases.shape)
                y[:,:,5]=1
                shifted=y+rng.normal(scale=.03,size=y.shape)
                shifted[:,:,5]=1
                x,perturbed,observed=(torch.as_tensor(v) for v in (y,shifted,mask))
                c=config('stocknet',5)
                eligible=scores(x,observed,c)[1]
                _,_,meta=scores(x,observed,c)
                relevant={1,2,3,4}
                for method in ('coherence','pairwise_pearson','reliability'):
                    d=c|{'coherence':method}
                    ids,valid,_=select(x,observed,d)
                    alt,ok,_=select(perturbed,observed,d)
                    a=[set(row[m].tolist()) for row,m in zip(ids[:,0],valid[:,0])]
                    b=[set(row[m].tolist()) for row,m in zip(alt[:,0],ok[:,0])]
                    intersections=[len(p&q)/len(p|q) for p,q in zip(a,b) if p or q]
                    rows.append(dict(length=length,mask=tag,noise=noise,method=method,
                        mean_target_references=float(np.mean([len(p) for p in a])),
                        relevance_recall=float(np.mean([len(p&relevant)/4 for p in a])),
                        jaccard=float(np.mean(intersections)) if intersections else None,
                        evaluated_jaccard_pairs=len(intersections),
                        pearson_fallback_fraction=float(meta['pearson_only'].sum()/eligible.sum()),
                        score_quantiles={k:np.quantile(meta[k][eligible].numpy(),[0,.25,.5,.75,1]).tolist()
                                         for k in ('pearson','coherence','weight','segments')}))
        for q in ([6,8,10] if length==20 else [32,64,96]):
            _,valid,details=scores(torch.as_tensor(cases),torch.ones_like(torch.as_tensor(cases),dtype=torch.bool),
                                  config('stocknet',5),q)
            rows.append(dict(length=length,segment=q,segment_support=details['segments'][valid].unique().tolist(),
                             weight=details['weight'][valid].unique().tolist()))
    write_json(ART/'coherence_stability.json',dict(rows=rows,synthetic_windows=64,perturbation_std=.03))


class Meter(PIVOT):
    greedy_seconds=0.
    def select(self,*args,**kwargs):
        since=time.perf_counter()
        result=super().select(*args,**kwargs)
        self.greedy_seconds+=time.perf_counter()-since
        return result


def stress(device='cpu'):
    torch.set_num_threads(2)
    torch.manual_seed(2024)
    rows=[]
    for name,h in [('stocknet',5),('jena',168),('caiso',168)]:
        base=config(name,h)
        teacher_path=dependency(base,'teacher',True)
        trained,norm=load_teacher(base,teacher_path,0,device)
        for m in (16,32,64):
            c=base|{'m':m}
            data=Windows(c,'train')
            read=Windows(c,'test')
            if name=='caiso':
                t=read.origin_times-3*3600*10**9
                issued=read.store.issued
                counts=np.searchsorted(issued,t,'right')-np.searchsorted(issued,t-30*24*3600*10**9,'right')
                center=int(counts.argmax())
            else:
                center=len(read)//2
            for size in (1,8):
                # Timing on test histories is label-free. Teacher/Scorer gradients and
                # measured sparse export below use a tiny Train probe, not fit artifacts.
                if device=='cuda':
                    torch.cuda.reset_peak_memory_stats()
                i=min(center,len(read)-size)
                start=time.perf_counter()
                tests=[read[j] for j in range(i,i+size)]
                eval_b=inputs(batchify(tests,device))
                eval_coarse=time.perf_counter()-start
                first=len(data)//2
                start=time.perf_counter()
                tr=batchify([data[j] for j in range(first,first+size)],device)
                probes_coarse=time.perf_counter()-start
                t,mean,scale=coordinates(tr,norm)
                teacher=PIVOT(c).to(device)
                teacher.load_state_dict(trained.state_dict())
                start=time.perf_counter()
                loss,_=teacher_loss(teacher,t,mean,scale,generator(device,2024))
                loss.backward()
                teacher_sec=time.perf_counter()-start
                start=time.perf_counter()
                a=sparse_labels(teacher.eval(),tr,norm,generator(device,2024))
                label_sec=time.perf_counter()-start
                buf=BytesIO()
                np.savez_compressed(buf,**a)
                scorer=ConditionalScorer(c).to(device)
                # Reuse the early teacher encoder without accumulating its gradients.
                feature=FrozenHistory(trained.encoder,norm).eval().requires_grad_(False)
                start=time.perf_counter()
                scale_u=max(1e-4,float(np.sqrt(np.mean(a['utility']**2)))) if len(a['utility']) else 1.
                for _,u,true,k in score_records(c,scorer,feature,tr,a,device):
                    loss=torch.nn.functional.huber_loss(u,(true/scale_u).clamp(-3,3),reduction='sum')
                    (loss/max(1,len(a['utility']))).backward(retain_graph=True)
                scorer_sec=time.perf_counter()-start
                forecast=Meter(c).to(device).eval()
                scorer.requires_grad_(False)
                start=time.perf_counter()
                with torch.inference_mode():
                    p,selection=forecast(eval_b,scorer,feature,True)
                forecast_sec=time.perf_counter()-start
                start=time.perf_counter()
                lr=PIVOT(c).to(device)
                pred=lr(inputs(tr),scorer,feature)
                masked_mse(pred,tr['y'],tr['ymask']).backward()
                forecast_train_sec=time.perf_counter()-start
                assert p.shape==(size,h,c['channels']) and p.isfinite().all() and all(i.shape[-1]==4 for i in selection)
                old_c=old_config(name,h,'full_pivot')|{'m':m}
                old=LegacyModel(old_c).to(device).eval()
                start=time.perf_counter()
                with torch.inference_mode():
                    old_labels=0
                    for r,n,pool,valid in old.teacher_blocks(tr):
                        target=valid & tr['ymask'][:,r].unsqueeze(-1)
                        values=utility_targets(n,pool,tr['y'][:,r],target)
                        old_labels+=int(target.sum())
                old_sec=time.perf_counter()-start
                new_sizes=np.bincount((a['context']>=0).sum(-1),minlength=4)
                rows.append(dict(dataset=name,horizon=h,batch=size,m=m,k=4,
                    train_coarse_seconds=probes_coarse,test_coarse_seconds=eval_coarse,
                    teacher_forward_backward=teacher_sec,conditional_label_seconds=label_sec,
                    scorer_forward_backward=scorer_sec,greedy_seconds=forecast.greedy_seconds,
                    forecast_forward=forecast_sec,forecast_forward_backward=forecast_train_sec,
                    stage3_singleton_label_seconds=old_sec,stage3_singleton_records=old_labels,
                    records_by_size=new_sizes.tolist(),records_per_origin=np.bincount(a['sample'],minlength=size).tolist(),
                    archive_bytes=buf.tell(),candidate_bytes=sum(x.numel()*x.element_size() for x in eval_b['candidates'].values()),
                    peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    peak_cuda_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
                    max_actual_eligible=max(s['candidates']['legal_count'] for s in tests)))
                print(name,h,size,m,rows[-1]['records_by_size'],rows[-1]['conditional_label_seconds'],flush=True)
    write_json(ART/'resource_acceptance.json',dict(rows=rows,device=device,optimizer_steps=0,
        note='Train-only bounded gradient/label probes, held-out histories only for timing inference'))


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['stability']:
        stability()
    elif sys.argv[1:]==['stress']:
        stress()
    else:
        raise SystemExit('Usage: python -m pivot_stage3_1.acceptance stability|stress')
