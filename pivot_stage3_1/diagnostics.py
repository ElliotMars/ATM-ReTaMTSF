"""Validation-only calibration and sealed post-hoc Utility / set diagnostics."""
import time

import numpy as np
import torch

from pivot_stage2.common import digest, read_json, sha, verify, write_json
from pivot_stage2.metrics import block_bootstrap
from pivot_stage3.metrics import ranking_metrics
from pivot_stage3.models import blocks
from pivot_stage3.workflow import coordinates, minibatch, task, torch_load, utility_targets
from .data import windows
from .models import PIVOT
from .settings import ART,code_binding
from .teacher import attention_terms, extensions, set_baseline
from .train import effective_config, forecast_path, inputs
from .workflow import (dependency, generator, load_scorer, load_teacher, path_for,
                       score_records, sparse_labels, teacher_config)

GRID=(0.,.05,.1,.2,.5,1.)
BINS=(-3.,-1.,-.3,0.,.3,1.,3.)


def diagnostic_models(c,device,tiny=False):
    teachers=dependency(c,'teacher',tiny)
    fold=read_json(teachers/'report.json')['folds'][-1]['fold']
    teacher,norm=load_teacher(c,teachers,fold,device)
    scorer,feature,scorer_path=load_scorer(c,device,tiny)
    scale=read_json(dependency(c,'labels',tiny)/'report.json')['scale']
    return teacher,norm,scorer,feature,scorer_path,scale


@torch.no_grad()
def evaluated_contexts(c,teacher,norm,scorer,feature,batch,device,index):
    a=sparse_labels(teacher,batch,norm,generator(device,c['seed']+900000+index))
    pred=np.empty(len(a['utility']),np.float32)
    for rows,u,_,_ in score_records(c,scorer,feature,batch,a,device):
        pred[rows]=u.cpu().numpy()
    return a,pred


def calibrate(c,device):
    """Frozen Scorer, pre-declared threshold grid and validation sign agreement."""
    teacher,norm,scorer,feature,scorer_path,scale=diagnostic_models(c,device)
    path,binding=path_for(c,'calibration',False)
    binding['scorer_seal']=sha(scorer_path/'_SUCCESS.json')
    with task(path,binding) as work:
        if not work:
            return path
        data=windows(teacher_config(c),'validation')
        counts=np.zeros((len(GRID),c['max_k'],4),np.int64)
        for i in range(0,len(data),c['batch_size']):
            b=minibatch(data,range(i,min(i+c['batch_size'],len(data))),device)
            a,p=evaluated_contexts(c,teacher,norm,scorer,feature,b,device,i)
            truth=a['utility']>0
            size=(a['context']>=0).sum(-1)
            for j,threshold in enumerate(GRID):
                selected=p>threshold
                index=2*truth.astype(int)+selected.astype(int)
                np.add.at(counts[j],(size,index),1)
        positive=counts[:,:,2]+counts[:,:,3]
        negative=counts[:,:,0]+counts[:,:,1]
        valid=(positive[0]>0)&(negative[0]>0)
        if not valid.any():
            raise ValueError('Validation lacks both signs in any context-size stratum')
        balanced=.5*(counts[:,:,0]/negative.clip(1)+counts[:,:,3]/positive.clip(1))
        objective=balanced[:,valid].mean(1)
        write_json(path/'report.json',dict(selected_threshold=GRID[int(objective.argmax())],
                   split='validation',threshold_grid=GRID,macro_balanced_accuracy=objective.tolist(),
                   counts=counts.tolist(),scale=scale,protocol='sign BA over represented sizes; ties lower threshold'))
    return path


def context_metrics(arrays,pred,scale,size_tables,k):
    ctx=arrays['context']
    keys=[arrays[x] for x in ('sample','step','channel')]+list(ctx.T)
    order=np.lexsort(keys)
    if not len(order):
        return
    new=np.zeros(len(order)-1,dtype=bool)
    for key in keys:
        v=key[order]
        new |= v[1:]!=v[:-1]
    for segment in np.split(order,np.flatnonzero(new)+1):
        size=int((ctx[segment[0]]>=0).sum())
        r=size_tables[size]
        p=pred[segment]; t=arrays['utility'][segment]
        metrics=ranking_metrics(t,p*scale,p,min(k,len(p)))
        r['records']+=len(t)
        r['correct']+=int(((t>0)==(p>0)).sum())
        r['absolute_error']+=float(np.abs(p*scale-t).sum())
        for key in ('spearman','pairwise_accuracy','positive_precision','ndcg'):
            if metrics[key] is not None:
                r[key].append(metrics[key])
        b=np.searchsorted(BINS,p,side='right')
        np.add.at(r['bin_count'],b,1)
        np.add.at(r['bin_positive'],b,t>0)
        np.add.at(r['bin_prediction_sum'],b,p*scale)


def frozen_forecast(c,device):
    path,binding=forecast_path(c,False)
    if not (path/'_SUCCESS.json').is_file() or verify(path)['binding']!=binding:
        raise FileNotFoundError('Seal the compatible formal Forecast before diagnostics')
    m=PIVOT(effective_config(c,False)).to(device).eval().requires_grad_(False)
    m.load_state_dict(torch_load(path/'best.pt',device)['model'])
    return m,path


def set_slots(view,ids):
    match=(view['ids'].unsqueeze(-1)==ids.unsqueeze(-2)) & view['mask'].unsqueeze(-1) & (ids.unsqueeze(-2)>=0)
    return match.long().argmax(-2),match.any(-2)


def body_key(data,source_id):
    if data.name=='stocknet':
        return data.store[0][source_id]['text']
    if data.name=='caiso':
        return int(data.store.template_ids[source_id])
    row,lead=divmod(source_id,7)
    return int(data.store.template_indices[row,lead])


@torch.no_grad()
def diagnose(c,device,split,limit):
    if not c['utility'] or split not in ('validation','test'):
        raise ValueError('Diagnostics require a frozen Utility forecast on a held-out split')
    model,forecast=frozen_forecast(c,device)
    teacher,norm,scorer,feature,scp,scale=diagnostic_models(c,device)
    fixed=PIVOT(model.c | {'adaptive':False}).to(device).eval().requires_grad_(False)
    fixed.load_state_dict(model.state_dict())
    singleton=PIVOT(model.c | {'conditional':False}).to(device).eval().requires_grad_(False)
    singleton.load_state_dict(model.state_dict())
    data=windows(c,split)
    binding=dict(forecast=sha(forecast/'_SUCCESS.json'),scorer=sha(scp/'_SUCCESS.json'),
                 code=code_binding(),split=split,limit=limit,posthoc=True)
    out=ART/'diagnostics'/digest(binding)[:24]
    with task(out,binding) as work:
        if not work:
            return out
        rows=[dict(records=0,correct=0,absolute_error=0.,spearman=[],pairwise_accuracy=[],
                   positive_precision=[],ndcg=[],bin_count=np.zeros(len(BINS)+1,np.int64),
                   bin_positive=np.zeros(len(BINS)+1,np.int64),bin_prediction_sum=np.zeros(len(BINS)+1))
              for _ in range(c['max_k'])]
        confusion=np.zeros(4,np.int64)
        positive_agreement=np.zeros(4,np.int64)
        forecast_diff=[]
        oracle_diff=[]
        examples=[]
        k_hist=np.zeros(c['max_k']+1,np.int64)
        actual_stop=0
        pair_count=0
        cos_sum=0.
        exact=0
        delta_abs=0.
        delta_count=0
        n=len(data) if limit is None else min(limit,len(data))
        started=time.perf_counter()
        for i in range(n):
            b=minibatch(data,[i],device)
            features=inputs(b)
            events={}
            def observer(region,view,eligible,admitted,u,slot,take):
                events.setdefault(region.start,[]).append((eligible,admitted,u,slot,take))
            p,selected=model(features,scorer,feature,True,observer)
            pf=fixed(features,scorer,feature)
            _,ss=singleton(features,scorer,feature,True)
            ym=b['ymask']; y=b['y']
            if ym.any():
                forecast_diff.append(float(((p-y).square()-(pf-y).square())[ym].mean()))
            k=torch.cat(selected,1).ge(0).sum(-1)
            k_hist+=np.bincount(k.cpu().numpy().ravel(),minlength=len(k_hist))
            arrays,pred=evaluated_contexts(c,teacher,norm,scorer,feature,b,device,i)
            context_metrics(arrays,pred,scale,rows,c['max_k'])
            bt,mean,sd=coordinates(b,norm)
            z,bank=teacher.prepare(bt)
            errors=[]
            for r,s,f in zip(blocks(c['horizon'],c['horizon_block']),selected,ss):
                view,_,base,text=teacher.region(bt,z,bank,r)
                local,mask=set_slots(view,s)
                other,other_mask=set_slots(view,f)
                ta=teacher.set_forecast(base,text,view['metadata'],local,mask)*sd+mean
                tb=teacher.set_forecast(base,text,view['metadata'],other,other_mask)*sd+mean
                errors.append(torch.where(ym[:,r],(ta-y[:,r]).square()-(tb-y[:,r]).square(),0.).sum())
                e=bt['candidates']['bank'][0,view['local'][0].gather(-1,local[0]).clamp_min(0)]
                for left in range(c['max_k']):
                    for right in range(left+1,c['max_k']):
                        vl=mask[0,...,left]&mask[0,...,right]
                        a,d=e[...,left,:][vl],e[...,right,:][vl]
                        cos_sum+=float(torch.nn.functional.cosine_similarity(a,d).sum())
                        left_ids=s[0,...,left][vl].cpu().tolist()
                        right_ids=s[0,...,right][vl].cpu().tolist()
                        exact+=sum(body_key(data,j)==body_key(data,k) for j,k in zip(left_ids,right_ids))
                        pair_count+=len(a)
                logits,values=attention_terms(teacher,base,text,view['metadata'])
                shape=view['mask'].shape
                all_slots=torch.arange(shape[-1],device=device).expand(shape)
                ctx=torch.zeros((*shape[:-1],0),device=device,dtype=torch.long)
                cm=ctx.bool()
                initial=None
                for eligible,admitted,u,chosen,take in events.get(r.start,[]):
                    actual_stop+=int((eligible.any(-1)&~take).sum())
                    before,attended,mass=set_baseline(teacher,base,logits,values,ctx,cm)
                    after=extensions(teacher,base,logits,values,all_slots,attended,mass)
                    observed=eligible & ym[:,r].unsqueeze(-1)
                    actual=utility_targets(before*sd+mean,after*sd[:,None]+mean[:,None],y[:,r],observed)
                    truth=actual[observed]>0
                    for dest,guess in [(confusion,admitted[observed]),(positive_agreement,u[observed]>0)]:
                        table=2*truth.long()+guess.long()
                        dest+=torch.bincount(table,minlength=4).cpu().numpy()
                    if initial is None:
                        initial=actual
                    else:
                        delta=actual-initial
                        delta_abs+=float(delta[observed].abs().sum())
                        delta_count+=int(observed.sum())
                        if len(examples)<24:
                            changed=observed & (((initial>0)!=(actual>0)) | (admitted!=(actual>0)))
                            indices=changed.nonzero()[:24-len(examples)]
                            for ix in indices.tolist():
                                _,step,ch,doc=ix
                                key=tuple(ix)
                                ctx_mask=cm[0,step,ch]
                                members=ctx[0,step,ch][ctx_mask]
                                examples.append(dict(sample=data.numeric(i)['sample_id'],
                                    step=r.start+step+1,channel=data.channels[ch],
                                    context_ids=view['ids'][0,step,ch,members].cpu().tolist(),
                                    candidate_id=int(view['ids'][key]),singleton=float(initial[key]),
                                    conditional=float(actual[key]),predicted=float(u[key]*scale),
                                    admitted=bool(admitted[key]),diagnostic_kind=(
                                    'conditional_improvement' if actual[key]>initial[key] else 'conditional_decrease')))
                    ctx=torch.cat((ctx,chosen.unsqueeze(-1)),-1)
                    cm=torch.cat((cm,take.unsqueeze(-1)),-1)
            if ym.any():
                oracle_diff.append(float(torch.stack(errors).sum()/ym.sum()))
        result=[]
        for size,row in enumerate(rows):
            nrec=row['records']
            result.append(dict(size=size,records=nrec,
                utility_mae=row['absolute_error']/nrec if nrec else None,
                sign_accuracy=row['correct']/nrec if nrec else None,
                ranking={k:float(np.mean(row[k])) if row[k] else None
                         for k in ('spearman','pairwise_accuracy','positive_precision','ndcg')},
                calibration_bin_records=row['bin_count'].tolist(),
                calibration_bin_empirical_positive=(row['bin_positive']/row['bin_count'].clip(1)).tolist(),
                calibration_bin_mean_prediction=(row['bin_prediction_sum']/row['bin_count'].clip(1)).tolist()))
        tn,fp,fn,tp=map(int,confusion)
        write_json(out/'report.json',dict(scope=binding,n=n,by_size=result,bins=BINS,
            actual_k_histogram=k_hist.tolist(),early_stopped=actual_stop,admission_confusion=[tn,fp,fn,tp],
            positive_sign_confusion=positive_agreement.tolist(),
            false_acceptance_rate=fp/(tn+fp) if tn+fp else None,
            false_rejection_rate=fn/(fn+tp) if fn+tp else None,
            average_pair_cosine=cos_sum/pair_count if pair_count else None,
            exact_content_pair_fraction=exact/pair_count if pair_count else None,
            mean_absolute_conditional_minus_empty=delta_abs/delta_count if delta_count else None,
            forecast_paired_mse_minus_fixed=block_bootstrap(forecast_diff,c['horizon']),
            teacher_paired_mse_minus_singleton=block_bootstrap(oracle_diff,c['horizon']),
            examples=examples,seconds=time.perf_counter()-started,
            ndcg='linear max(0,U) relevance; undefined if no positive relevance'))
    return out
