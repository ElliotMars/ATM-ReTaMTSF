"""Utility diagnostics for already frozen forecasts. Never writes training labels."""
from collections import defaultdict
from itertools import combinations
import time

import numpy as np
import torch
from scipy.stats import rankdata

from pivot_stage2.common import digest, read_json, sha, write_json
from .data import Windows
from .models import PIVOT, permitted_bank
from .workflow import (coordinates, dependency, load_utility, minibatch, task, teacher_config,
                       torch_load, utility_targets)
from .settings import ART, code_binding


def ranking_metrics(actual,predicted,semantic,k):
    index=np.argsort(-predicted,kind='stable')[:k]
    result={'mae':float(np.abs(actual-predicted).mean()),
            'positive_precision':float((actual[index]>0).mean()),
            'rank_disagreement':float(not np.array_equal(index,np.argsort(-semantic,kind='stable')[:k]))}
    gain=np.maximum(actual,0)
    discount=np.log2(np.arange(len(index))+2)
    best=float((np.sort(gain)[::-1][:len(index)]/discount).sum())
    result['ndcg']=float((gain[index]/discount).sum()/best) if best else None
    result['spearman']=None
    if len(actual)>1:
        ranks=rankdata(actual); estimates=rankdata(predicted)
        if np.ptp(ranks) and np.ptp(estimates):
            result['spearman']=float(np.corrcoef(ranks,estimates)[0,1])
    a=np.sign(actual[:,None]-actual[None,:]);b=np.sign(predicted[:,None]-predicted[None,:])
    compare=np.triu(a!=0,1)
    result['pairwise_accuracy']=float(((a==b)+.5*(b==0))[compare].mean()) if compare.any() else None
    return result


def diagnose(c,device,split='test',limit=None):
    if split not in ('validation','test') or not c['utility']:
        raise ValueError('Diagnostics require a frozen Utility forecast and held-out split')
    teachers=dependency(c,'teacher',False)
    scorer,feature,scorer_seal=load_utility(c,device)
    base=ART/'formal'/c['dataset']/f"H{c['horizon']}"/f"seed{c['seed']}"/'forecast'/c['variant']
    done=[]
    for p in base.glob('*/_SUCCESS.json'):
        from pivot_stage2.common import verify
        binding=verify(p.parent)['binding']
        if binding['scorer_seal']==scorer_seal and binding['code']==code_binding() and binding['config']==c:
            done.append(p)
    if len(done)!=1:
        raise ValueError('Complete this exact Forecast configuration before diagnostics')
    teacher_last=read_json(teachers/'report.json')['folds'][-1]['fold']
    tc=teacher_config(c)
    teacher=PIVOT(tc).to(device).eval()
    checkpoint=torch_load(teachers/f'fold{teacher_last}.pt',device)
    teacher.load_state_dict(checkpoint['model'])
    scale=read_json(dependency(c,'labels',False)/'report.json')['scale']
    data=Windows(tc,split)
    binding=dict(forecast=sha(done[0]),scorer=scorer_seal,split=split,limit=limit,
                 teacher=sha(teachers/'_SUCCESS.json'),mode='posthoc_diagnostics_only')
    output=ART/'diagnostics'/digest(binding)[:24]
    with task(output,binding) as work:
        if not work:
            return output
        start=time.perf_counter()
        n=len(data) if limit is None else min(len(data),limit)
        sums=defaultdict(float);counts=defaultdict(int);examples=[]
        shape=(c['horizon'],c['channels'])
        sample_count=np.zeros(shape,np.int64); total_u=np.zeros(shape);positive=np.zeros(shape,np.int64)
        minimum=np.full(shape,np.inf); maximum=np.full(shape,-np.inf)
        with torch.inference_mode():
            for i in range(n):
                b=minibatch(data,[i],device)
                pool=b['candidates'];z=feature(b['x'],b['xmask']);bank=scorer.text(permitted_bank(pool,b))
                bt,mu,sd=coordinates(b,checkpoint['extra']['normalization'])
                for r,num,text,legal in teacher.teacher_blocks(bt):
                    mask=legal & b['ymask'][:,r].unsqueeze(-1)
                    actual=utility_targets(num*sd+mu,text*sd[:,None]+mu[:,None],b['y'][:,r],mask)[0].cpu().numpy()
                    pred,view=teacher.utilities(b,scorer,feature,pool,r,z,bank)
                    prediction=pred[0].cpu().numpy()
                    semantic=view['scores'][0,...,0].cpu().numpy()
                    sample_count[r]+=mask[0].sum(-1).cpu().numpy()
                    total_u[r]+=actual.sum(-1,dtype=np.float64)
                    positive[r]+=(actual>0).sum(-1)
                    mm=mask[0].cpu().numpy()
                    minimum[r]=np.minimum(minimum[r],np.where(mm,actual,np.inf).min(-1))
                    maximum[r]=np.maximum(maximum[r],np.where(mm,actual,-np.inf).max(-1))
                    for h,ch in np.argwhere(mm.any(-1)):
                        keep=mm[h,ch]
                        p=prediction[h,ch,keep];s=semantic[h,ch,keep];y=actual[h,ch,keep]
                        row=ranking_metrics(y,p*scale,s,c['k'])
                        for k,v in row.items():
                            if v is not None:
                                sums[k]+=v;counts[k]+=1
                        chosen=int(p.argmax())
                        if len(examples)<100 and (p.argmax()!=s.argmax() or y[chosen]<0):
                            ids=view['ids'][0,h,ch].cpu().numpy()[keep]
                            examples.append({'sample_index':i,'step':int(h)+r.start+1,'channel':data.channels[ch],
                                             'candidate_id':int(ids[chosen]),'utility_proxy':float(y[chosen]),
                                             'semantic_top_candidate_id':int(ids[s.argmax()]),
                                             'predicted_utility':float(p[chosen]*scale)})
        report={k:sums[k]/counts[k] if counts[k] else None for k in
                ('mae','positive_precision','rank_disagreement','ndcg','spearman','pairwise_accuracy')}
        write_json(output/'report.json',{'metrics':report,'group_counts':dict(counts),'samples':n,
                   'channels':data.channels,'count_by_step_channel':sample_count.tolist(),
                   'mean_by_step_channel':(total_u/sample_count.clip(1)).tolist(),
                   'positive_fraction_by_step_channel':(positive/sample_count.clip(1)).tolist(),
                   'minimum_by_step_channel':np.where(sample_count,minimum,None).tolist(),
                   'maximum_by_step_channel':np.where(sample_count,maximum,None).tolist(),
                   'examples':examples,'ndcg_gain':'max(0, raw teacher U), linear gain, log2 discount',
                   'seconds':time.perf_counter()-start,'no_feedback_to_training_or_retrieval':True})
    return output
