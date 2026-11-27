"""Final forecasting, fixed-scorer selection telemetry, and preserved MIMO evaluation."""
import time

import numpy as np
import torch

from pivot_stage2.common import read_json, sha, write_json
from pivot_stage3.train import evaluate
from pivot_stage3.workflow import chunks, masked_mse, resume, save_epoch, seed_all, task, torch_load, torch_save
from .data import windows, batchify
from .models import PIVOT
from .workflow import path_for, dependency, load_scorer


def inputs(batch):
    return {k:batch[k] for k in ('x','xmask','origins','targets','candidates') if k in batch}


class SelectionStats:
    def __init__(self,c):
        self.histogram=np.zeros(c['max_k']+1,np.int64)
        shape=(c['horizon'],c['channels'])
        self.legal=np.zeros(shape,np.int64)
        self.rejected=np.zeros(shape,np.int64)
        self.initially_nonempty=0
        self.early_stopped=0

    def observe(self,region,view,eligible,admitted,utility,slot,take):
        self.legal[region]+=eligible.sum(dim=(0,3)).cpu().numpy()
        self.rejected[region]+=(eligible & ~admitted).sum(dim=(0,3)).cpu().numpy()
        self.early_stopped+=int((eligible.any(-1) & ~take).sum())

    def update(self,selections):
        if not selections:
            return
        count=torch.cat(selections,1).ge(0).sum(-1)
        self.histogram+=np.bincount(count.cpu().numpy().ravel(),minlength=len(self.histogram))

    def report(self):
        def ratio(n,d):
            return (n/np.maximum(1,d)).tolist()
        n=int(self.histogram.sum())
        return dict(targets=n,actual_k_histogram=self.histogram.tolist(),
                    actual_k_fraction=ratio(self.histogram,n),
                    mean_actual_k=float(self.histogram@np.arange(len(self.histogram))/n) if n else None,
                    rejection_rate=float(self.rejected.sum()/self.legal.sum()) if self.legal.sum() else None,
                    early_stopped_count=self.early_stopped,
                    early_stopped_fraction=self.early_stopped/n if n else None,
                    rejected_by_horizon=ratio(self.rejected.sum(1),self.legal.sum(1)),
                    rejected_by_channel=ratio(self.rejected.sum(0),self.legal.sum(0)),
                    visited_candidates_by_horizon=self.legal.sum(1).tolist(),
                    visited_candidates_by_channel=self.legal.sum(0).tolist())


def forecast_path(c,tiny):
    path,record=path_for(c,'forecast',tiny)
    if c['utility']:
        scorer=dependency(c,'scorer',tiny)
        record['scorer_seal']=sha(scorer/'_SUCCESS.json')
    if c['calibration']:
        calibration=dependency(c,'calibration',tiny)
        record['calibration_seal']=sha(calibration/'_SUCCESS.json')
    return path,record


def effective_config(c,tiny):
    return c | {'utility_threshold':read_json(dependency(c,'calibration',tiny)/'report.json')['selected_threshold']} if c['calibration'] else c


def run_forecast(c,device,tiny=False):
    path,binding=forecast_path(c,tiny)
    with task(path,binding) as work:
        if not work:
            return path
        seed_all(c['seed'])
        start=time.perf_counter()
        if torch.device(device).type=='cuda':
            torch.cuda.reset_peak_memory_stats()
        if c['utility']:
            scorer,feature,_=load_scorer(c,device,tiny)
        else:
            scorer=feature=None
        runtime=effective_config(c,tiny)
        m=PIVOT(runtime).to(device)
        opt=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=1e-4)
        ds={s:windows(c,s) for s in ('train','validation','test')}
        indices={s:np.arange(len(d)) for s,d in ds.items()}
        if tiny:
            for s,d in ds.items():
                middle=len(d)//2
                if c['ranking']:
                    middle=next((i for i in range(middle,min(len(d),middle+96))
                                 if d[i]['candidates']['legal_count']),middle)
                indices[s]=np.array([middle])
        size=1 if tiny else c['batch_size']

        def predict(samples):
            b=inputs(batchify(samples,device))
            return m(b,scorer,feature)

        latest=path/'latest.pt'
        first,previous=resume(latest,m,opt,device)
        stats=previous or dict(history=[],steps=0,best=float('inf'),stale=0)
        last=1 if tiny else c['epochs']
        for epoch in range(first,last):
            if stats['stale']>=c['patience']:
                break
            m.train()
            trained=time.perf_counter()
            for ids in chunks(np.random.default_rng(c['seed']+epoch).permutation(indices['train']),size):
                batch=batchify([ds['train'][int(i)] for i in ids],device)
                p=m(inputs(batch),scorer,feature)
                loss=masked_mse(p,batch['y'],batch['ymask'])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                stats['steps']+=1
            train_seconds=time.perf_counter()-trained
            m.eval()
            val=evaluate(predict,ds['validation'],indices['validation'],size)
            value=val['mse_standardized']
            if value is None:
                raise ValueError('No valid validation targets')
            if value<stats['best']:
                stats.update(best=value,stale=0)
                torch_save(path/'best.pt',{'model':m.state_dict(),'epoch':epoch})
            else:
                stats['stale']+=1
            stats['history'].append(dict(epoch=epoch,val_mse_standardized=value,train_seconds=train_seconds,
                                         validation_seconds=val['seconds']))
            save_epoch(latest,m,opt,epoch,stats)
        m.load_state_dict(torch_load(path/'best.pt',device)['model'])
        m.eval()
        selection=SelectionStats(c)

        def test_predict(samples):
            b=inputs(batchify(samples,device))
            p,ids=m(b,scorer,feature,True,selection.observe)
            selection.update(ids)
            return p

        test=evaluate(test_predict,ds['test'],indices['test'],size,path/'test')
        if tiny:
            s=ds['train'][int(indices['train'][0])]
            b=inputs(batchify([s],device))
            clone=PIVOT(runtime).to(device).eval()
            clone.load_state_dict(torch_load(path/'best.pt',device)['model'])
            with torch.inference_mode():
                p,ids=m(b,scorer,feature,True)
                restored,restored_ids=clone(b,scorer,feature,True)
                if not (torch.equal(p,restored) and all(torch.equal(i,j) for i,j in zip(ids,restored_ids))):
                    raise ValueError('Checkpoint round trip changed retrieval or prediction')
                numeric=m({k:v for k,v in b.items() if k!='candidates'},scorer,feature)
                if c['ranking']:
                    rejected=PIVOT(runtime | {'utility_threshold':1e9,'adaptive':True}).to(device).eval()
                    rejected.load_state_dict(m.state_dict())
                    no_text_pool=b['candidates'] | {'local':torch.full_like(b['candidates']['local'],-1)}
                    assert torch.equal(m(b | {'candidates':no_text_pool},scorer,feature),numeric)
                    if scorer is not None:
                        q,empty=rejected(b,scorer,feature,True)
                        assert torch.equal(q,numeric) and all((v<0).all() for v in empty)
            write_json(path/'trace.json',dict(output_shape=list(p.shape),
                sample_id=s['sample_id'],origin=s['origin'],checkpoint_exact=True,
                zero_text_identity=True,selected=sum(int(v.ge(0).sum()) for v in ids),
                eligible=s.get('candidates',{}).get('legal_count',0)))
        write_json(path/'report.json',dict(dataset=c['dataset'],horizon=c['horizon'],seed=c['seed'],
            variant=c['variant'],smoke=tiny,optimizer_steps=stats['steps'],test=test,history=stats['history'],
            selection=selection.report(),seconds=time.perf_counter()-start,device=str(device),
            utility_threshold=runtime['utility_threshold'],calibrated=c['calibration'],
            parameters=sum(p.numel() for p in m.parameters()),
            cuda_peak_bytes=torch.cuda.max_memory_allocated() if torch.device(device).type=='cuda' else None))
    return path
