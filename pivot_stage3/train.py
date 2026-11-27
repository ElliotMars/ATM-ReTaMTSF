"""Forecast training uses frozen Utility artifacts and preserves Stage 2 evaluation rows."""
from copy import deepcopy
import time

import numpy as np
import torch

from pivot_stage2 import models as old_models
from pivot_stage2.data import MIMODataset as StockNet
from pivot_stage2.metrics import Accumulator
from pivot_stage2.common import digest, read_json, write_json, sha
from pivot_stage2_v2 import models as jena_models
from pivot_stage2_v3 import models as caiso_models
from .data import Windows, batchify, data_binding, Jena, Caiso
from .models import PIVOT, ITransformer
from .settings import ART, code_binding
from .workflow import (chunks, load_utility, masked_mse, resume, save_epoch, seed_all, task,
                       torch_load, torch_save)

SPLITS=('train','validation','test')


def legacy_pair(c,split):
    cfg=c['legacy']; name=c['dataset']
    builder, dataset = {'stocknet':(old_models,StockNet), 'jena':(jena_models,Jena), 'caiso':(caiso_models,Caiso)}[name]
    meta=read_json(__import__('pathlib').Path(cfg['data_directory'])/'manifest.json')
    dataset=dataset(cfg['data_directory'],split,c['horizon'],check_hashes=False,seed=c['seed'],**cfg['retrieval'])
    model_cfg=cfg['model'] | dict(lookback=c['lookback'],horizon=c['horizon'],channels=c['channels'],
        zero_values=(-np.array(meta['scaler']['mean'])/np.array(meta['scaler']['scale'])).tolist())
    return dataset,builder.build_model,model_cfg


def legacy_batch(samples,device):
    from pivot_stage2.data import collate
    keys=('x_num','x_mask','text_embeddings','text_mask','text_time_features','gfs_num','gfs_mask')
    batch=collate(samples)
    return {k:batch[k].to(device) for k in keys if k in batch}


def evaluate(predict,dataset,indices,bsize,output=None,exact_raw_zero=False):
    acc=Accumulator(len(dataset.channels),dataset.meta['dataset']=='stocknet')
    normalized=Accumulator(len(dataset.channels))
    scaler=dataset.meta['scaler']
    scale=np.asarray(scaler['scale'])
    mean=np.asarray(scaler['mean'])
    ids=[]; origins=[]
    arrays=None
    if output is not None:
        output.mkdir(exist_ok=True)
        shape=(len(indices),dataset.horizon if hasattr(dataset,'horizon') else dataset.h,len(scale))
        arrays=[np.lib.format.open_memmap(output/(name+'.npy'),mode='w+',dtype=dtype,shape=shape)
                for name,dtype in [('prediction',np.float64),('truth',np.float64),('mask',bool)]]
    start=time.perf_counter();offset=0
    with torch.inference_mode():
        for group in chunks(indices,bsize):
            samples=[dataset[int(i)] for i in group]
            p=predict(samples).cpu().numpy().astype(np.float64)
            y=np.stack([s['y'].numpy() for s in samples])
            mask=np.stack([s['ymask' if 'ymask' in s else 'y_mask'].numpy() for s in samples])
            if not np.isfinite(p).all():
                raise ValueError('Nonfinite forecast')
            normalized.update(p,y,mask)
            raw_p,raw_y=p*scale+mean,np.where(mask,y*scale+mean,np.nan)
            if exact_raw_zero:
                raw_p.fill(0)
            acc.update(raw_p,raw_y,mask)
            ids.extend(s['sample_id'] for s in samples)
            origins.extend(int(s['numeric_time']) for s in samples)
            if arrays:
                for a,value in zip(arrays,(raw_p,raw_y,mask)):
                    a[offset:offset+len(group)]=value
            offset+=len(group)
    raw=acc.result(); norm=normalized.result()
    raw.update(mse_standardized=norm['mse'],mae_standardized=norm['mae'],seconds=time.perf_counter()-start,
               sample_count=len(indices),sample_ids_sha256=digest(ids),
               channels_standardized=norm['channels'])
    if arrays:
        for a in arrays:a.flush()
        np.savez(output/'origin_errors.npz',origin=np.asarray(origins),mse=normalized.origin_mse)
        write_json(output/'sample_ids.json',ids)
        write_json(output/'metrics.json',raw)
    return raw


def train_forecast(c,device,tiny=False):
    legacy='legacy' in c
    dependency=None
    if c['utility']:
        scorer,features,dependency=load_utility(c,device,tiny)
    else:
        scorer=features=None
    binding={'phase':'forecast','config':c,'code':code_binding(),'data':data_binding(c),
             'scorer_seal':dependency,'smoke':tiny}
    path=(ART/('smoke' if tiny else 'formal')/c['dataset']/f"H{c['horizon']}"/f"seed{c['seed']}"/
          'forecast'/c['variant']/digest(binding)[:24])
    with task(path,binding) as work:
        if not work:
            return path
        seed_all(c['seed'])
        start=time.perf_counter()
        if torch.device(device).type=='cuda':
            torch.cuda.reset_peak_memory_stats()
        if legacy:
            pairs={s:legacy_pair(c,s) for s in SPLITS}
            ds={s:pairs[s][0] for s in SPLITS}
            builder,mp=pairs['train'][1:]
            model=builder(mp).to(device)
            predict=lambda samples:model(**legacy_batch(samples,device))
            ymask='y_mask'
        else:
            ds={s:Windows(c,s) for s in SPLITS}
            model=(ITransformer(c) if c['variant']=='itransformer' else PIVOT(c)).to(device)
            predict=(lambda samples:model(batchify(samples,device))) if c['variant']=='itransformer' else (
                     lambda samples:model(batchify(samples,device),scorer,features))
            ymask='ymask'
        opt=(torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=1e-4)
             if any(p.requires_grad for p in model.parameters()) else None)
        first,prior=resume(path/'latest.pt',model,opt,device)
        history=prior['history'] if prior else []
        steps=prior['steps'] if prior else 0
        best=prior['best'] if prior else float('inf')
        stale=prior['stale'] if prior else 0
        indices={s:np.arange(len(ds[s])) for s in SPLITS}
        if tiny:
            for s in SPLITS:
                n=len(ds[s]); ix=n//2
                if not legacy and c['ranking']:
                    ix=next((i for i in range(ix,min(ix+128,n)) if ds[s][i]['candidates']['legal_count']),ix)
                indices[s]=np.array([ix])
        size=1 if tiny else c['batch_size']
        exact_raw_zero=getattr(model,'zero',False)
        for epoch in range(first,1 if tiny else c['epochs']):
            if stale>=c['patience']:
                break
            train_start=time.perf_counter()
            model.train()
            if opt:
                rng=np.random.default_rng(c['seed']+epoch)
                for ids in chunks(rng.permutation(indices['train']),size):
                    samples=[ds['train'][int(i)] for i in ids]
                    pred=predict(samples)
                    mask=torch.stack([s[ymask] for s in samples]).to(device)
                    y=torch.stack([s['y'] for s in samples]).to(device)
                    loss=masked_mse(pred,y,mask)
                    if not loss.isfinite():
                        raise ValueError('Nonfinite Forecast loss')
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step(); steps+=1
            model.eval()
            elapsed=time.perf_counter()-train_start
            val=evaluate(predict,ds['validation'],indices['validation'],size,exact_raw_zero=exact_raw_zero)
            error=val['mse_standardized']
            if error<best:
                best=error; stale=0
                torch_save(path/'best.pt',{'model':model.state_dict(),'epoch':epoch})
            else:
                stale+=1
            history.append(dict(epoch=epoch,mse_standardized=error,train_seconds=elapsed,
                                validation_seconds=val['seconds']))
            save_epoch(path/'latest.pt',model,opt,epoch,dict(history=history,steps=steps,best=best,stale=stale))
            if opt is None:
                break
        model.load_state_dict(torch_load(path/'best.pt',device)['model'])
        model.eval()
        if tiny and not legacy and c['variant']!='itransformer' and c['fusion']:
            sample=ds['train'][int(indices['train'][0])]
            batch=batchify([sample],device)
            with torch.inference_mode():
                pred,selected=model(batch,scorer,features,return_selection=True)
                clone=PIVOT(c).to(device).eval()
                clone.load_state_dict(torch_load(path/'best.pt',device)['model'])
                restored=clone(batch,scorer,features)
                if not torch.equal(pred,restored):
                    raise ValueError('Checkpoint prediction changed')
                empty=dict(batch,candidates=None)
                without=model(empty,scorer,features)
                if 'candidates' in batch:
                    b=dict(batch,candidates={**batch['candidates'],
                       'local':torch.full_like(batch['candidates']['local'],-1)})
                    if not torch.equal(model(b,scorer,features),without):
                        raise ValueError('No-text prediction differs from numerical path')
            pool=sample['candidates']
            valid=pool['ids']>=0
            assert np.all(pool['available'][valid]<=sample['origin'])
            if c['dataset']=='jena':
                expected=np.broadcast_to(sample['targets'][:,None,None],valid.shape)
                assert np.array_equal(pool['valid_time'][valid],expected[valid])
            else:
                assert np.all(pool['valid_time'][valid]==np.iinfo(np.int64).min)
            first=tuple(np.argwhere(valid)[0])
            source_id=int(pool['ids'][first])
            if c['dataset']=='stocknet':
                exemplar=ds['train'].store[0][source_id]['document_id']
            elif c['dataset']=='jena':
                exemplar=ds['train'].store.metadata(source_id,sample['origin'],c['lag'])['document_id']
            else:
                exemplar=ds['train'].store.trace(source_id,sample['origin'],c['lag'])['chunk_id']
            write_json(path/'trace.json',{'sample_id':sample['sample_id'],'eligible':pool['legal_count'],
                       'origin_ns':sample['origin'],'candidate_max_available_ns':int(pool['available'][valid].max()),
                       'first_candidate_source_id':exemplar,'valid_time_matches':c['dataset']=='jena',
                       'implicit_valid_time_unknown':c['dataset']!='jena',
                       'selected_count':sum(int((x>=0).sum()) for x in selected),'output_shape':list(pred.shape),
                       'checkpoint_roundtrip':True,'no_text_exact_identity':True})
        test=evaluate(predict,ds['test'],indices['test'],size,path/'test',exact_raw_zero=exact_raw_zero)
        summary=dict(dataset=c['dataset'],horizon=c['horizon'],variant=c['variant'],seed=c['seed'],smoke=tiny,
                     optimizer_steps=steps,parameters=sum(p.numel() for p in model.parameters()),
                     scorer_parameters=sum(p.numel() for p in scorer.parameters()) if scorer else 0,
                     frozen_feature_encoder_parameters=sum(p.numel() for p in features.parameters()) if features else 0,
                     history=history,device=str(device),seconds=time.perf_counter()-start,test=test,
                     peak_cuda_bytes=torch.cuda.max_memory_allocated() if torch.device(device).type=='cuda' else None)
        write_json(path/'report.json',summary)
    return path
