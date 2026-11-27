"""Read-only cohort comparisons and bounded resource tests on prepared artifacts."""
import json
from pathlib import Path
import resource
import time
import hashlib

import numpy as np
import torch

from pivot_stage2.common import read_json, verify, sha, write_json
from pivot_stage2.data import MIMODataset as Stock
from .data import Windows, data_binding, batchify, HOUR
from .models import PIVOT
from .settings import ART, ROOT, TASKS, config
from .workflow import load_utility, folds


def validate():
    prior={}
    for v in ('v1','v2','v3'):
        p=ROOT/f'artifacts/pivot_stage2/{v}/delivery_manifest.json'
        sealed=read_json(p)
        # Deliveries may include historic result files, which remain read only.
        for name,expected in sealed['files_sha256'].items():
            if sha(ROOT/name)!=expected:
                raise ValueError(f'Stage 2 preservation check failed for {name}')
        prior[v]=len(sealed['files_sha256'])
    rows=[]; fold_rows=[]
    for name,(lookback,hs,channels) in TASKS.items():
        for h in hs:
            c=config(name,h,'full_pivot')
            binding=data_binding(c)
            for split in ('train','validation','test'):
                d=Windows(c,split)
                native=d.native if name!='stocknet' else Stock(d.directory,split,h,strategy='none',check_hashes=False)
                if not np.array_equal(d.starts,native.starts) or d.meta['scaler']!=native.meta['scaler']:
                    raise ValueError('Cohort or scaler changed')
                if len(d.channels)!=channels:
                    raise ValueError('Channel universe changed')
                for i in {0,len(d)//2,len(d)-1}:
                    a,b=d.numeric(i),native[i]
                    for left,right in [('x','x_num'),('xmask','x_mask'),('y','y'),('ymask','y_mask')]:
                        if not torch.equal(a[left],b[right]):
                            raise ValueError(f'Numerical identity changed {name}/{h}/{split}/{left}')
                    if a['sample_id']!=b['sample_id'] or a['origin']!=b['origin_time']:
                        raise ValueError('Origin or sample ID changed')
                    if name=='stocknet' and a['ymask'][:,d.channels.index('GMRE')].any():
                        raise ValueError('GMRE label fabricated')
                if split=='train' and h in hs[:3]:
                    for fold,pre,sup in folds(d):
                        fold_rows.append(dict(dataset=name,horizon=h,fold=fold,train_samples=len(pre),
                          utility_samples=len(sup),latest_target_available_ns=int(d.target_available[pre].max()),
                          earliest_utility_origin_ns=int(d.origin_times[sup].min()),
                          utility_origins_ns=d.origin_times[sup[[0,-1]]].tolist()))
                rows.append(dict(dataset=name,horizon=h,split=split,windows=len(d),channels=channels,
                                 bundle_binding=binding,exact_prepared_starts=True,identity_probes=3))
    sensitivity=[]
    for name in ('jena','caiso'):
        variants=(['timezone_cet_common','timezone_berlin','timezone_utc','lag3','lag6'] if name=='jena' else
                  ['timezone_pacific_common','timezone_utc','timezone_fixed_pst','lag1','lag6',
                   'strict_inputs_full','strict_inputs_numeric'])
        for h in (24,72,168):
            for split in ('train','validation','test'):
                baseline=Windows(config(name,h,'full_pivot'),split)
                for variant in variants:
                    c=config(name,h,variant)
                    d=Windows(c,split)
                    native=d.native
                    if not np.array_equal(d.starts,native.starts):
                        raise ValueError('Sensitivity cohort differs')
                    ix=len(d)//2
                    a=d.numeric(ix)
                    same=int(np.searchsorted(baseline.starts,d.starts[ix]))
                    b=baseline.numeric(same)
                    assert a['sample_id']==b['sample_id'] and torch.equal(a['y'],b['y']) and torch.equal(a['ymask'],b['ymask'])
                    if variant.startswith('strict_inputs'):
                        cols=[d.channels.index(k) for k in ('Day ahead forecast','Hour ahead forecast')]
                        assert not a['xmask'][:,cols].any()
                    else:
                        assert torch.equal(a['xmask'],b['xmask'])
                    sensitivity.append(dict(dataset=name,horizon=h,split=split,variant=variant,windows=len(d)))
    write_json(ART/'data_acceptance.json',dict(rows=rows,formal_fold_boundaries=fold_rows,sensitivities=sensitivity,old_delivery_files_unchanged=prior,
                   cuda_available=torch.cuda.is_available(), torch=torch.__version__))


def stress():
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    rows=[]
    for h in (24,72,168):
        base=config('caiso',h,'full_pivot')
        scorer,feature,_=load_utility(base,device,True)
        for m,k in ((16,1),(32,4),(64,8)):
            for bsize in (1,8):
                c=base|dict(m=m,k=k)
                data=Windows(c,'test')
                stops=data.origin_times-3*HOUR
                issues=data.store.issued
                counts=np.searchsorted(issues,stops,side='right')-np.searchsorted(issues,stops-720*HOUR,side='right')
                center=int(counts.argmax())
                indices=np.arange(min(center,len(data)-bsize),min(center,len(data)-bsize)+bsize)
                if device=='cuda':
                    torch.cuda.reset_peak_memory_stats()
                rss_start=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                start=time.perf_counter()
                samples=[data[int(i)] for i in indices]
                batch=batchify(samples,device)
                setup=time.perf_counter()-start
                model=PIVOT(c).to(device).eval()
                with torch.inference_mode():
                    prediction,selections=model(batch,scorer,feature,return_selection=True)
                    if device=='cuda':torch.cuda.synchronize()
                assert prediction.shape==(bsize,h,20) and prediction.isfinite().all()
                assert all(s.shape[-1]==k for s in selections)
                candidate_bytes=sum(t.numel()*t.element_size() for t in batch['candidates'].values())
                rows.append(dict(horizon=h,batch=bsize,m=m,k=k,coarse_seconds=setup,
                                 forward_seconds=time.perf_counter()-start-setup,
                                 max_test_legal=int(counts.max()),
                                 measured_max_legal=max(s['candidates']['legal_count'] for s in samples),
                                 compact_candidate_bytes=candidate_bytes,
                                 cumulative_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                 peak_rss_increase_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss-rss_start,
                                 cuda_peak_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None))
    write_json(ART/'resource_acceptance.json',dict(device=device,caiso_grid=rows,optimizer_steps=0))
    print('18 bounded CAISO forward/resource cases passed',flush=True)


if __name__=='__main__':
    import sys
    if sys.argv[1:]!=['stress']:
        raise SystemExit('Usage: python -m pivot_stage3.acceptance stress')
    stress()
