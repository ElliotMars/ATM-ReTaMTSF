"""Formal-only result collection and paired temporal bootstrap."""
from collections import defaultdict
import time

import numpy as np

from pivot_stage2.common import read_json,verify,write_json
from pivot_stage2.metrics import block_bootstrap
from .settings import ART


def collect(dataset=None,horizon=None,seed=None,variant=None):
    groups=defaultdict(list)
    seen=set()
    cohorts={}
    for legacy in (False,True):
        root=ART/'stage3_legacy'/'formal' if legacy else ART/'formal'
        for p in root.glob('*/H*/seed*/forecast/*/*/_SUCCESS.json'):
            path=p.parent
            s=read_json(path/'report.json')
            v='stage3_legacy' if legacy else s['variant']
            d,h,z=s['dataset'],s['horizon'],s['seed']
            if s['smoke'] or any(q is not None and q!=x for q,x in
                                zip((dataset,horizon,seed,variant),(d,h,z,v))):
                continue
            binding=verify(path)['binding']
            c=binding['config' if legacy else 'configuration']
            scope='common_clock' if c['common'] else 'default'
            k=(d,h,scope,v,z)
            if k in seen:
                raise ValueError(f'Multiple configurations for {k}; use distinct result roots for sensitivity runs')
            seen.add(k)
            fp=s['test']['sample_ids_sha256']
            if cohorts.setdefault(k[:3],fp)!=fp:
                raise ValueError('Forecast cohort hash mismatch')
            groups[k[:-1]].append((s,path))
    result=[]
    for (d,h,scope,v),runs in sorted(groups.items()):
        errors=[]
        deltas={}
        references=['numerical_only','conditional_fixed','singleton_adaptive']
        if scope=='common_clock':
            references=['timezone_cet_common' if d=='jena' else 'timezone_pacific_common']
        if v.startswith('strict_inputs'):
            references=['strict_inputs_numeric']
        for s,path in runs:
            with np.load(path/'test/origin_errors.npz') as a:
                origin,mse=a['origin'],a['mse']
            errors.append(mse)
            for ref in references:
                for base,p in groups.get((d,h,scope,ref),[]):
                    if base['seed']==s['seed'] and ref!=v:
                        with np.load(p/'test/origin_errors.npz') as a:
                            if not np.array_equal(origin,a['origin']):
                                raise ValueError('Paired origins differ')
                            deltas.setdefault(ref,[]).append(mse-a['mse'])
        metrics={key:dict(mean=float(np.mean([s['test'][key] for s,_ in runs])),
                          seed_std=float(np.std([s['test'][key] for s,_ in runs],ddof=1)) if len(runs)>1 else None)
                 for key in ('mse','mae','mse_standardized','mae_standardized')}
        result.append(dict(dataset=d,horizon=h,scope=scope,variant=v,seeds=[s['seed'] for s,_ in runs],
            metrics=metrics,bootstrap=block_bootstrap(np.mean(errors,axis=0),h),
            paired={ref:block_bootstrap(np.mean(vs,axis=0),h) for ref,vs in deltas.items()},
            paths=[str(p) for _,p in runs]))
    out=ART/'collections'/f'{time.time_ns()}.json'
    write_json(out,dict(formal_runs=len(seen),groups=result))
    return out
