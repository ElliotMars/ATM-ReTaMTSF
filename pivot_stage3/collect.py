"""Aggregate only completed formal forecasts with paired original row identities."""
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from pivot_stage2.common import read_json, verify, write_json
from pivot_stage2.metrics import block_bootstrap
from .settings import ART


def collect(dataset=None,horizon=None,seed=None,variant=None):
    groups=defaultdict(list);fingerprints={};seen=set()
    for marker in sorted((ART/'formal').glob('*/H*/seed*/forecast/*/*/_SUCCESS.json')):
        path=marker.parent
        summary=read_json(path/'report.json')
        if summary['smoke'] or any(v is not None and summary[k]!=v for k,v in
                                  [('dataset',dataset),('horizon',horizon),('seed',seed),('variant',variant)]):
            continue
        binding=verify(path)['binding'];c=binding['config'];s=summary
        scope='common_clock' if c['common'] else 'default'
        scope_key=(c['dataset'],c['horizon'],scope)
        key=scope_key+(c['variant'],)
        unique=key+(c['seed'],)
        if unique in seen:
            raise ValueError(f'Ambiguous completed version {unique}')
        seen.add(unique)
        fp=s['test']['sample_ids_sha256']
        if fingerprints.setdefault(scope_key,fp)!=fp:
            raise ValueError(f'Inconsistent samples in {scope_key}')
        groups[key].append((s,path))
    rows=[]
    for (dataset,h,scope,variant),runs in groups.items():
        base=('timezone_cet_common' if dataset=='jena' else 'timezone_pacific_common') if scope=='common_clock' else (
               'strict_inputs_numeric' if variant.startswith('strict_inputs') else 'numerical')
        baseline={s['seed']:p for s,p in groups.get((dataset,h,scope,base),[])}
        errors=[];differences=[];reference=None
        for s,path in runs:
            with np.load(path/'test/origin_errors.npz') as a:
                origin,mse=a['origin'],a['mse']
            if reference is not None and not np.array_equal(reference,origin):
                raise ValueError('Origin pairing mismatch')
            reference=origin
            errors.append(mse)
            if s['seed'] in baseline:
                with np.load(baseline[s['seed']]/'test/origin_errors.npz') as b:
                    if not np.array_equal(origin,b['origin']):
                        raise ValueError('Paired origin mismatch')
                    differences.append(mse-b['mse'])
        summary={metric:{'mean':float(np.mean([s['test'][metric] for s,_ in runs])),
                         'seed_std':float(np.std([s['test'][metric] for s,_ in runs],ddof=1)) if len(runs)>1 else None}
                 for metric in ('mse_standardized','mae_standardized','mse','mae')}
        rows.append(dict(dataset=dataset,horizon=h,scope=scope,variant=variant,
                         seeds=[s['seed'] for s,_ in runs],metrics=summary,
                         temporal_block_ci=block_bootstrap(np.mean(errors,0),h),
                         paired_difference_ci=block_bootstrap(np.mean(differences,0),h) if differences else None,
                         paired_baseline=base, runs=[str(p) for _,p in runs]))
    out=ART/'collections'/(datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')+'.json')
    write_json(out,dict(status='formal_results_available' if rows else 'no_formal_results_yet',
                        formal_runs=len(seen), groups=rows))
    return out
