"""Explicit gated pipeline with single-task filters and dependency-aware plans."""
import argparse
import json
import subprocess
import sys

import torch

from pivot_stage2.common import read_json, write_json
from .settings import (ART, ROOT, TASKS, SEEDS, CORE, BASE, ABLATIONS, EXTRA, MAIN_EXTRA,
                       config, teacher_policy, scorer_policy)

ACTIONS=('validate','teacher','labels','scorer','pilot','main','ablations','collect','diagnostics')


def jobs(a):
    if a.action in ('validate','collect'):
        return []
    result=[]
    for d in ([a.dataset] if a.dataset else TASKS):
        hs=[a.horizon] if a.horizon is not None else TASKS[d][1][:3]
        for h in hs:
            if h not in TASKS[d][1]:
                if a.dataset:
                    raise ValueError(f'Unknown horizon {h} for {d}')
                continue
            if a.variant:
                variants=[a.variant]
            elif a.action in ('teacher','labels','scorer') and a.matrix:
                variants=(CORE+BASE+MAIN_EXTRA.get(d,[]) if a.matrix=='main' else
                          ABLATIONS+[v for v in EXTRA[d] if v not in MAIN_EXTRA.get(d,[])])
            elif a.action in ('teacher','labels','scorer','diagnostics','pilot'):
                variants=['full_pivot']
            elif a.action=='main':
                variants=CORE+BASE+MAIN_EXTRA.get(d,[])
            else:
                variants=ABLATIONS+[v for v in EXTRA[d] if v not in MAIN_EXTRA.get(d,[])]
            seeds=[a.seed] if a.seed is not None else [2024] if a.action=='pilot' else SEEDS
            for v in variants:
                if v not in CORE+BASE+ABLATIONS+EXTRA[d] and a.variant and not a.dataset:
                    continue
                for seed in seeds:
                    c=config(d,h,v,seed)
                    if not a.matrix or c['utility']:
                        result.append(c)
    if not result:
        raise ValueError('No tasks match the selected dataset, horizon and variant')
    if a.action in ('teacher','labels','scorer','diagnostics') and any(not c['utility'] for c in result):
        raise ValueError('Variant has no Utility stage')
    if a.action in ('teacher','labels','scorer') and a.matrix:
        shared={}
        for c in result:
            policy=scorer_policy(c) if a.action=='scorer' else teacher_policy(c)
            shared.setdefault(json.dumps(policy,sort_keys=True),c)
        result=list(shared.values())
    return result


def admitted(c):
    version={'stocknet':'v1','jena':'v2','caiso':'v3'}[c['dataset']]
    a=read_json(ROOT/f'artifacts/pivot_stage2/{version}/admission.json')
    if version=='v1':
        a=a['datasets']['stocknet']
    if not a['main_enabled'] or a['decision']!='CONDITIONAL':
        raise ValueError('Existing Stage 2 admission required')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=ACTIONS)
    run=parser.add_mutually_exclusive_group()
    run.add_argument('--execute',action='store_true')
    run.add_argument('--dry-run',action='store_true')
    parser.add_argument('--dataset',choices=TASKS)
    parser.add_argument('--horizon',type=int)
    parser.add_argument('--variant')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--device',choices=('cpu','cuda','auto'),default='auto')
    parser.add_argument('--split',choices=('validation','test'),default='test')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--matrix',choices=('main','ablations'))
    a=parser.parse_args()
    if a.matrix and (a.action not in ('teacher','labels','scorer') or a.variant):
        parser.error('--matrix applies only to Utility preparation phases and excludes --variant')
    if a.limit is not None and a.limit<=0:
        parser.error('--limit must be positive')
    try:
        selected=jobs(a)
    except ValueError as e:
        parser.error(str(e))
    if not a.execute:
        print(json.dumps({'action':a.action,'dry_run':True,'jobs':selected,'count':len(selected),
                          'device_requested':a.device,'bounded_smoke':a.action=='pilot',
                          'required_formal_policy_variants':policy_representatives(selected)},indent=2))
        return
    device='cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device
    if device=='cuda' and not torch.cuda.is_available():
        parser.error('CUDA not available in this environment')
    torch.set_num_threads(2)
    if a.action=='validate':
        from .acceptance import validate
        validate()
        testlog=ART/'validation_tests.log'
        with testlog.open('w') as log:
            completed=subprocess.run([sys.executable,'-m','pytest','-q','tests/pivot_stage3',
                                     '--junitxml='+str(ART/'validation_tests.xml')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        print(testlog.read_text())
        completed.check_returncode()
        return
    if a.action=='collect':
        from .collect import collect
        print(collect(a.dataset,a.horizon,a.seed,a.variant))
        return
    from .workflow import train_teachers,build_labels,train_scorer
    from .train import train_forecast
    records=[]
    for c in selected:
        admitted(c)
        name=(c['dataset'],c['horizon'],c['variant'],c['seed'])
        print(a.action,name,device,flush=True)
        if a.action=='pilot':
            if c['utility']:
                out=[str(f(c,device,True)) for f in (train_teachers,build_labels,train_scorer)]
            else:
                out=[]
            out.append(str(train_forecast(c,device,True)))
        elif a.action=='diagnostics':
            from .metrics import diagnose
            out=[str(diagnose(c,device,a.split,a.limit))]
        else:
            f={'teacher':train_teachers,'labels':build_labels,'scorer':train_scorer,
               'main':train_forecast,'ablations':train_forecast}[a.action]
            out=[str(f(c,device))]
        print(*out,sep='\n',flush=True)
        records.append(dict(dataset=name[0],horizon=name[1],variant=name[2],seed=name[3],paths=out))
    if a.action=='pilot':
        from pivot_stage2.common import digest
        write_json(ART/f"pilot_{digest(records)[:16]}.json",{'jobs':records,'smoke_only':True,'device':device})


def policy_representatives(configs):
    groups={}
    for c in configs:
        if not c['utility']:
            continue
        key=json.dumps(scorer_policy(c),sort_keys=True)
        groups.setdefault(key,{k:c[k] for k in ('dataset','horizon','variant','seed')})
    return list(groups.values())


if __name__=='__main__':
    main()
