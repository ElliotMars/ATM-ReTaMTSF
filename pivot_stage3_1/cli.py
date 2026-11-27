"""Gated formal entries, bounded pilot, and dependency-deduplicated plans."""
import argparse
import json
import sys
import subprocess

from pivot_stage3.cli import admitted
from pivot_stage3.settings import config as legacy_config
from .settings import (ART,ROOT,SEEDS,SCREEN_H,TASKS,MAIN,SCREEN,ABLATIONS,ALIASES,SENSITIVITY,
                       config,policy)


ACTIONS=('validate','teacher','labels','scorer','pilot','screening','main','ablations',
         'calibrate','diagnose','collect')
PHASES=('teacher','labels','scorer')
OVERRIDES=('m','max_k','utility_threshold','reliability_lambda','min_pair_observations',
           'nonempty_contexts_per_target','marginal_candidates_per_context','context_sampling','signed_pearson_synthesis_weight')


def plans(a):
    if a.action in ('validate','collect'):
        return []
    matrix=a.matrix or (a.action if a.action in ('screening','main','ablations') else None)
    jobs=[]
    for d in ([a.dataset] if a.dataset else TASKS):
        hs=([a.horizon] if a.horizon is not None else
            [SCREEN_H[d]] if matrix=='screening' else TASKS[d][1][:3])
        variants=([a.variant] if a.variant else
                  SCREEN if matrix=='screening' else MAIN if matrix=='main' else
                  ABLATIONS if matrix=='ablations' else SENSITIVITY[d] if matrix=='sensitivity' else ('full_pivot',))
        seeds=[a.seed] if a.seed is not None else ([2024] if matrix=='screening' or a.action=='pilot' else SEEDS)
        for h in hs:
            if h not in TASKS[d][1]:
                if a.dataset:raise ValueError(f'Invalid Horizon {h} for {d}')
                continue
            for v in variants:
                if v not in MAIN+ABLATIONS+SENSITIVITY[d]+tuple(ALIASES) and not a.dataset:
                    continue
                args={key:getattr(a,key) for key in OVERRIDES if getattr(a,key) is not None}
                if v=='stage3_legacy' and args:
                    if a.variant:
                        raise ValueError('Stage 3 Legacy uses the frozen Stage 3 configuration')
                    continue
                if args.get('max_k',4)>4 and 'nonempty_contexts_per_target' not in args:
                    args['nonempty_contexts_per_target']=args['max_k']-1
                for seed in seeds:
                    c=config(d,h,v,seed,**args)
                    if a.calibrated and c['adaptive']:
                        c['calibration']=True
                    utility=c['utility'] or c['legacy']
                    if a.action in PHASES and not utility:
                        continue
                    if a.action=='calibrate' and not c['adaptive']:
                        continue
                    if a.action=='diagnose' and not c['utility']:
                        continue
                    jobs.append(c)
    if not jobs:
        raise ValueError('No tasks match these filters')
    if a.action in PHASES:
        unique={}
        for c in jobs:
            key={'dataset':c['dataset'],'horizon':c['horizon'],'seed':c['seed'],'legacy':True} if c['legacy'] else policy(c,a.action)
            unique.setdefault(json.dumps(key,sort_keys=True),c)
        jobs=list(unique.values())
    return jobs


def launch(action,c,device):
    from .workflow import train_teachers,build_labels,train_scorer,isolated_legacy
    from .train import run_forecast
    if c['legacy']:
        with isolated_legacy() as (train,workflow):
            old=legacy_config(c['dataset'],c['horizon'],'full_pivot',c['seed'])
            phases=dict(teacher=workflow.train_teachers,labels=workflow.build_labels,scorer=workflow.train_scorer)
            if action=='pilot':
                return [str(fn(old,device,True)) for fn in (*phases.values(),train.train_forecast)]
            return [str(phases.get(action,train.train_forecast)(old,device))]
    phases=dict(teacher=train_teachers,labels=build_labels,scorer=train_scorer)
    if action=='pilot':
        funcs=(*phases.values(),run_forecast) if c['utility'] else (run_forecast,)
        return [str(f(c,device,True)) for f in funcs]
    return [str(phases.get(action,run_forecast)(c,device))]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=ACTIONS)
    gate=p.add_mutually_exclusive_group()
    gate.add_argument('--execute',action='store_true')
    gate.add_argument('--dry-run',action='store_true')
    p.add_argument('--dataset',choices=TASKS)
    p.add_argument('--horizon',type=int)
    p.add_argument('--seed',type=int)
    p.add_argument('--variant')
    p.add_argument('--matrix',choices=('screening','main','ablations','sensitivity'))
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    p.add_argument('--split',choices=('validation','test'))
    p.add_argument('--limit',type=int,default=16)
    p.add_argument('--calibrated',action='store_true')
    for name in OVERRIDES:
        typ=str if name=='context_sampling' else float if name in ('utility_threshold','reliability_lambda','signed_pearson_synthesis_weight') else int
        p.add_argument('--'+name.replace('_','-'),type=typ)
    a=p.parse_args()
    if a.limit<=0:p.error('--limit must be positive')
    if a.action=='calibrate' and a.split=='test':p.error('Calibration only accepts Validation')
    if a.calibrated and a.utility_threshold is not None:p.error('Choose a fixed threshold or calibration')
    if a.calibrated and a.action=='pilot':p.error('Calibration is a separate formal Validation phase')
    try:
        jobs=plans(a)
    except ValueError as e:
        p.error(str(e))
    if not a.execute:
        print(json.dumps(dict(action=a.action,jobs=jobs,count=len(jobs),dry_run=True,device=a.device),indent=2))
        return
    import torch
    from pivot_stage2.common import digest,write_json
    device='cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device
    if device=='cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable in this environment')
    torch.set_num_threads(2)
    ART.mkdir(parents=True,exist_ok=True)
    if a.action=='validate':
        from .acceptance import validate
        validate()
        log=ART/'validation.log'
        with log.open('w') as f:
            ret=subprocess.run([sys.executable,'-m','pytest','-q','tests/fidel_ts','tests/pivot_sources',
                 'tests/pivot_stage2','tests/pivot_stage2_v2','tests/pivot_stage2_v3','tests/pivot_stage3',
                 'tests/pivot_stage3_1','--junitxml='+str(ART/'validation.xml')],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        print(log.read_text())
        ret.check_returncode()
        return
    if a.action=='collect':
        from .collect import collect
        print(collect(a.dataset,a.horizon,a.seed,ALIASES.get(a.variant,a.variant)))
        return
    records=[]
    for c in jobs:
        admitted(c)
        identity={k:c[k] for k in ('dataset','horizon','seed','variant')}
        print(a.action,identity,device,flush=True)
        if a.action in ('calibrate','diagnose'):
            from .diagnostics import calibrate,diagnose
            out=calibrate(c,device) if a.action=='calibrate' else diagnose(c,device,a.split or 'test',a.limit)
            paths=[str(out)]
        else:
            paths=launch(a.action,c,device)
        print(*paths,sep='\n',flush=True)
        records.append(identity | {'paths':paths})
    if a.action=='pilot':
        write_json(ART/f'pilot_{digest(records)[:16]}.json',{'records':records,'device':device,'smoke_only':True})


if __name__=='__main__':
    main()
