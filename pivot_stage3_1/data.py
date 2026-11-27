"""Immutable Stage 3 cohorts and As-of pools, with a numerical-only read path."""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from pivot_stage2.common import digest, read_json, sha
from pivot_stage3.data import Windows, paths, data_binding as full_binding, batchify


class NumericalWindows(Windows):
    def __init__(self,c,split):
        self.config,self.split=c,split
        self.name,self.h,self.l=c['dataset'],c['horizon'],c['lookback']
        self.directory,_=paths(c)
        self.meta=read_json(self.directory/'manifest.json')
        self.channels=self.meta['channels']

        def starts(directory):
            return np.load(directory/f'{split}_H{self.h}_starts.npy')
        self.starts=starts(self.directory)
        if c['common']:
            clocks=('fixed_cet','berlin','utc') if self.name=='jena' else ('pacific','utc','fixed_pst')
            for clock in clocks:
                self.starts=np.intersect1d(self.starts,starts(paths(c | {'timezone':clock})[0]))
        with np.load(self.directory/f'{split}.npz') as a:
            self.values,self.mask,self.times=(a[k] for k in ('values','mask','times'))
            if self.name=='stocknet':
                self.origins=a['origins']
            else:
                self.native=SimpleNamespace(values=self.values,mask=self.mask,naive_times=a['naive_times'],
                    observed=a['raw_observed_mask'] if c['inputs']=='strict_inputs' else None)
        identity=[self.meta.get('source_n2_success_sha256'),split,self.h]
        if self.name=='stocknet':
            identity[0]=read_json(self.directory/'_SUCCESS.json')['artifacts']
        elif self.name=='jena':
            identity.insert(1,self.meta['scaler'])
        self.identity=digest(identity)
        end=self.starts+self.l-1
        if self.name=='stocknet':
            self.origin_times=self.origins[end]
            self.target_available=self.origins[end+self.h]
        else:
            delay=(15 if self.name=='caiso' else self.meta['observation_latency_minutes'])*60*10**9
            self.origin_times=self.times[end]+delay
            self.target_available=self.times[end+self.h]+delay
        self.target_start=self.times[end+1]
        self.target_end=self.times[end+self.h]


def windows(c,split):
    return Windows(c,split) if c['ranking'] else NumericalWindows(c,split)


@lru_cache(maxsize=12)
def numeric_seal(directory):
    marker=directory/'_SUCCESS.json'
    for name,h in read_json(marker)['artifacts'].items():
        if '/' not in name and (name.endswith(('.npz','.npy')) or name=='manifest.json'):
            if sha(directory/name)!=h:
                raise ValueError(f'Invalid numerical artifact {directory/name}')
    return sha(marker)


def binding(c):
    if c['ranking']:
        return full_binding(c)
    directories=[paths(c)[0]]
    if c['common']:
        clocks=('fixed_cet','berlin','utc') if c['dataset']=='jena' else ('pacific','utc','fixed_pst')
        directories.extend(paths(c | {'timezone':clock})[0] for clock in clocks)
    return {'numeric_only':{p.name:numeric_seal(p) for p in directories}}
