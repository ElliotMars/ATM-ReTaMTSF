"""Reuse Stage 2 windows and enforce source availability before reading text vectors."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from pivot_stage2.common import digest, read_json, sha, verify
from pivot_stage2.data import causal_fill
from pivot_stage2_v2.data import MIMODataset as Jena, query_bin as jena_query
from pivot_stage2_v3.data import MIMODataset as Caiso, query_bin as caiso_query
from .settings import DATA

HOUR = 3600 * 10**9
PAD_TIME = np.iinfo(np.int64).min


@lru_cache(maxsize=12)
def bound_bundle(path):
    verify(path)
    return sha(Path(path) / '_SUCCESS.json')


def paths(c):
    name, tz = c['dataset'], c['timezone']
    if name == 'stocknet':
        return DATA/'stage2_v1/stocknet', None
    if name == 'jena':
        return DATA/'stage2_v2'/('jena_'+tz), DATA/'stage2_v2/gfs'
    return DATA/'stage2_v3'/('caiso_'+tz), DATA/'stage2_v3/nws'


def data_binding(c):
    num, text = paths(c)
    result = {'numeric': bound_bundle(num), 'text': bound_bundle(text) if text else bound_bundle(num)}
    if c['common']:
        peers = ('fixed_cet','berlin','utc') if c['dataset']=='jena' else ('pacific','utc','fixed_pst')
        result['common_clock_bundles'] = {tz:bound_bundle(paths(c | {'timezone':tz})[0]) for tz in peers}
    return result


@lru_cache(maxsize=3)
def stock_archive(path,lag_hours):
    # Mmap is read only. Metadata-only mode never indexes the document vectors.
    docs = [__import__('json').loads(l) for l in (path/'documents.jsonl').read_text().splitlines()]
    vectors = np.load(path/'text/embeddings.npy', mmap_mode='r')
    queries = np.load(path/'text/query_vectors.npy', mmap_mode='r')
    available = np.array([d.get('received_at_ns') or d['issued_at_ns']+lag_hours*HOUR for d in docs], np.int64)
    groups = {}
    for i,d in enumerate(docs):
        groups.setdefault(d.get('entity_id'), []).append(i)
    return docs, vectors, queries, available, groups


class Windows:
    def __init__(self, c, split):
        self.config, self.split = c, split
        self.directory, external = paths(c)
        self.meta = read_json(self.directory/'manifest.json')
        self.channels = self.meta['channels']
        self.h, self.l = c['horizon'], c['lookback']
        self.name = c['dataset']
        if split not in ('train','validation','test'):
            raise ValueError(split)
        if self.name == 'stocknet':
            if c['lag'] not in (0,1,3):
                raise ValueError('Only the Stage 2 StockNet delay scenarios 0/1/3h are allowed')
            with np.load(self.directory/f'{split}.npz') as a:
                self.values, self.mask, self.times, self.origins = (a[k] for k in ('values','mask','times','origins'))
            self.starts = np.load(self.directory/f'{split}_H{self.h}_starts.npy')
            self.identity = digest([read_json(self.directory/'_SUCCESS.json')['artifacts'],split,self.h])
            self.store = stock_archive(self.directory,c['lag'])
        else:
            kw = dict(strategy='none', lag_hours=c['lag'], common_sensitivity=c['common'], check_hashes=False)
            if self.name == 'caiso':
                self.native = Caiso(self.directory,split,self.h,input_policy=c['inputs'],nws_directory=external,**kw)
            else:
                self.native = Jena(self.directory,split,self.h,gfs_directory=external,**kw)
            self.store = self.native.store
            self.starts, self.times = self.native.starts, self.native.times
            self.identity = self.native.sample_binding
        last = self.starts + self.l - 1
        self.origin_times = (self.origins[last] if self.name=='stocknet' else
                             self.times[last] + (15 if self.name=='caiso' else self.native.observation_latency)*60*10**9)
        self.target_end = self.times[last+self.h]
        self.target_available = (self.origins[last+self.h] if self.name=='stocknet' else
                                 self.target_end + (15 if self.name=='caiso' else self.native.observation_latency)*60*10**9)
        self.target_start = self.times[last+1]
        if len(last) and (np.any(np.diff(self.origin_times)<=0) or np.any(self.origin_times>=self.target_start)):
            raise ValueError('Invalid or unordered origin/target clocks')

    def __len__(self):
        return len(self.starts)

    def numeric(self, index):
        start = int(self.starts[index]); stop = start+self.l
        if self.name == 'stocknet':
            values, mask = self.values, self.mask
            numeric_time = self.times[stop-1]
        else:
            values, mask = self.native.values, self.native.mask
            numeric_time = self.native.naive_times[stop-1]
        xm = mask[start:stop].copy()
        if self.config['inputs']=='strict_inputs':
            xm &= self.native.observed[start:stop]
            xm[:,[self.channels.index(n) for n in ('Day ahead forecast','Hour ahead forecast')]] = False
        ym = mask[stop:stop+self.h].copy()
        x = values[start:stop]
        y = np.where(ym, values[stop:stop+self.h], 0).astype(np.float32)
        return dict(x=torch.from_numpy(causal_fill(x,xm)), xmask=torch.from_numpy(xm),
                    y=torch.from_numpy(y), ymask=torch.from_numpy(ym), index=index,
                    sample_id=digest([self.identity,start]), origin=int(self.origin_times[index]),
                    numeric_time=int(numeric_time), targets=self.times[stop:stop+self.h].copy())

    def __getitem__(self,index):
        s = self.numeric(index)
        if self.config['ranking']:
            s['candidates'] = self.coarse(s)
        return s

    def coarse(self, sample):
        c = self.config
        origin, targets = sample['origin'], sample['targets']
        width = min(c['m'], 7) if self.name=='jena' else c['m']
        groups = len(targets) if self.name=='jena' else 1
        channels = len(self.channels)
        ids = np.full((groups,channels,width),-1,np.int64)
        available = np.full_like(ids,PAD_TIME)
        scores = np.zeros((*ids.shape,3),np.float32)  # cosine, recency, region
        metadata = np.zeros((*ids.shape,6),np.float32)  # age, region, revision, valid distance, lead, has explicit time
        representation = c['representation']
        need_semantic = c['alpha']!=0 and representation!='metadata'
        raw_selected = np.zeros_like(ids,np.float32)
        legal_count = 0
        descriptions = None
        validity = np.full_like(ids,PAD_TIME)

        def write(group, channel, pool, times, sem, time, region, rev, lead=None, raw=None):
            if not len(pool):
                return
            if np.any(times>origin):
                raise ValueError('Unreleased candidate in coarse pool')
            combined = c['alpha']*sem + c['proposal_beta']*time + c['eta']*region
            if c['variant']=='random_eligible':
                rng = np.random.default_rng(int(digest([c['seed'],origin,group,channel])[:16],16))
                combined = rng.random(len(pool))
                sem = combined
            order = np.lexsort((pool,-combined))[:width]
            where = (group,channel,slice(len(order)))
            ids[where] = pool[order]
            available[where] = times[order]
            scores[where] = np.column_stack((sem,time,region))[order]
            m = np.zeros((len(pool),6),np.float32)
            m[:,0] = (origin-times)/HOUR/720
            m[:,1] = region
            m[:,2] = rev
            if lead is not None:
                m[:,3] = (targets[group]-origin)/HOUR/168
                m[:,4] = lead/168
                m[:,5] = 1
                validity[where] = targets[group]
                raw_selected[where] = raw[order]
            metadata[where] = m[order]

        start = self.starts[sample['index']]
        if self.name=='stocknet':
            _, embeddings, queries, times, entity = self.store
            history = self.values[start:start+self.l] * np.asarray(self.meta['scaler']['scale']) + np.asarray(self.meta['scaler']['mean'])
            mask = sample['xmask'].numpy()
            mean = np.where(mask,history,0).sum(0)/mask.sum(0).clip(1)
            variance = np.where(mask,history-mean,0).__pow__(2).sum(0)/mask.sum(0).clip(1)
            bins = np.where(mean>1e-4,2,np.where(mean< -1e-4,0,1))*2+(np.sqrt(variance)>=.02)
            descriptions = queries.mean(1)
            for i,name in enumerate(self.channels):
                pool = np.array(entity.get(name,[])+entity.get(None,[]),np.int64)
                pool = pool[(times[pool]<=origin)&(times[pool]>origin-720*HOUR)]
                at=times[pool]; legal_count += len(pool)
                sem = embeddings[pool]@queries[i,bins[i]] if need_semantic else np.zeros(len(pool))
                write(0,i,pool,at,sem,np.exp(-(origin-at)/HOUR/72),np.zeros(len(pool)),0)
            vector_ids = lambda x:x
        elif self.name=='caiso':
            store = self.store; embeddings = store.embeddings
            lo,hi = store.eligible_bounds(origin,c['lag'],30)
            pool=np.arange(lo,hi,dtype=np.int64); legal_count=len(pool)
            at=store.issued[lo:hi]+c['lag']*HOUR
            # Fixed thresholds in MW prevent later-Train scaler statistics entering OOF proposals.
            query_scale={'mean':[30000.]*channels,'scale':[10000.]*channels}
            bin_id,_=caiso_query(self.native.raw_values[start:start+self.l],sample['xmask'].numpy(),
                                 self.channels,query_scale)
            descriptions = store.queries.mean(1)
            if need_semantic and len(pool):
                unique,inverse=np.unique(store.template_ids[lo:hi],return_inverse=True)
                sem=store.semantic_scores(bin_id,unique)[:,inverse]
            else:
                sem=np.zeros((channels,len(pool)),np.float32)
            recency=np.exp(-(origin-at)/HOUR/72)
            for i in range(channels):
                region=store.region_weights[i,store.office_indices[lo:hi]]
                write(0,i,pool,at,sem[i],recency,region,0)
            # Read revision metadata for selected legal parents only.
            if representation!='content':
                valid=ids>=0
                parents=store.document_indices[ids[valid]]
                rev={int(p):bool(store.document(int(p))['revision']) for p in np.unique(parents)}
                metadata[...,2][valid]=[rev[int(p)] for p in parents]
            vector_ids=lambda x:store.template_ids[x]
        else:
            store=self.store; embeddings=store.embeddings
            values,legal,_,rows=store.pool(origin,targets,c['lag'])
            bin_id,_=jena_query(self.native.raw_values[start:start+self.l],sample['xmask'].numpy(),self.channels)
            descriptions=store.queries.mean(1)
            legal_count=int(legal.sum())
            temp=self.channels.index('T (degC)')
            for step,row in enumerate(rows):
                leads=np.flatnonzero(legal[step])
                if not len(leads):
                    continue
                pool=row*7+leads
                lead=(leads+1)*24
                at=store.right_source_times[row]-lead*HOUR+c['lag']*HOUR
                recency=np.exp(-(origin-at)/HOUR/24)
                # Explicit valid time is enforced by the pool; recency is separate.
                sem=store.queries[:,bin_id]@embeddings[store.template_indices[row,leads]].T if need_semantic else np.zeros((channels,len(lead)))
                raw=(values[step,leads]-self.meta['scaler']['mean'][temp])/self.meta['scaler']['scale'][temp]
                for i in range(channels):
                    write(step,i,pool,at,sem[i],recency,np.zeros(len(lead)),0,lead,raw)
            vector_ids=lambda x:store.template_indices[x//7,x%7]
        valid=ids>=0
        # Shuffling changes body assignments only inside each legal channel/step group.
        bodies=ids.copy()
        if c['variant']=='shuffled_content':
            rng=np.random.default_rng(int(digest([c['seed'],origin,'content'])[:16],16))
            for row in bodies.reshape(-1,width):
                length=int((row>=0).sum())
                row[:length]=rng.permutation(row[:length])
            # Recompute cosine from the exchanged body, preserving timestamp scores.
            if need_semantic:
                for g,i in np.argwhere(valid.any(-1)):
                    m=valid[g,i]
                    query=(queries[i,bins[i]] if self.name=='stocknet' else store.queries[i,bin_id])
                    scores[g,i,m,0]=embeddings[vector_ids(bodies[g,i,m])]@query
        unique, inverse=np.unique(bodies[valid],return_inverse=True)
        local=np.full_like(ids,-1);local[valid]=inverse
        bank=(np.zeros((len(unique),384),np.float32) if representation=='metadata' or c['variant']=='gfs_raw_all'
              else np.asarray(embeddings[vector_ids(unique)],np.float32))
        if representation=='content':
            metadata.fill(0)
        return dict(bank=bank, local=local, ids=ids, body_ids=bodies, available=available, valid_time=validity,
                    scores=scores, metadata=metadata, raw=raw_selected, descriptions=np.asarray(descriptions,np.float32),
                    legal_count=legal_count)


def batchify(samples,device):
    values={k:torch.stack([s[k] for s in samples]).to(device) for k in ('x','xmask','y','ymask')}
    values['origins']=torch.tensor([s['origin'] for s in samples],device=device)
    values['targets']=torch.as_tensor(np.stack([s['targets'] for s in samples]),device=device)
    if 'candidates' in samples[0]:
        pools=[s['candidates'] for s in samples]
        dim=max(1,max(len(p['bank']) for p in pools))
        banks=np.stack([np.pad(p['bank'],((0,dim-len(p['bank'])),(0,0))) for p in pools])
        values['candidates']={k:torch.as_tensor(np.stack([p[k] for p in pools]),device=device)
                              for k in ('local','ids','body_ids','available','valid_time','scores','metadata','raw','descriptions')}
        values['candidates']['bank']=torch.as_tensor(banks,device=device)
    return values
