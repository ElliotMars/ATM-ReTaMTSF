from pivot_stage2.common import ROOT, TASKS, digest, sha
from pivot_stage2_v2.configurations import configuration as jena_base
from pivot_stage2_v3.configurations import configuration as caiso_base
from pivot_stage2.configurations import configuration as stocknet_base

ART = ROOT / 'artifacts/pivot_stage3'
DATA = ROOT / 'dataset/PIVOT'
SEEDS = (2024, 2025, 2026)
LEGACY = dict(stocknet=stocknet_base, jena=lambda _, h, v: jena_base(h, v),
              caiso=lambda _, h, v: caiso_base(h, v))
CORE = ['numerical', 'ctsr_only', 'semantic', 'semantic_temporal', 'semantic_utility', 'full_pivot']
BASE = ['naive', 'dlinear', 'patchtst', 'pivot_base', 'base_numeric', 'text_mean',
        'latest', 'base_semantic', 'base_semantic_temporal', 'itransformer']
ABLATIONS = ['without_ctsr', 'without_synthesis', 'without_semantic', 'without_temporal',
             'without_utility', 'without_horizon', 'without_fusion', 'random_eligible',
             'shuffled_content', 'text_missing', 'metadata_only', 'content_only',
             'utility_no_horizon', 'channelwise', 'pearson', 'stage2_similarity', 'random_channel',
             'm16', 'm64', 'k1', 'k8']
EXTRA = dict(stocknet=['lag0','lag3'], jena=['utility_no_valid_time', 'gfs_legacy_raw', 'gfs_raw_all', 'gfs_raw_selected',
                              'lag3', 'lag6', 'timezone_cet_common', 'timezone_berlin', 'timezone_utc'],
             caiso=['strict_inputs_full', 'strict_inputs_numeric', 'lag1', 'lag6',
                    'timezone_pacific_common', 'timezone_utc', 'timezone_fixed_pst'])
MAIN_EXTRA = {'jena': ['gfs_legacy_raw', 'gfs_raw_all', 'gfs_raw_selected']}
LEGACY_NAMES = {'pivot_base':'full_pivot', 'base_semantic':'semantic', 'base_semantic_temporal':'semantic_temporal',
                'gfs_legacy_raw':'gfs_raw'}


def config(dataset, horizon, variant, seed=2024):
    lookback, horizons, channels = TASKS[dataset]
    if horizon not in horizons or variant not in CORE + BASE + ABLATIONS + EXTRA[dataset]:
        raise ValueError('Unknown dataset, horizon or variant')
    lag = {'stocknet': 1, 'jena': 12, 'caiso': 3}[dataset]
    tz = {'stocknet': 'exchange', 'jena': 'fixed_cet', 'caiso': 'pacific'}[dataset]
    if variant.startswith('lag'):
        lag = int(variant[3:])
    if variant.startswith('timezone_') and not variant.endswith('_common'):
        tz = variant[9:]
    c = dict(dataset=dataset, horizon=horizon, variant=variant, seed=seed, lookback=lookback, channels=channels,
             lag=lag, timezone=tz, common=variant.startswith('timezone_'),
             inputs='strict_inputs' if variant.startswith('strict_inputs') else 'benchmark',
             m={'m16':16,'m64':64}.get(variant,32), k={'k1':1,'k8':8}.get(variant,4),
             width=32, horizon_block=8, alpha=1., beta=.2, proposal_beta=.2, eta=.05, gamma=1.,
             epochs=30, teacher_epochs=10, scorer_epochs=5, patience=5, batch_size=8, lr=.001,
             coherence={'numerical':'none','without_ctsr':'none','pearson':'pearson',
                        'stage2_similarity':'stage2','random_channel':'random'}.get(variant,'coherence'),
             synthesis=variant!='without_synthesis', horizon_condition=variant!='without_horizon',
             fusion=variant not in {'numerical','ctsr_only','without_fusion','strict_inputs_numeric'},
             representation={'metadata_only':'metadata','content_only':'content',
                             'gfs_raw_all':'raw','gfs_raw_selected':'raw'}.get(variant,'text'),
             utility_horizon=variant not in {'without_horizon','utility_no_horizon','channelwise'},
             utility_valid=variant!='utility_no_valid_time',
             channelwise=variant in {'channelwise','without_horizon'},
             utility=variant not in set(BASE)|{'numerical','ctsr_only','semantic','semantic_temporal',
                     'without_utility','without_fusion','random_eligible','text_missing','strict_inputs_numeric',
                     'gfs_legacy_raw','gfs_raw_all'},
             ranking=variant not in {'without_fusion','numerical','ctsr_only','strict_inputs_numeric','text_missing','itransformer'})
    if variant in {'semantic','semantic_utility','without_temporal','content_only','gfs_raw_all'}:
        c['beta'] = 0.
    if variant in {'without_semantic','metadata_only','random_eligible','gfs_raw_all'}:
        c['alpha'] = 0.
    if variant in {'content_only','random_eligible'}:
        c['eta'] = 0.
    if variant in {'semantic','semantic_utility','without_temporal','content_only','random_eligible','gfs_raw_all'}:
        c['proposal_beta'] = 0.
    if variant == 'random_eligible':
        c['beta'] = 0.
    if variant in set(BASE) - {'itransformer'} or variant == 'gfs_legacy_raw':
        fallback = ('numeric_only' if dataset=='jena' else 'numeric_backbone' if dataset=='caiso' else 'backbone')
        name = LEGACY_NAMES.get(variant, fallback if variant=='base_numeric' or
                                (dataset=='jena' and variant in {'naive','dlinear','patchtst'}) else variant)
        c['legacy'] = LEGACY[dataset](dataset,horizon,name)
        if dataset=='jena' and variant in {'naive','dlinear','patchtst'}:
            c['legacy']['model']['name'] = 'persistence' if variant=='naive' else variant
    return c


def teacher_policy(c):
    return {k:c[k] for k in ('dataset','horizon','seed','lookback','channels','lag','timezone','common',
                            'inputs','m','alpha','proposal_beta','eta','width','batch_size','teacher_epochs','lr')} | {
        'metadata_only':c['representation']=='metadata', 'content_only':c['representation']=='content',
        'shuffled':c['variant']=='shuffled_content',
    }


def scorer_policy(c):
    return teacher_policy(c) | {k:c[k] for k in ('utility_horizon','utility_valid','channelwise','coherence','synthesis','scorer_epochs')}


def code_binding():
    files = list((ROOT/'pivot_stage3').glob('*.py'))
    for folder, names in {'pivot_stage2':['common','data','models','metrics','retrieval','configurations'],
                         'pivot_stage2_v2':['data','models','configurations','common'],
                         'pivot_stage2_v3':['data','models','configurations','common']}.items():
        files += [ROOT/folder/(n+'.py') for n in names]
    return digest({str(p.relative_to(ROOT)):sha(p) for p in files})
