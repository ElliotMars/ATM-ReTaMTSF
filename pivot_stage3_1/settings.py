"""Layered experiment plan; sensitivity knobs are opt-in."""
from functools import lru_cache
from math import isfinite

from pivot_stage2.common import ROOT, TASKS, digest, sha
from pivot_stage3.settings import config as old_config, code_binding as old_code

ART = ROOT / 'artifacts/pivot_stage3_1'
STAGE3 = 'f922a04232c3c45a468bddc2a4f032ed27cb9595'
SEEDS = (2024, 2025, 2026)
SCREEN_H = {'stocknet': 5, 'jena': 24, 'caiso': 24}
MAIN = ('numerical_only', 'ctsr_only', 'semantic_temporal', 'stage3_legacy',
        'singleton_fixed', 'singleton_adaptive', 'conditional_fixed', 'full_pivot')
SCREEN = MAIN[1:]
ABLATIONS = ('without_retrieval_horizon','channelwise_retrieval','without_set_features',
             'pure_coherence','pairwise_pearson','without_ctsr',
             'stage2_similarity','random_channel')
ALIASES = {'stage3_coherence':'pure_coherence','reliability_coherence':'full_pivot',
           'conditional_adaptive':'full_pivot','without_utility':'semantic_temporal','without_synthesis':'without_ctsr'}
SENSITIVITY = {'stocknet':('lag0','lag3'),
               'jena':('lag3','lag6','timezone_cet_common','timezone_berlin','timezone_utc'),
               'caiso':('lag1','lag6','timezone_pacific_common','timezone_utc','timezone_fixed_pst',
                        'strict_inputs_full','strict_inputs_numeric')}


def config(dataset,horizon,variant='full_pivot',seed=2024,**overrides):
    variant=ALIASES.get(variant,variant)
    if variant not in MAIN+ABLATIONS+SENSITIVITY[dataset]:
        raise ValueError(f'Unsupported variant {variant} for {dataset}')
    base=old_config(dataset,horizon,variant if variant in SENSITIVITY[dataset] else 'full_pivot',seed)
    numeric=variant in {'numerical_only','ctsr_only','strict_inputs_numeric'}
    no_utility=numeric or variant in {'semantic_temporal','stage3_legacy'}
    no_ctsr=variant in {'numerical_only','without_ctsr','without_synthesis'}
    method={'pure_coherence':'coherence','pairwise_pearson':'pairwise_pearson',
            'stage2_similarity':'stage2','random_channel':'random'}.get(variant,'reliability')
    singleton=variant.startswith('singleton') or variant=='without_set_features'
    c=base | dict(variant=variant, legacy=variant=='stage3_legacy',
        utility=not no_utility, ranking=not numeric, fusion=not numeric,
        coherence='none' if no_ctsr else method, synthesis=not no_ctsr,
        retrieval_horizon_condition=variant not in {'without_retrieval_horizon','channelwise_retrieval'},
        decoder_horizon_condition=True, utility_valid_time_features=True,
        retrieval_scope='channelwise' if variant=='channelwise_retrieval' else 'horizonwise',
        set_features=variant!='without_set_features',
        conditional=not singleton, adaptive=not no_utility and not variant.endswith('_fixed'),
        max_k=4, utility_threshold=0., reliability_lambda=2., min_pair_observations=8,
        ctsr_k=4, synthesis_score_bias=0., signed_pearson_synthesis_weight=0., nonempty_contexts_per_target=3,
        marginal_candidates_per_context=8, context_sampling='mixed', candidate_block=8,
        empty_context_supervision=True, calibration=False)
    c.update(overrides)
    if not 1<=c['max_k']<=8 or c['m']<c['max_k'] or c['m']>64:
        raise ValueError('Require 1 <= max_k <= 8 and max_k <= M <= 64')
    if not 0<=c['nonempty_contexts_per_target']<=16 or not 1<=c['marginal_candidates_per_context']<=64:
        raise ValueError('Invalid bounded conditional sampling budget')
    if c['max_k']>1 and c['utility'] and c['nonempty_contexts_per_target']<c['max_k']-1:
        raise ValueError('Training must cover every context size through max_k-1')
    if c['context_sampling'] not in ('uniform','coarse_prefix','mixed'):
        raise ValueError('Unknown context sampling policy')
    for key in ('utility_threshold','reliability_lambda','signed_pearson_synthesis_weight'):
        if not isfinite(c[key]) or c[key]<0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if not 2<=c['min_pair_observations']<=c['lookback'] or c['candidate_block']<1:
        raise ValueError('Invalid Pearson or candidate chunk size')
    if c['calibration'] and not c['adaptive']:
        raise ValueError('Calibration requires an adaptive utility variant')
    c['max_context_size']=c['max_k']-1
    return c


def policy(c,phase):
    keys=('dataset','horizon','seed','lookback','channels','timezone','common','inputs','lag','m',
          'max_k','coherence','synthesis','ctsr_k','min_pair_observations','reliability_lambda',
          'synthesis_score_bias','signed_pearson_synthesis_weight','width','horizon_block','alpha','beta','eta','proposal_beta','teacher_epochs',
          'batch_size','lr','legacy')
    if phase!='teacher':
        keys+=('nonempty_contexts_per_target','marginal_candidates_per_context','context_sampling',
               'empty_context_supervision','max_context_size','candidate_block')
    if phase in ('scorer','calibration'):
        keys+=('retrieval_horizon_condition','retrieval_scope','utility_valid_time_features',
               'set_features','scorer_epochs')
    return {k:c[k] for k in keys}


@lru_cache(maxsize=1)
def code_binding():
    return digest({'stage3':old_code(),'new':{p.name:sha(p) for p in
                  sorted((ROOT/'pivot_stage3_1').glob('*.py'))}})
