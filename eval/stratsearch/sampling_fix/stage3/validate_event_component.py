#!/usr/bin/env python3
"""Independent official fixture vs public-input event replay; not a full-game proof."""
import collections,itertools,json
from pathlib import Path
from conditional_events import replay
R=Path(__file__).resolve().parent
traces=[json.loads(l) for l in (R/'reference/official_traces.jsonl').read_text().splitlines()]
events=[x for x in traces if x['kernel']=='event'];failures=[];groups={};checks=0
for row in events:
    h=[]
    for i,(op,obs) in enumerate(zip(row['operations'],row['observations'])):
        h.append(dict(knownAdvances=op.get('knownAdvances',0),allowed=set(op['allowed']),observed=obs['selected']))
        model=replay(row['initialOrder'],h);checks+=1
        if model is None or model['cursor']!=obs['cursor'] or model['visited']!=obs['visited']:
            failures.append(dict(name=row['name'],prefix=i+1,kind='trajectory',official=obs,model=model))
        public=json.dumps([dict(x,allowed=sorted(x['allowed'])) for x in h],sort_keys=True)
        key=(row['name'],public)
        g=groups.setdefault(key,dict(pool=row['pool'],history=h.copy(),official=collections.Counter()))
        g['official'][(tuple(row['initialOrder']),obs['cursor'],tuple(obs['visited']))]+=1
for (name,_),g in groups.items():
    model=collections.Counter()
    for order in itertools.permutations(g['pool']):
        state=replay(order,g['history'])
        if state is not None:model[(order,state['cursor'],tuple(state['visited']))]+=1
    if model!=g['official']:failures.append(dict(name=name,kind='conditional_support_or_multiplicity',prefix=len(g['history'])))
# Existing independent relic kernel remains a limited single-bag artificial reference only.
import sys
sys.path.insert(0,str(R.parent/'stage2'))
from validate_stage2 import relic_kernel
relics=[x for x in traces if x['kernel']=='relic']
for row in relics:
    if relic_kernel(row['initialOrder'],row['operations'],row['originalRefreshOrder'],row['refresh'])!=row['observations']:
        failures.append(dict(name=row['name'],kind='relic_regression'))
out=dict(status='PASS_COMPONENT_REFERENCE_ONLY' if not failures else 'FAIL',eventTraces=len(events),eventTrajectoryPrefixChecks=checks,conditionalSupportMultiplicityChecks=len(groups),relicRegressionTraces=len(relics),failures=failures,scope='Specified uniform permutation prior; synthetic three-event pool, public nonqueue advances, hidden skips and exhaustion. Not finite shared PRNG or full game posterior.')
(R/'exact_component_validation.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
raise SystemExit(bool(failures))
