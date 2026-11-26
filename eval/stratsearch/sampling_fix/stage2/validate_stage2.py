#!/usr/bin/env python3
"""Independent exact small-pool kernels; official fixture traces are comparison targets,
not public ledger input. No actual hidden run cursor/deque is used for inference."""
import itertools,json,collections,sys,random,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parent
RUNROOT=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT
class Unsupported(ValueError):pass

def event_kernel(order,operations):
    cursor=0;visited=set();rows=[];n=len(order)
    for op in operations:
        if op.get('allowed') is None:raise Unsupported('unknown eligibility cannot be imputed')
        allowed=set(op['allowed'])
        for _ in range(n):
            if order[cursor%n] in allowed and order[cursor%n] not in visited:break
            cursor+=1
        # Official exhaustion fallback returns current item even if the loop found none.
        selected=order[cursor%n];visited.add(selected);cursor+=1
        rows.append(dict(selected=selected,cursor=cursor,visited=sorted(visited)))
    return rows

def relic_kernel(order,operations,original,refresh=False):
    bag=list(order);rows=[]
    for op in operations:
        kind=op['kind'];selected=None
        if kind=='remove':bag=[x for x in bag if x not in set(op['ids'])]
        elif kind in ('draw','probe'):
            if op.get('allowed') is None:raise Unsupported('unknown prune eligibility')
            allowed=set(op['allowed']);bag=[x for x in bag if x in allowed]
            if not bag and refresh:bag=[x for x in original if x in allowed]
            if kind=='draw':
                if op.get('eligible') is None:raise Unsupported('unknown filter')
                indices=[i for i,x in enumerate(bag) if x in set(op['eligible'])]
                if indices:selected=bag.pop(indices[0] if op['side']=='front' else indices[-1])
        else:raise Unsupported('unknown/hidden operation must be marginalized, not copied as observation')
        row=dict(selected=selected,remaining=bag.copy())
        if kind=='probe':row['available']=bool(bag)
        rows.append(row)
    return rows

def public_event_posterior(pool,ledger):
    if any(any(x.get('allowed') is None for x in row['eligible']) for row in ledger):
        raise Unsupported('unresolved public eligibility')
    if len(pool)>9:raise Unsupported('exact enumeration limited to9 distinct entries')
    out=[]
    ops=[dict(allowed=[x['id'] for x in row['eligible'] if x['allowed']]) for row in ledger]
    for permutation in itertools.permutations(pool):
        trace=event_kernel(permutation,ops)
        if all(t['selected']==o['observed'] for t,o in zip(trace,ledger)):
            out.append(dict(order=permutation,cursor=trace[-1]['cursor']))
    return out

def public_relic_posterior(pool,operations,observed,original,refresh=False):
    if len(pool)>9 or len(set(pool))!=len(pool):raise Unsupported('exact small distinct pool only')
    if len(operations)!=len(observed):raise Unsupported('visibility specification required')
    if any(op.get('visibility')!='public' for op in operations):
        raise Unsupported('hidden consumption must not masquerade as public operation')
    out=[]
    for order in itertools.permutations(pool):
        trace=relic_kernel(order,operations,original,refresh)
        if [row['selected'] for row in trace]==observed:
            out.append(dict(initialOrder=order,remaining=trace[-1]['remaining']))
    return out

def sample_exact_small_states(states,key,n):
    if not states:raise Unsupported('inconsistent public history; zero posterior support')
    rng=random.Random(key)
    # Every accepted initial permutation has equal prior weight; retaining each one
    # preserves multiplicity of identical residual states after filtered removals.
    return [copy.deepcopy(states[rng.randrange(len(states))]) for _ in range(n)]

def sampler_checks():
    el=[dict(eligible=[dict(id='A',allowed=True),dict(id='B',allowed=False),dict(id='C',allowed=True)],observed='A')]
    original=copy.deepcopy(el);es=public_event_posterior(['A','B','C'],el)
    assert len(es)==3 and collections.Counter(s['cursor'] for s in es)=={1:2,2:1}
    ops=[dict(kind='draw',side='front',eligible=['A','B'],allowed=['A','B','C'],visibility='public')]
    rs=public_relic_posterior(['A','B','C'],ops,['A'],['A','B','C'])
    assert collections.Counter(tuple(s['remaining']) for s in rs)=={('B','C'):1,('C','B'):2}
    x=sample_exact_small_states(es,'common_sample_7',32);y=sample_exact_small_states(es,'common_sample_7',32)
    z=sample_exact_small_states(es,'different_sample_8',32)
    assert x==y and x!=z and el==original
    checks=dict(eventSupport=3,relicSupport=3,sameKeyReplay=True,preActionCRN=True,differentKeyChanges=True,inputHistoryUnchanged=True,
      exactness='uniform initial permutation prior for this small component ONLY; not posterior over finite real game seeds or entire run state')
    (ROOT/'small_sampler_tests.json').write_text(json.dumps(checks,indent=2));return checks

def references():
    official=[json.loads(l) for l in (ROOT/'reference_v3/official_traces.jsonl').read_text().splitlines()]
    counts=collections.Counter();mismatches=[]
    for row in official:
        predicted=event_kernel(row['initialOrder'],row['operations']) if row['kernel']=='event' else relic_kernel(row['initialOrder'],row['operations'],row['originalRefreshOrder'],row['refresh'])
        counts[row['name']]+=1
        if predicted!=row['observations']:mismatches.append(dict(name=row['name'],initial=row['initialOrder'],predicted=predicted,official=row['observations']))
    # Condition ONLY on the first publicly revealed event. Do not condition on latent cursor.
    e=[o for o in official if o['name']=='event_hidden_skip_two_steps'];a,b,c=e[0]['pool']
    consistent=[o for o in e if o['observations'][0]['selected']==a]
    dist=collections.Counter(o['observations'][1]['selected'] for o in consistent)
    cursors=collections.Counter(o['observations'][0]['cursor'] for o in consistent)
    assert len(consistent)==3 and dist[b]==1 and dist[c]==2
    own=collections.Counter()
    for order in itertools.permutations([a,b,c]):
        t=event_kernel(order,e[0]['operations'])
        if t[0]['selected']==a:own[t[1]['selected']]+=1
    assert own==dist
    # Filtered relic posterior retains multiplicity from removed slots.
    rr=[o for o in official if o['name']=='filtered_front'];ra,rb,rc=rr[0]['pool']
    rconsistent=[o for o in rr if o['observations'][0]['selected']==ra]
    rdist=collections.Counter(','.join(o['observations'][0]['remaining']) for o in rconsistent)
    assert rdist[f'{rb},{rc}']==1 and rdist[f'{rc},{rb}']==2
    refresh=[o for o in official if o['name']=='deterministic_refresh']
    assert len({tuple(x['selected'] for x in o['observations'][3:]) for o in refresh})==1
    # Exhaust every visible-observation prefix, never condition on the internal cursor/deque.
    grouped=collections.defaultdict(list)
    for o in official:grouped[o['name']].append(o)
    conditionalChecks=0
    for name,items in grouped.items():
        for length in range(1,len(items[0]['operations'])+1):
            predictedStates=collections.defaultdict(collections.Counter);officialStates=collections.defaultdict(collections.Counter)
            for o in items:
                ownTrace=event_kernel(o['initialOrder'],o['operations']) if o['kernel']=='event' else relic_kernel(o['initialOrder'],o['operations'],o['originalRefreshOrder'],o['refresh'])
                for target,traces in [(predictedStates,ownTrace),(officialStates,o['observations'])]:
                    visible=tuple((v['selected'],v.get('available')) for v in traces[:length])
                    hidden=json.dumps(traces[length-1],sort_keys=True)
                    target[visible][hidden]+=1
            assert predictedStates==officialStates
            conditionalChecks+=len(officialStates)
    rejectTests=0
    try:event_kernel([a,b,c],[dict(allowed=None)])
    except Unsupported:rejectTests+=1
    try:relic_kernel([ra,rb,rc],[dict(kind='draw',side='front',eligible=None,allowed=[ra,rb,rc])],[ra,rb,rc])
    except Unsupported:rejectTests+=1
    try:relic_kernel([ra],[dict(kind='hidden_draw_return_leaked')],[ra])
    except Unsupported:rejectTests+=1
    assert rejectTests==3
    out=dict(status='EXACT_SMALL_POOL_KERNEL_REFERENCE_ONLY',officialRows=len(official),caseCounts=dict(counts),mismatches=mismatches,
      exactRejectTests=rejectTests,exhaustiveConditionalPrefixChecks=conditionalChecks,eventPosterior=dict(condition=f'first_public_event={a}',consistentPriorOrders=3,nextEventCounts=dict(dist),latentCursorCounts={str(k):v for k,v in cursors.items()},naiveRemainingShuffleWrong='would assign1/2 instead of1/3 versus2/3'),
      relicPosterior=dict(condition=f'first_filtered_public_relic={ra}',remainingMultiplicity=dict(rdist)),
      deterministicRefreshMatches=True,
      fullStatePosteriorValidated=False,limitations=['single relic rarity only','supplied public filter/prune operations; not inferred from actual hidden draws','no cross-bag/multiplayer fallback','no joint run/player seed posterior or boss/ancient/map conditioning','public ledger is intentionally partial'])
    (ROOT/'reference_v3_validation.json').write_text(json.dumps(out,indent=2));assert not mismatches
    return out

def actual_ledgers():
    rows=[];forbidden={'eventsvisited','skippedids','cursor','_deques','_rngs','hiddenhash','runseed','playerseed'}
    def lint(o,path=''):
        if isinstance(o,dict):
            for k,v in o.items():
                if k.lower() in forbidden:raise AssertionError('hidden key in PUBLIC ledger: '+path+'/'+k)
                lint(v,path+'/'+k)
        elif isinstance(o,list):
            for i,v in enumerate(o):lint(v,path+'/'+str(i))
    for seed in ['AX67DW3X0K','WLHSV4VHNZ']:
        on=RUNROOT/'ledger_on'/seed;off=RUNROOT/'ledger_off'/seed
        if not (on/'actions.jsonl').exists() or not (off/'actions.jsonl').exists():
            rows.append(dict(seed=seed,complete=False));continue
        t1=[json.loads(x) for x in (on/'actions.jsonl').read_text().splitlines()]
        t0=[json.loads(x) for x in (off/'actions.jsonl').read_text().splitlines()]
        public=[json.loads(x) for x in (on/'public.jsonl').read_text().splitlines()]
        for x in public:lint(x)
        audit=[json.loads(x) for x in (on/'observer_audit.jsonl').read_text().splitlines()]
        events=[x for x in public if x['kind']=='event_revealed' and x['request']]
        unknown=collections.Counter(e['id'] for x in events for e in x['request']['eligible'] if e['allowed'] is None)
        acquired=sum(bool(x.get('addedRelics')) for x in public)
        rejections=collections.Counter()
        for ev in events:
            try:public_event_posterior(ev['request']['pool'],[dict(eligible=ev['request']['eligible'],observed=ev['id'])])
            except Unsupported as ex:rejections[str(ex)]+=1
        full=len(t1)==len(t0) and t1==t0
        rows.append(dict(seed=seed,complete=True,actions=len(t1),allActionsAndObservationHashesEqual=full,
          auditChecks=len(audit),auditFailures=sum(not x['unchanged'] for x in audit),publicEvents=len([x for x in public if x['kind']=='event_revealed']),
          regularEvents=len(events),unknownEligibility=dict(unknown),publicRelicChangeSnapshots=acquired,
          poolSizes=sorted({len(x['request']['pool']) for x in events}),exactPosteriorRefusals=dict(rejections),publicSchemaLint=True))
    return rows

if __name__=='__main__':
    ref=references();small=sampler_checks();real=actual_ledgers()
    result=dict(status='STAGE2_LOCAL_REFERENCE_AND_PUBLIC_LEDGER_ONLY_FULL_SAMPLER_NOT_PASSED',referenceRows=ref['officialRows'],referenceMismatches=len(ref['mismatches']),exhaustiveConditionalPrefixChecks=ref['exhaustiveConditionalPrefixChecks'],smallSampler=small,ledgerRegression=real)
    RUNROOT.mkdir(exist_ok=True)
    (RUNROOT/'summary.json').write_text(json.dumps(result,indent=2));(RUNROOT/'DONE').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if any(not r.get('complete') or not r.get('allActionsAndObservationHashesEqual') or r.get('auditFailures') for r in real):sys.exit(2)
