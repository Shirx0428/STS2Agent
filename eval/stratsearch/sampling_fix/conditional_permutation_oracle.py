#!/usr/bin/env python3
"""Exact SMALL-POOL posterior reference; not connected to gameplay/search.
Input is initial legal pool + PUBLIC ledger only. Never supply actual hidden suffix.
Enumerates <=9! initial uniform orders, retains those consistent with observations.
This is a distribution oracle for future ledger implementations, not a scalable sampler.
"""
import itertools,json,collections

def posterior(pool,ledger):
    if len(pool)>9 or len(set(pool))!=len(pool):
        raise ValueError('exact reference limited to <=9 distinct initial entries')
    remaining=collections.Counter();initial=0
    for order in itertools.permutations(pool):
        bag=list(order);valid=True
        for op in ledger:
            if op['kind']=='remove':
                bag=[x for x in bag if x not in set(op['ids'])]
            elif op['kind']=='prune':
                bag=[x for x in bag if x in set(op['allowed'])]
            elif op['kind']=='draw':
                eligible=set(op['eligible'])
                indices=[i for i,x in enumerate(bag) if x in eligible]
                i=(indices[0] if op['side']=='front' else indices[-1]) if indices else None
                selected=bag[i] if i is not None else None
                if selected!=op['observed']:valid=False;break
                if i is not None:bag.pop(i)
            else:raise ValueError('unsupported operation; refresh/cross-bag/event constraints not implemented')
        if valid:initial+=1;remaining[tuple(bag)]+=1
    return {'consistentInitialOrders':initial,'remaining':{','.join(k):v for k,v in sorted(remaining.items())},
            'status':'EXACT_SMALL_POOL_REFERENCE_ONLY'}

def self_test():
    result={}
    r=posterior(['A1','A2','B'],[dict(kind='draw',side='front',eligible=['A1','A2'],observed='A1')])
    assert r['remaining']=={'A2,B':1,'B,A2':2};result['filteredFront']=r
    r=posterior(['A','B','C','D'],[dict(kind='draw',side='front',eligible=['A','B','C','D'],observed='A')])
    assert r['consistentInitialOrders']==6 and set(r['remaining'].values())=={1};result['ordinaryFrontUniform']=r
    r=posterior(['A','B','C','D'],[dict(kind='draw',side='front',eligible=['A','B','C','D'],observed='A'),dict(kind='draw',side='back',eligible=['B','C','D'],observed='D')])
    assert r['remaining']=={'B,C':1,'C,B':1};result['frontThenBack']=r
    r=posterior(['A','B','C'],[dict(kind='prune',allowed=['A','B']),dict(kind='draw',side='front',eligible=['A','B'],observed='A')])
    assert r['remaining']=={'B':3};result['pruning']=r
    r=posterior(['A','B','C'],[dict(kind='draw',side='front',eligible=[],observed=None)])
    assert r['consistentInitialOrders']==6 and len(r['remaining'])==6;result['emptyFilterNoRemoval']=r
    return {'tests':5,'passed':5,'cases':result,
    'limitations':'<=9 distinct entries; no refresh, cross-bag coupling, event eligibility history inference or finite PRNG-seed posterior. Future ledger must distinguish public observations from hidden operations.'}

if __name__=='__main__':print(json.dumps(self_test(),indent=2))
