#!/usr/bin/env python3
"""Bounded event-component rejection sampler. INPUT: public.jsonl ONLY.
No reads of private_predicate_truth, actual event cursor/order, game files, or run RNG seed.
Exact conditional component law under ideal uniform initial-permutation prior; NOT full game posterior.
"""
import json,random,time,hashlib,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parent
N=8;MAX_PROPOSALS=100000;START=time.monotonic();GLOBAL_SECONDS=90

def replay(order,history,match=True):
    cursor=0;advance=0;visited=set();n=len(order)
    for op in history:
        delta=op['knownAdvances']-advance
        if delta<0:raise ValueError('public advance history went backwards')
        cursor+=delta;advance=op['knownAdvances'];allowed=op['allowed']
        for _ in range(n):
            if order[cursor%n] in allowed and order[cursor%n] not in visited:break
            cursor+=1
        selected=order[cursor%n]
        if match and selected!=op['observed']:return None
        visited.add(selected);cursor+=1
    return dict(order=list(order),cursor=cursor,knownAdvances=advance,visited=sorted(visited))

def draw(pool,history,key):
    if len(pool)!=len(set(pool)) or not pool:raise ValueError('distinct public initial pool required')
    rng=random.Random(key);states=[]
    for j in range(MAX_PROPOSALS):
        order=pool.copy();rng.shuffle(order)
        state=replay(order,history)
        if state is not None:
            states.append(state)
            if len(states)==N:return dict(complete=True,proposals=j+1,states=states)
    return dict(complete=False,proposals=MAX_PROPOSALS,states=states,reason='FIXED_PROPOSAL_CAP_NOT_RELABELED_PASS')

def run():
    rows=[];case=0;replayCheck=None;inputInvariant=True
    for seed in ['AX67DW3X0K','WLHSV4VHNZ']:
        file=ROOT/'ledger_on'/seed/'public.jsonl'
        if not file.exists():continue
        histories={};pools={};unsupported={}
        for ev in map(json.loads,file.read_text().splitlines()):
            if ev.get('kind')!='event_revealed' or not ev.get('request'):continue
            req=ev['request'];act=ev['act'];case+=1
            history=histories.setdefault(act,[]);pool=req['pool']
            if act in pools and pools[act]!=pool:unsupported[act]='public_initial_pool_changed'
            pools[act]=pool
            if not req.get('eventComponentRequestSupported') or not ev.get('observedInGeneratedPool'):unsupported[act]='unsupported_public_eligibility_or_hook_domain'
            if any(x['allowed'] is None for x in req['eligible']):unsupported[act]='unknown_public_eligibility'
            op=dict(knownAdvances=req['publicKnownNonQueueAdvances'],allowed={x['id'] for x in req['eligible'] if x['allowed'] is True},observed=ev['id'])
            history.append(op)
            base=dict(seedLabel=seed,act=act,floor=ev['floor'],prefix=len(history),poolSize=len(pool),sampleKey=f'stage3_event_component_{case}')
            if act in unsupported:rows.append(dict(**base,complete=False,reason=unsupported[act],accepted=0));continue
            if time.monotonic()-START>GLOBAL_SECONDS:rows.append(dict(**base,complete=False,reason='GLOBAL_BUDGET_NO_NEW_REQUEST',accepted=0));continue
            original=copy.deepcopy((pool,history));t=time.monotonic();out=draw(pool,history,base['sampleKey'])
            inputInvariant &= (pool,history)==original
            states=out['states'];hashes=[hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest() for s in states]
            legal=all(replay(s['order'],history)==s for s in states)
            row=dict(**base,complete=out['complete'],reason=out.get('reason'),proposals=out['proposals'],accepted=len(states),distinctStates=len(set(hashes)),
                allObservedHistoryPreserved=legal,seconds=time.monotonic()-t,states=states)
            rows.append(row)
            if replayCheck is None and out['complete']:
                again=draw(pool,history,base['sampleKey']);different=draw(pool,history,base['sampleKey']+'_different')
                replayCheck=dict(sameKey=out==again,preActionCRN=out==again,differentKey=out['states']!=different['states'])
    summary=dict(status='EVENT_COMPONENT_UNIFORM_PRIOR_ONLY_NOT_FULL_SAMPLER',N=N,maxProposals=MAX_PROPOSALS,requests=len(rows),
      completed=sum(r['complete'] for r in rows),incomplete=sum(not r['complete'] for r in rows),accepted=sum(r['accepted'] for r in rows),
      inputHistoryUnchanged=inputInvariant,replayCheck=replayCheck,seconds=time.monotonic()-START,
      scope='No integration into stratplay. Uniform-permutation event component conditional on public eligibility/history, including public Neow/Ancient cursor advances. No actual hidden order or original seed input.',rows=rows)
    (ROOT/'event_component_samples.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))
if __name__=='__main__':run()
