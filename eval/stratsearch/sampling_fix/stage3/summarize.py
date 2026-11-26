#!/usr/bin/env python3
import json,collections,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
# Diagnostic-only oracle reads private child truth; conditional_events.py never reads it.
from conditional_events import replay
rows=[];names=collections.defaultdict(lambda:dict(checks=0,mismatches=0,mutations=0,known=0,values=set()))
for seed in ['AX67DW3X0K','WLHSV4VHNZ']:
    on=ROOT/'ledger_on'/seed;off=ROOT/'ledger_off'/seed
    if not (on/'actions.jsonl').exists() or not (off/'actions.jsonl').exists():rows.append(dict(seed=seed,complete=False));continue
    a=[json.loads(l) for l in (on/'actions.jsonl').read_text().splitlines()];b=[json.loads(l) for l in (off/'actions.jsonl').read_text().splitlines()]
    pub=[json.loads(l) for l in (on/'public.jsonl').read_text().splitlines()]
    audit=[json.loads(l) for l in (on/'observer_audit.jsonl').read_text().splitlines()]
    direct=[x for x in audit if 'unchanged' in x];forks=[x['check'] for x in audit if 'check' in x]
    truth={}
    for f in (on/'private_predicate_truth').glob('predicate_*.json'):
        d=json.loads(f.read_text());truth[int(f.stem.split('_')[-1])]=d
        for p in d.get('rows',[]):
            n=names[p['name']];n['checks']+=1;n['known']+=p['expected'] is not None;n['mismatches']+=p['matched'] is False
            n['mutations']+=not p['generatorUnchanged'];n['values'].add(p['actual'])
    histories={};cursorChecks=[];regular=[]
    for ev in pub:
        if ev.get('kind')!='event_revealed' or not ev.get('request'):continue
        req=ev['request'];regular.append(ev);act=ev['act'];h=histories.setdefault(act,[])
        private=truth.get(req['sequence']+1)
        if private and 'eventOrder' in private:
            prior=replay(private['eventOrder'],h)
            before=0 if prior is None else prior['cursor']
            advance=0 if prior is None else prior['knownAdvances']
            # Empty history starts at0; public nonqueue advances are not observations of skipped IDs.
            before+=req['publicKnownNonQueueAdvances']-advance
            cursorChecks.append(before==private['eventCursorBefore'])
        h.append(dict(knownAdvances=req['publicKnownNonQueueAdvances'],allowed={x['id'] for x in req['eligible'] if x['allowed'] is True},observed=ev['id']))
        if private and 'eventOrder' in private:cursorChecks.append(replay(private['eventOrder'],h) is not None)
    rows.append(dict(seed=seed,complete=True,actions=len(a),allPolicyObservationActionHashesEqual=a==b,
      observerChecks=len(direct),observerFailures=sum(not x['unchanged'] for x in direct),forks=len(forks),hung=sum(x['hung'] for x in forks),
      childErrors=sum(x['status']!=0 for x in forks),allForkParentsUnchanged=all(x['parentUnchanged'] for x in forks),
      eventRequests=len(regular),completeEligibility=sum(x['request']['eligibilityTableComplete'] for x in regular),
      domainSupported=sum(x['request']['eventComponentRequestSupported'] for x in regular),
      publicAdvanceTruthChecks=len(cursorChecks),publicAdvanceTruthPass=sum(cursorChecks)))
for v in names.values():v['values']=sorted(v['values'])
out=dict(status='STAGE3_PUBLIC_PREDICATES_AND_EVENT_COMPONENT_ONLY_FULL_SAMPLER_NOT_PASSED',runs=rows,predicates=dict(names),
 totalPredicateChecks=sum(n['checks'] for n in names.values()),knownPredicateChecks=sum(n['known'] for n in names.values()),
 predicateMismatches=sum(n['mismatches'] for n in names.values()))
if (ROOT/'event_component_samples.json').exists():
 e=json.loads((ROOT/'event_component_samples.json').read_text());out['eventComponent']={k:v for k,v in e.items() if k!='rows'}
(ROOT/'summary.json').write_text(json.dumps(out,indent=2));(ROOT/'DONE').write_text(json.dumps({k:v for k,v in out.items() if k!='predicates'},indent=2))
print(json.dumps({k:v for k,v in out.items() if k!='predicates'},indent=2))
