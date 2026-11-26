from common import *
planned=[r for r in M['seed_rows'] if r['phase']=='main'];results=json.loads((D/'process_results.json').read_text()) if (D/'process_results.json').exists() else [];by={x['run_id']:x for x in results};data=[];missing=[];bad=[];checks_total=0;checks_passed=0
for r in planned:
 p=D/'runs'/r['run_id']
 if not(p/'terminal.label.json').exists():missing.append(r['run_id']);continue
 try:
  t,c=validate(r,p);checks_total+=len(c);checks_passed+=sum(c.values());data.append((r,t,p))
 except Exception as e:bad.append(dict(run_id=r['run_id'],error=repr(e)))
accounted=[];labeled=[];normal=[]
for r in planned:
 if r['run_id'] not in by:break
 accounted.append(r['run_id'])
for r in planned:
 if not(D/'runs'/r['run_id']/'terminal.label.json').exists():break
 labeled.append(r['run_id'])
for r in planned:
 p=D/'runs'/r['run_id']/'terminal.label.json'
 if not p.exists() or not json.loads(p.read_text())['label_mask']:break
 normal.append(r['run_id'])
classes={s:collections.Counter() for s in set(['train','validation']+[r['split'] for r in planned])};ks={str(k):collections.Counter() for k in range(1,13)};support=collections.Counter();chosen=collections.Counter();sizes=collections.Counter();floors=[];qfloors=[];rootphases=collections.Counter();unreached=[];censored=[];perrun=[]
for r,t,p in data:
 cl=classes[r['split']];cl['completed_runs']+=1;cl['terminal_wins']+=t['y_win']==1;cl['valid_Q']+=t['q_label_mask'];cl['positive_Q']+=t['q_y_win']==1;cl['negative_Q']+=t['q_y_win']==0;cl['unintervened']+=t['interventions']==0;cl['censored_Q']+=t['interventions']==1 and not t['q_label_mask'];k=ks[str(t['k'])];k['assigned_complete_runs']+=1;k['intervened']+=t['interventions'];k['valid_Q']+=t['q_label_mask'];k['wins_Q']+=t['q_y_win']==1;floors.append(t['observed_floor'])
 row=dict(run_id=r['run_id'],split=r['split'],K=t['k'],intervened=t['interventions'],changed=t['changed'],status=t['status'],terminal_win=t['y_win'],Q_win=t['q_y_win'],final_floor=t['observed_floor'])
 if t['interventions']:
  b=json.loads((p/'root.behavior.json').read_text());sizes[b['candidate_count']]+=1;support.update(c['kind'] for c in b['candidates']);chosen[next(c for c in b['candidates'] if c['source_action_index']==b['chosen_action'])['kind']]+=1;events=[json.loads(l) for l in (p/'events.jsonl').read_text().splitlines()];root=next(e for e in events if e['phase']=='intervention');row.update(root_floor=root['floor'],root_step=root['step'],chosen_label=next(c for c in b['candidates'] if c['source_action_index']==b['chosen_action'])['label']);qfloors.append(root['floor']);rootphases['floor1to16' if root['floor']<=16 else 'floor17to33' if root['floor']<=33 else 'floor34plus']+=1
  if not t['q_label_mask']:censored.append(r['run_id'])
 else:unreached.append(r['run_id'])
 perrun.append(row)
prefix_set=set(normal);prefix=[x for x in perrun if x['run_id'] in prefix_set];confirms=[r for r in json.loads((R/'eval/stratsearch/critic_intervention/attempt2/manifest.json').read_text())['seed_rows'] if r['phase']=='confirmation_sealed'];assert len(confirms)==8;assert not any((D/'runs'/r['run_id']).exists() for r in confirms);assert sha(MODEL)==M['model_sha256'];binary=json.loads((D/'binary_collection.sha256.json').read_text());binary_ok=all(sha(D/'binary_collection'/p)==h for p,h in binary.items());assert binary_ok
summary=dict(hkt=now(),planned_runs=256,attempts_accounted=len(results),validated_terminal_records=len(data),missing_terminal=missing,validation_failures=bad,completed_attempt_prefix=len(accounted),completed_label_prefix=len(labeled),normal_outcome_prefix=len(normal),normal_prefix_valid_Q=sum(x['Q_win'] is not None for x in prefix),normal_prefix_positive_Q=sum(x['Q_win']==1 for x in prefix),unintervened_count=len(unreached),unintervened_ids=unreached,censored_intervened_ids=censored,valid_Q=sum(t['q_label_mask'] for r,t,p in data),positive_Q=sum(t['q_y_win']==1 for r,t,p in data),negative_Q=sum(t['q_y_win']==0 for r,t,p in data),terminal_wins=sum(t['y_win']==1 for r,t,p in data),changed_actions=sum(t['changed'] for r,t,p in data),class_balance={s:dict(v) for s,v in classes.items()},K_support={k:dict(v) for k,v in ks.items()},candidate_count_histogram=dict(sizes),supported_slots=dict(support),chosen_kinds=dict(chosen),root_floor_distribution=dict(min=min(qfloors) if qfloors else None,max=max(qfloors) if qfloors else None,mean=sum(qfloors)/len(qfloors) if qfloors else None,bins=dict(rootphases)),engine_errors=sum(t['error'] is not None for r,t,p in data),process_failures=sum(x.get('exit_code')!=0 for x in results),timeouts=sum(x.get('timed_out',False) for x in results),checks_passed=checks_passed,checks_total=checks_total,full256_all_terminal_validated=len(data)==256 and not bad,official_model_unchanged=True,pinned_binary_unchanged=binary_ok,old_confirm8_used=0,training_started=False,source_dll_sha256=binary['Sts2Sim.dll'],source_manifest_sha256=SRC,distribution='K uniform1..12, not pooled unconditionally with old K1..3 evaluation',partial_warning='If incomplete, all retained labels are inventory, not a complete-cohort win-rate estimate. Report predetermined normal prefix plus missing/failures; do not select only fast-finishing outcomes.')
atomic(D/'summary.json',summary);atomic(D/'run_records.json',perrun)
status=json.loads((D/'RUNNING.json').read_text());done=json.loads((D/'DONE').read_text()) if (D/'DONE').exists() else None
text=f'''# K1–12单次真实选牌介入：主批状态\n\n更新{summary['hkt']} HKT。计划256新独立seed，固定192train64val，按3:1交错执行；开发数据不混主数据，原8confirm不动。所有结局仅离线标签，无世界重采样/无fork/无训练/无部署，多房间search仍禁用。\n\n主driver PID{status['pid']}，开始{status['started_hkt']} HKT，硬截止{status['hard_deadline_hkt']} HKT，停新截止{status['stop_new_deadline_hkt']} HKT；最多2CPU父进程，逐局120秒，3秒清理，总预算120分钟。不自动加批，不因胜负替换seed。\n\n当前已记录尝试{len(results)}/256、有效终局记录{len(data)}，有效Q={summary['valid_Q']}（正{summary['positive_Q']}/负{summary['negative_Q']}）；未介入{len(unreached)}全部保留、未捏造Q，介入后censor={len(censored)}。完整尝试/标签/正常结局前缀={len(accounted)}/{len(labeled)}/{len(normal)}。missing与失败见summary.json。候选数={dict(sizes)}、真实Skip支持/选择见summary。\n\n新K窗口覆盖和旧1–3不同，不能无条件合并评价；更晚root天然受能否到达限制，按K/rootfloor分别报告。root floor分布={summary['root_floor_distribution']}。\n\n状态{done}。主要恢复文件：RUNNING.json、PROGRESS.json、processes/逐任务PID命令与elapsed、process_results.json、summary.json、run_records.json、DONE、FINAL_REPORT_DONE。模型/游戏build/编译前后源码及可执行SHA均已封存；原始游戏文件与模型不外传。\n'''
(D/'README.md').write_text(text);print(json.dumps(summary,indent=2))
