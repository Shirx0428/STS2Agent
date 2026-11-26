from pathlib import Path
import json,datetime,collections
D=Path(__file__).resolve().parent;A=D/'attempt2';M=json.loads((A/'manifest.json').read_text());plan=[r for r in M['seed_rows'] if r['phase']=='expansion'];prefix=[];all_finished=[]
for r in plan:
 p=A/'runs'/r['run_id']/'terminal.label.json'
 if p.exists():all_finished.append(json.loads(p.read_text()))
for r in plan:
 p=A/'runs'/r['run_id']/'terminal.label.json'
 if not p.exists():break
 prefix.append(json.loads(p.read_text()))
completion=json.loads((A/'DONE.expansion').read_text()) if (A/'DONE.expansion').exists() else None
out=dict(hkt=datetime.datetime.now().astimezone().isoformat(),planned_additional_runs=64,finished_labels=len(all_finished),predeclared_complete_prefix=len(prefix),prefix_run_ids=[x['run_id'] for x in prefix],prefix_valid_Q=sum(x['q_label_mask'] for x in prefix),prefix_positive_Q=sum(x['q_y_win']==1 for x in prefix),primary_completion=completion,policy_training_started=False,confirmation_used=0,note='If deadline prevents all64, retain predetermined complete prefix for descriptive accounting, not only fast-finishing runs. Raw later labels preserved, no automatic training. Primary failed validation remains failed; this file does not convert it to a pass.')
(A/'expansion_progress.json').write_text(json.dumps(out,indent=2))
if completion and completion.get('status')=='COMPLETE':
 combined=[]
 for r in M['seed_rows']:
  if r['phase'] not in ['pilot','expansion']:continue
  p=A/'runs'/r['run_id']/'terminal.label.json'
  if p.exists():combined.append(json.loads(p.read_text()))
 (A/'combined_summary.json').write_text(json.dumps(dict(hkt=out['hkt'],independent_runs=len(combined),valid_Q=sum(x['q_label_mask'] for x in combined),positive_Q=sum(x['q_y_win']==1 for x in combined),splits={s:dict(runs=sum(x['split']==s for x in combined),positive_Q=sum(x['split']==s and x['q_y_win']==1 for x in combined)) for s in ['train','validation']},note='Data class balance only. No learned policy, no performance improvement claim, no confirmation runs.'),indent=2))
(A/'expansion_STATUS.md').write_text(f'''# 64局有界扩展状态\n更新{out['hkt']} HKT。计划additional64，总独立主数据76；预先冻结seed/key/K和train48/val16，confirm8不动。已完成{len(all_finished)}/64，预定完整前缀{len(prefix)}。状态{completion}。\n最多2CPU父进程，逐局120秒、整体1800秒硬限，无fork/GPU。结束自动summary.expansion.json / DONE.expansion、expansion_progress.json、若完整则combined_summary.json。未完整时保留预定前缀而不是仅统计快结束局，不自动训练。进程PID和确切命令见expansion_RUNNING.json与processes/。\n''')
print(json.dumps(out,indent=2))
