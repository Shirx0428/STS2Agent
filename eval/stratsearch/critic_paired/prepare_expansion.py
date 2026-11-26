from pathlib import Path
import json,hashlib,random,secrets,datetime,os,sys
D=Path(__file__).resolve().parent;R=D.parents[2];E=D/'expansion64';assert not E.exists(),'Never restart/reseed an expansion';S=json.loads((D/'summary.json').read_text());assert json.loads((D/'DONE').read_text())['status']=='COMPLETE' and not S['failures'] and S['discordant_roots']>0 and S['valid_branch_labels']==S['requested_branches'];E.mkdir()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(E/n).write_text(json.dumps(x,indent=2))
prior=json.loads((D/'manifest.json').read_text());excluded=set(json.loads((D/'exclusion_audit.json').read_text())['excluded']);excluded.update(r['seed'] for r in prior['rows']);rng=random.Random(202611170230);alphabet='0123456789ABCDEFGHJKLMNPQRSTUVWXYZ';rows=[];sys.path.insert(0,str(R/'eval/stratsearch/critic_intervention/expansion_stagecoverage'));from common import draw
for i in range(64):
 while True:
  seed=''.join(rng.choice(alphabet) for _ in range(10))
  if seed not in excluded and seed not in [r['seed'] for r in rows]:break
 key=secrets.token_hex(32);rows.append(dict(run_id=f'paired64_{i:03}',seed=seed,split='validation' if i%4==3 else 'train',randomization_key=key,K=draw(key,'node-k',12)['value']+1))
start=datetime.datetime.now().astimezone();hard=start+datetime.timedelta(minutes=90);stop=hard-datetime.timedelta(minutes=3);M=dict(prior,frozen_hkt=start.isoformat(),planned_worlds=64,planned_train_worlds=48,planned_validation_worlds=16,rows=rows,seed_sampler='random.Random(202611170230), all64 seed/key/K/split fixed before outcomes; excludes pilot8 plus every prior/reserved/dev/confirm seed in pilot exclusion audit',hard_deadline_hkt=hard.isoformat(),stop_new_hkt=stop.isoformat(),pilot_only=False,purpose='bounded offline branch label collection only, no model fit or policy experiment',maximum_additional_worlds=64,hard_minutes=90,reference_compilation_source_manifest_sha256=json.loads((R/'eval/stratsearch/critic_intervention/expansion_stagecoverage/summary.json').read_text())['source_manifest_sha256'],estimated_minutes_from_pilot=S['collection_wall_seconds']/60*8,planning_range_minutes=[45,80],pilot_gate=dict(pilot_summary_sha256=sha(D/'summary.json'),reached_roots=S['reached_roots'],discordant_roots=S['discordant_roots'],all_guards_passed=True),automatic_expansion=False)
write('manifest.json',M);(E/'manifest.sha256').write_text(sha(E/'manifest.json'));write('exclusion_audit.json',dict(excluded=sorted(excluded),pilot_exclusion_audit_sha256=sha(D/'exclusion_audit.json'),intersection=sorted({r['seed'] for r in rows}&excluded),all64_fixed_before_outcomes=True))
for name in ['binary_before','binary_collection']:(E/name).symlink_to(D/name,target_is_directory=True)
s=(D/'driver.py').read_text().replace("R=D.parents[2]","R=next(p for p in D.parents if (p/'sim/Sts2Sim.csproj').exists())")
s=s.replace("'--ci-source-sha',sha(D/'source_manifest.json')", "'--ci-source-sha',M['reference_compilation_source_manifest_sha256'] if old else sha(D/'source_manifest.json')")
s=s.replace("if s['exit_code']!=0 or s['timed_out'] or not s['has_terminal']:stop_reason='process_failure'", "if s['exit_code']!=0 or s['timed_out'] or not s['has_terminal']:stop_reason='process_failure'\n    else:\n     term=json.loads((Path(s['output'])/'terminal.label.json').read_text())\n     if term['error'] is not None or term['stalemate'] or term['noop'] or (j['kind']!='probe' and not term['label_mask']):stop_reason='engine_error_or_censored_branch'")
(E/'driver.py').write_text(s)
s=(D/'summarize.py').read_text().replace('R=D.parents[2]','R=next(p for p in D.parents if (p/\'sim/Sts2Sim.csproj\').exists())');s=s.replace("len(rootrows)==8","len(rootrows)==M['planned_worlds']").replace('planned_worlds=8','planned_worlds=M[\'planned_worlds\']').replace('reached_roots=8-len(unreached)','reached_roots=M[\'planned_worlds\']-len(unreached)').replace('wall/(8-len(unreached)) if len(unreached)<8','wall/(M[\'planned_worlds\']-len(unreached)) if len(unreached)<M[\'planned_worlds\']')
# Complete-world prefix accounting does not select only fast-finishing labels at a budget stop.
needle="write('summary.json',summary);";extra="""prefix=[]
for rr in rootrows:
 if rr.get('status')=='target_not_reached' or (rr.get('complete_common_world') and rr.get('old_greedy_reference_matches')):prefix.append(rr['run_id'])
 else:break
summary['predetermined_accounted_world_prefix']=prefix
summary['prefix_world_count']=len(prefix)
summary['incomplete_or_failed_world_ids']=[rr['run_id'] for rr in rootrows if rr['run_id'] not in prefix and not(rr.get('status')=='target_not_reached' or (rr.get('complete_common_world') and rr.get('old_greedy_reference_matches')))]
""";assert needle in s;s=s.replace(needle,extra+needle);(E/'summarize.py').write_text(s)
(E/'run.sh').write_text('''#!/bin/bash
set -uo pipefail
cd /home/shi/project/sts2ai
ulimit -c 0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 eval/stratsearch/critic_paired/expansion64/driver.py
exitcode=$?
if [ -f eval/stratsearch/critic_paired/expansion64/summary.json ]; then python3 eval/stratsearch/critic_paired/expansion64/report.py > eval/stratsearch/critic_paired/expansion64/report.log 2>&1; fi
printf 'driver_exit=%s hkt=%s\\n' "$exitcode" "$(date -Iseconds)" > eval/stratsearch/critic_paired/expansion64/DRIVER_DONE
echo end
''')
(E/'PLAN.md').write_text(f'''# 新64独立world的离线全合法选牌分支标签\n\n冻结于{start.isoformat()} HKT。Pilot8独立world中6到root，2/6有终局分歧，24有效分支，177/177检查通过，故进行一次固定64新world有界采集。不是按新批胜负挑seed；全部64 seed/key/K已冻结。48train16validation按3:1交错，原confirm8不动，pilot不混成独立验证。\n\nK~Uniform1..12独立于游戏seed/RNG；最多一个root/完整world，未到K保留不替换。所有合法候选含Skip逐一真实执行后greedy到终局，兄弟同split。无fork/无未来重采样，无在线分支结果选择。公开输入与private RNG/未来标签隔离，原策略/权重冻结，多房间search继续禁用。\n\n最多2CPU父进程，每过程120秒+3秒清理。硬截止{hard.isoformat()} HKT，{stop.isoformat()}停止新任务，总90分钟不重置；process/engine错误或非预期censor停止加任务并保存partial。完成前缀与缺失均报告，不挑快完成样本。\n\n原小试wall {S['collection_wall_seconds']:.2f}秒×8，点估计{S['collection_wall_seconds']/60*8:.1f}分钟，规划45–80分钟，非保证。结束自动summary/DONE/README/DRIVER_DONE。不重试、不加批、不训练/部署/性能试验。有效样本数按独立world/root，不按兄弟branch数量夸大。\n\nprovenance：使用小试同一label-only DLL {S['collection_dll_sha256']}，原DLL参考的ci-source-sha参数已纠正为原编译源码manifest摘要；小试历史错误元数据与erratum留存，不改原数据。\n''')
write('scripts_manifest.json',{p.name:sha(p) for p in E.iterdir() if p.is_file()});print(json.dumps(dict(frozen_hkt=start.isoformat(),worlds=64,splits='48train16val',hard_deadline=hard.isoformat(),stop_new=stop.isoformat(),estimated_minutes=M['estimated_minutes_from_pilot'],manifest_sha256=sha(E/'manifest.json')),indent=2))
