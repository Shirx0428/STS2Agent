from pathlib import Path
import os,json,sys,hashlib,datetime,time,subprocess,shutil,traceback
D=Path(__file__).resolve().parent;R=D.parents[2];C=json.loads((D/'config.json').read_text());DM=json.loads((D/'data_manifest.json').read_text());END=datetime.datetime.fromisoformat(C['absolute_deadline_hkt']).timestamp();ENV=os.environ.copy();ENV.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',DOTNET_ROOT='/home/shi/.dotnet',DOTNET_PROCESSOR_COUNT='1',DOTNET_EnableWriteXorExecute='0',DOTNET_TieredCompilation='0')
for k in ['COMPlus_JitNoInline','DOTNET_JitNoInline','COMPlus_JitMinOpts','DOTNET_JitMinOpts']:ENV.pop(k,None)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(D/n).write_text(json.dumps(x,indent=2))
now=lambda:datetime.datetime.now().astimezone().isoformat()
def run(name,cmd,limit,expect=0):
 left=END-time.time();assert left>1,'absolute deadline'
 with (D/(name+'.log')).open('w') as log:r=subprocess.run(cmd,cwd=R,env=ENV,stdout=log,stderr=subprocess.STDOUT,timeout=min(limit,left))
 if expect==0:assert r.returncode==0,(name,r.returncode)
 else:assert r.returncode!=0,(name,'negative canary accepted')
 return r.returncode
assert not(D/'RUNNING.json').exists(),'duplicate stage refused';write('RUNNING.json',dict(pid=os.getpid(),started_hkt=now(),absolute_deadline_hkt=C['absolute_deadline_hkt'],automatic_training='one frozen readout only',new_game_runs=0))
try:
 assert sha(D/'config.json')==(D/'config.sha256').read_text();assert sha(D/'data_manifest.json')==(D/'data_manifest.sha256').read_text()
 model=R/'weights/ironclad.bin';assert sha(model)==DM['model_sha256'];exe=D/'extractor_bin/FeatureExport.dll';binary=json.loads((D/'extractor_binary_manifest.json').read_text());assert all(sha(D/'extractor_bin'/p)==h for p,h in binary.items())
 args=['/home/shi/.dotnet/dotnet',str(exe),str(model)]
 run('feature_export',args+[str(D/'public_inputs_manifest.json'),str(D/'frozen_features.jsonl')],150)
 run('feature_replay',args+[str(D/'public_inputs_manifest.json'),str(D/'frozen_features.replay.jsonl')],150)
 assert sha(D/'frozen_features.jsonl')==sha(D/'frozen_features.replay.jsonl'),'full inference replay mismatch'
 public=D/'canaries/public_only';public.mkdir(parents=True);first=Path(DM['records'][0]['root_path'])
 for n in ['features.jsonl','candidates.public.json','action.public.json']:shutil.copy2(first/n,public/n)
 write('canary_public_manifest.json',[str(public)]);run('public_only_inference',args+[str(D/'canary_public_manifest.json'),str(D/'canary_public.jsonl')],25)
 orig=json.loads((D/'frozen_features.jsonl').read_text().splitlines()[0]);pub=json.loads((D/'canary_public.jsonl').read_text());keys=['all_action_latents_f32_le_b64','state_pwin','logits','probs','observation_fnv'];assert all(orig[k]==pub[k] for k in keys)
 rejected={}
 for name,file,key in [('future_input','features.jsonl','future_win'),('seed_input','candidates.public.json','game_seed'),('outcome_input','action.public.json','terminal_floor')]:
  target=D/'canaries'/name;shutil.copytree(public,target);x=json.loads((target/file).read_text());x[key]='FORBIDDEN';(target/file).write_text(json.dumps(x));write(name+'_manifest.json',[str(target)]);code=run(name,args+[str(D/(name+'_manifest.json')),str(D/(name+'.jsonl'))],25,expect=1);rejected[name]=dict(exit_code=code,unexpected_columns='unexpected public input columns' in (D/(name+'.log')).read_text());assert rejected[name]['unexpected_columns']
 write('feature_tests.json',dict(hkt=now(),exact_full_replay=True,public_only_three_files_equal=True,unknown_future_columns_rejected=rejected,frozen_features_sha256=sha(D/'frozen_features.jsonl'),extractor_sha256=sha(exe),official_model_sha256=sha(model)))
 run('train',[sys.executable,str(D/'train.py')],180)
 assert all(sha(R/p)==h for p,h in DM['files'].items()),'source data changed';assert sha(model)==DM['model_sha256'];assert all(sha(D/'extractor_bin'/p)==h for p,h in binary.items());write('integrity.final.json',dict(hkt=now(),source_files_unchanged=len(DM['files']),official_model_unchanged=True,extractor_binary_unchanged=True,new_game_runs=0,confirm_used=0))
 write('DONE',dict(status='COMPLETE',finished_hkt=now(),deployment=False,new_game_runs=0,confirm_used=0))
except Exception as e:
 write('FAILED.json',dict(hkt=now(),error=repr(e),traceback=traceback.format_exc()));write('DONE',dict(status='FAILED',hkt=now(),error=repr(e)));raise
