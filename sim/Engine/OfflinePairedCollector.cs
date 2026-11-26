using System.Diagnostics;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using MegaCrit.Sts2.Core.Combat;
using Sts2Ai.Shared.Decisions;
using Sts2Ai.Shared.Encoding;
using Sts2Ai.Shared.Inference;
namespace Sts2Sim.Engine;
public static class OfflinePairedCollector {
 static void WritePrivateRng(string name,RunDriver driver,string output) {
  object Snapshot()=>new{run=driver.State.Rng.ToSerializable(),player=driver.Player.PlayerRng.ToSerializable()};
  string a=JsonSerializer.Serialize(Snapshot()),b=JsonSerializer.Serialize(Snapshot());if(a!=b)throw new Exception("RNG serialization is not read-stable");File.WriteAllText(Path.Combine(output,name),a);
 }
 static string Sha(string p)=>Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(p))).ToLowerInvariant();
 static string TextSha(string s)=>Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(s))).ToLowerInvariant();
 static int Best(float[] p){int a=0;for(int i=1;i<p.Length;i++)if(p[i]>p[a])a=i;return a;}
 static bool IsTrueSkip(string label)=>label.Equals("skip",StringComparison.OrdinalIgnoreCase)||label.Equals("alt Skip",StringComparison.OrdinalIgnoreCase);
 static string Pack(float[] x,int start,int n)=>Convert.ToBase64String(System.Runtime.InteropServices.MemoryMarshal.AsBytes(x.AsSpan(start,n)));
 public static void Run(Func<string,string,string> arg,PumpContext pump,Vocab vocab,Action<string> print){
  if(arg("--offline-labels-only","0")!="1")throw new ArgumentException("Offline label-only mode must be explicit; never use outcomes for online selection");
  int forcedAction=int.Parse(arg("--paired-action","-1"));string expectedRoot=arg("--paired-expected-root","");
  string output=arg("--ci-out",""),id=arg("--ci-id",""),seed=arg("--ci-seed",""),key=arg("--ci-key",""),split=arg("--ci-split","contract_only");
  if(output.Length==0||id.Length==0||seed.Length==0)throw new ArgumentException("explicit output,id,seed required");
  if(Directory.Exists(output)&&Directory.EnumerateFileSystemEntries(output).Any())throw new IOException("refuse any existing output data");Directory.CreateDirectory(output);
  bool enabled=arg("--ci-enabled","1")=="1",stopRoot=arg("--ci-stop-after-root","0")=="1";int maxSteps=int.Parse(arg("--ci-max-steps","0"));int kMax=int.Parse(arg("--ci-k-max","3"));if(kMax<1||kMax>64)throw new ArgumentException("kMax1..64");
  var kd=InterventionDraw.Sample(key,"node-k",kMax);int k=kd.value+1;
  if(k!=int.Parse(arg("--ci-expected-k",k.ToString())))throw new Exception("prefrozen K mismatch");
  if(!IsTrueSkip("alt Skip")||!IsTrueSkip("alt SKIP")||!IsTrueSkip("skip")||IsTrueSkip("alt Reroll"))throw new Exception("public skip recognition canary");
  if(!InterventionDraw.RejectionCanary())throw new Exception("RNG rejection canary");
  string model=arg("--model","weights/ironclad.bin"),modelSha=Sha(model),dll=Assembly.GetExecutingAssembly().Location,dllSha=Sha(dll);PolicyNet.Sequential=true;var net=new PolicyNet(model);StateEncoder.EncodeAllies|=net.EncodeAllies;
  var driver=new RunDriver(pump,vocab);var clock=Stopwatch.StartNew();using var trace=new StreamWriter(Path.Combine(output,"events.jsonl"));using var feature=new StreamWriter(Path.Combine(output,"features.jsonl"));
  int eligible=0,cardCallbacks=0,interventions=0,changed=0,stepsAfter=0,roundtrips=0,eventIndex=0;bool capped=false;string? rootObs=null,rootCandidate=null;int? rootAction=null,rootGreedy=null,rootM=null;var rejects=new Dictionary<string,int>();
  File.WriteAllText(Path.Combine(output,"RUNNING"),JsonSerializer.Serialize(new{pid=Environment.ProcessId,started_hkt=DateTimeOffset.Now,id,seed,split,k,k_max=kMax,k_draw=kd,enabled,model_sha256=modelSha,dll_sha256=dllSha,dll_path=dll,source_manifest_sha256=arg("--ci-source-sha","")}));
  driver.Policy=(d,enc)=>{
   ulong before=enc.B.Hash();var y=net.Forward(enc.B);int greedy=Best(y.Probs),action=greedy;bool atRoot=false,wasPost=interventions>0,isEligible=false;string? reason=null;int? ordinal=null;object? candidateData=null;
   if(maxSteps>0&&driver.Steps>=maxSteps){capped=true;driver.AbortRequested=true;}
   if(d.Type==DecisionType.CardReward){
    cardCallbacks++;bool hasSkip=d.Actions.Any(a=>IsTrueSkip(a.Label)),hasCard=d.Actions.Any(a=>a.Type==ActionType.SelectCard);
    var sigs=Enumerable.Range(0,enc.B.NumActions).Select(i=>string.Join(',',enc.B.ActCat.Skip(i*ObsSpec.NActCat).Take(ObsSpec.NActCat))+"|"+string.Join(',',enc.B.ActRef.Skip(i*2).Take(2))+"|"+Pack(enc.B.ActNum,i*ObsSpec.FAct,ObsSpec.FAct)+"|"+d.Actions[i].Label).ToArray();
    reason=CombatManager.Instance.IsInProgress?"combat":enc.B.NumActions!=d.Actions.Count?"action_clipping":!hasSkip?"no_true_skip":!hasCard?"no_card":d.Actions.Count<2?"too_few":sigs.Distinct().Count()!=sigs.Length?"ambiguous_duplicate_public_action":null;
    isEligible=reason==null;if(isEligible){eligible++;ordinal=eligible;}else{rejects[reason!]=rejects.GetValueOrDefault(reason!)+1;}
    if(enabled&&!wasPost&&isEligible&&eligible==k&&!capped){
     atRoot=true;var record=PublicCriticRecord.Capture(id+"_Q",enc.B);string json=JsonSerializer.Serialize(record);var stable=PublicCriticRecord.Capture("",enc.B);rootObs=TextSha(JsonSerializer.Serialize(stable));int m=d.Actions.Count;var draw=InterventionDraw.Sample(key,"action",m);action=forcedAction<0?greedy:forcedAction;if(action<0||action>=m)throw new Exception("forced action outside legal candidate set");if(expectedRoot.Length>0&&rootObs!=expectedRoot)throw new Exception("pre-action public root mismatch");WritePrivateRng("rng.before.private.json",driver,output);rootAction=action;rootGreedy=greedy;rootM=m;rootCandidate=TextSha(rootObs+"|"+action);interventions++;if(action!=greedy)changed++;
     var copy=JsonSerializer.Deserialize<PublicCriticRecord>(json)!;var replay=net.Forward(copy.NumTokens,copy.TokCat,copy.TokenNumbers(),copy.NumActions,copy.ActCat,copy.ActRef,copy.ActionNumbers());if(copy.Hash()!=before||replay.PWin!=y.PWin||!replay.Probs.SequenceEqual(y.Probs))throw new Exception("public feature roundtrip mismatch");roundtrips++;
     feature.WriteLine(json);feature.Flush();
     var candidates=Enumerable.Range(0,m).Select(i=>new{candidate_id=TextSha(rootObs+"|"+i),source_action_index=i,label=d.Actions[i].Label,kind=IsTrueSkip(d.Actions[i].Label)?"true_skip":d.Actions[i].Type==ActionType.SelectCard?"card":"other_alternative",act_cat=enc.B.ActCat.Skip(i*ObsSpec.NActCat).Take(ObsSpec.NActCat).ToArray(),act_ref=enc.B.ActRef.Skip(i*2).Take(2).ToArray(),act_num_f32_le_b64=Pack(enc.B.ActNum,i*ObsSpec.FAct,ObsSpec.FAct),public_signature_sha256=TextSha(sigs[i]),behavior_probability=(double?)null,probability_numerator=(int?)null,probability_denominator=(int?)null}).ToArray();
     File.WriteAllText(Path.Combine(output,"candidates.public.json"),JsonSerializer.Serialize(new{schema="card-candidates-public-v1",row_id=record.RowId,public_observation_sha256=rootObs,candidates=candidates.Select(c=>new{c.candidate_id,c.source_action_index,c.label,c.kind,c.act_cat,c.act_ref,c.act_num_f32_le_b64,c.public_signature_sha256}).ToArray()}));
     File.WriteAllText(Path.Combine(output,"action.public.json"),JsonSerializer.Serialize(new{row_id=record.RowId,chosen_action_index=action,chosen_candidate_id=rootCandidate}));
     candidateData=new{schema="offline-paired-root-v1",offline_label_only=true,assignment="deterministic exhaustive candidate replay; no behavioral propensity",forced_action=forcedAction,row_id=record.RowId,public_observation_sha256=rootObs,observation_fnv=before.ToString(),candidate_count=m,candidates,chosen_action=action,chosen_candidate_id=rootCandidate,greedy_action=greedy,action_draw=draw,node_k_draw=kd,eligible_ordinal=eligible,trigger_design_marginal_numerator=1,trigger_design_marginal_denominator=kMax,trigger_design_hazard_numerator=1,trigger_design_hazard_denominator=kMax+1-eligible,trigger_given_stored_k=1,joint_design_node_action_numerator=(int?)null,joint_design_node_action_denominator=(int?)null,source="offline_label_normal_CardReward_callback_before_action",original_pwin_NOT_LABEL=y.PWin,original_softmax_NOT_PROPENSITY=y.Probs};
     File.WriteAllText(Path.Combine(output,"root.behavior.json"),JsonSerializer.Serialize(candidateData));
     if(stopRoot){capped=true;driver.AbortRequested=true;}
    }
   }
   if(wasPost)stepsAfter++;
   trace.WriteLine(JsonSerializer.Serialize(new{event_index=eventIndex++,decision_type=d.Type.ToString(),combat_in_progress=CombatManager.Instance.IsInProgress,step=driver.Steps,floor=driver.State.TotalFloor,observation_fnv=before.ToString(),greedy_action=greedy,chosen_action=action,phase=atRoot?"intervention":wasPost?"post":"pre",behavior_probability=atRoot?(double?)null:1.0,cardreward_callback_count=cardCallbacks,eligible_count=eligible,is_eligible=isEligible,ineligible_reason=reason,eligible_ordinal=ordinal,trigger_design_hazard_numerator=isEligible&&!wasPost&&eligible<=kMax?1:0,trigger_design_hazard_denominator=isEligible&&!wasPost&&eligible<=kMax?kMax+1-eligible:1,trigger_given_stored_k=atRoot?1:0}));
   if(before!=enc.B.Hash())throw new Exception("collector changed original public observation");return action;
  };
  driver.StartRun(RunDriver.CharacterIndex("Ironclad"),10,seed);driver.PlayToEnd();trace.Flush();feature.Flush();WritePrivateRng("rng.after.private.json",driver,output);var l=CriticDataCollector.Classify(driver.Won,driver.Player.Creature.IsDead,driver.Over,driver.Stalemate,driver.NoOpLoop,capped,driver.Error);
  var terminal=new{schema="offline-paired-branch-label-v1",offline_label_only=true,forced_action=forcedAction,run_id=id,seed,actual_canonical_seed=driver.SeedString,split,enabled,k,k_max=kMax,status=l.status,y_win=l.win,label_mask=l.terminal,won_fact=driver.Won,dead_fact=driver.Player.Creature.IsDead,over_fact=driver.Over,terminal_room_is_victory=driver.State.CurrentRoom?.IsVictoryRoom,observed_floor=driver.State.TotalFloor,y_final_floor=l.terminal?(int?)driver.State.TotalFloor:null,final_hp=l.terminal?(decimal?)driver.Player.Creature.CurrentHp:null,error=driver.Error,stalemate=driver.Stalemate,noop=driver.NoOpLoop,capped,interventions,changed,eligible_cardreward_callbacks=eligible,total_cardreward_callbacks=cardCallbacks,unintervened_reason=interventions==0?(enabled?"target_eligible_node_not_reached":"intervention_disabled"):null,rejected=rejects,root_observation_sha256=rootObs,chosen_candidate_id=rootCandidate,chosen_action=rootAction,greedy_action_at_root=rootGreedy,candidate_count=rootM,q_target_kind=interventions==1?"Q_after_chosen_action_then_frozen_greedy":null,q_y_win=interventions==1&&l.terminal?l.win:null,q_label_mask=interventions==1&&l.terminal,nonroot_q_labels=0,continuation_policy="frozen official argmax greedy",post_intervention_policy_callbacks=stepsAfter,steps=driver.Steps,policy_callbacks=eventIndex,serialization_forward_checks=roundtrips,elapsed_seconds=clock.Elapsed.TotalSeconds,model_sha256=modelSha,dll_sha256=dllSha,source_manifest_sha256=arg("--ci-source-sha",""),events_sha256=Sha(Path.Combine(output,"events.jsonl")),features_sha256=Sha(Path.Combine(output,"features.jsonl"))};
  File.WriteAllText(Path.Combine(output,"terminal.label.json"),JsonSerializer.Serialize(terminal));File.WriteAllText(Path.Combine(output,"DONE"),JsonSerializer.Serialize(new{status="COLLECTION_DONE",interventions,label_status=l.status,elapsed_seconds=clock.Elapsed.TotalSeconds}));print(JsonSerializer.Serialize(terminal));driver.EndRun();
 }
}
