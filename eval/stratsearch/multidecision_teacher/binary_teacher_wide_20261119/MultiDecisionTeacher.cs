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
// Privileged labels only. No integration with ordinary play, worker, or strategic search.
public static class MultiDecisionTeacher {
 static string H(string s)=>Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(s))).ToLowerInvariant();
 static string FileH(string p)=>Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(p))).ToLowerInvariant();
 static bool Skip(string s)=>s.Equals("skip",StringComparison.OrdinalIgnoreCase)||s.Equals("alt Skip",StringComparison.OrdinalIgnoreCase);
 static int Best(float[] p){int j=0;for(int i=1;i<p.Length;i++)if(p[i]>p[j])j=i;return j;}
 static string Pack(float[] a,int start,int n)=>Convert.ToBase64String(System.Runtime.InteropServices.MemoryMarshal.AsBytes(a.AsSpan(start,n)));
 public readonly record struct PrefixItem(int Ordinal,int Action);
 public static List<PrefixItem> ParsePrefix(string spec){
  if(string.IsNullOrWhiteSpace(spec))throw new ArgumentException("teacher-prefix must be a non-empty ordinal:action list");
  var items=new List<PrefixItem>();
  foreach(var raw in spec.Split(',')){
   var p=raw.Trim();int c=p.IndexOf(':');
   if(c<=0||c!=p.LastIndexOf(':'))throw new ArgumentException("teacher-prefix entries must be ordinal:action");
   if(!int.TryParse(p[..c],out int ord)||!int.TryParse(p[(c+1)..],out int act))throw new ArgumentException("teacher-prefix entries must be integer ordinal:action");
   if(ord<1||(items.Count>0&&ord<=items[items.Count-1].Ordinal))throw new ArgumentException("teacher-prefix ordinals must be strictly increasing and >=1");
   items.Add(new PrefixItem(ord,act));
  }
  if(items.Count==0)throw new ArgumentException("teacher-prefix must be a non-empty ordinal:action list");
  return items;
 }
 public static void Run(Func<string,string,string> arg,PumpContext pump,Vocab vocab,Action<string> print){
  if(arg("--offline-teacher-only","0")!="1")throw new ArgumentException("offline privileged LABEL-only opt-in required");
  string seed=arg("--teacher-seed",""),output=arg("--teacher-out",""),model=arg("--model","weights/ironclad.bin"),prefixSpec=arg("--teacher-prefix","");
  string decisionsSpec=arg("--teacher-decisions","CardReward,Shop,Rest,Event,Map,Treasure,RelicSelect,BundleSelect,CardSelect");var teacherDecisions=new HashSet<DecisionType>(decisionsSpec.Split(',',System.StringSplitOptions.RemoveEmptyEntries|System.StringSplitOptions.TrimEntries).Select(s=>(DecisionType)System.Enum.Parse(typeof(DecisionType),s,true)));  if(teacherDecisions.Contains(DecisionType.Combat)||teacherDecisions.Contains(DecisionType.None))throw new ArgumentException("--teacher-decisions may never include Combat or None");
  List<PrefixItem> prefixItems=null;int k1,k2,a1,a2,stop;
  if(prefixSpec.Length==0){
   k1=int.Parse(arg("--teacher-k1","2"));k2=int.Parse(arg("--teacher-k2","8"));a1=int.Parse(arg("--teacher-a1","-1"));a2=int.Parse(arg("--teacher-a2","-1"));stop=int.Parse(arg("--teacher-stop","0"));
   if(seed.Length==0||output.Length==0||k1<1||k2<=k1||stop<0||stop>2)throw new ArgumentException("explicit seed/output and ordered public node ordinals required");
  }else{
   if(seed.Length==0||output.Length==0)throw new ArgumentException("explicit seed/output required");
   prefixItems=ParsePrefix(prefixSpec);k1=0;k2=0;a1=-1;a2=-1;stop=0;
   string k1s=arg("--teacher-k1",""),k2s=arg("--teacher-k2",""),a1s=arg("--teacher-a1",""),a2s=arg("--teacher-a2",""),stops=arg("--teacher-stop","");
   if(k1s.Length!=0||k2s.Length!=0||a1s.Length!=0||a2s.Length!=0){
    if(k1s.Length==0||k2s.Length==0||a1s.Length==0||a2s.Length==0)throw new ArgumentException("two-slot flags must all be explicit when combined with --teacher-prefix");
    k1=int.Parse(k1s);k2=int.Parse(k2s);a1=int.Parse(a1s);a2=int.Parse(a2s);
    if(k1<1||k2<=k1)throw new ArgumentException("explicit seed/output and ordered public node ordinals required");
    var by=new Dictionary<int,int>();foreach(var item in prefixItems)by[item.Ordinal]=item.Action;
    if(!by.ContainsKey(k1)||!by.ContainsKey(k2)||by[k1]!=a1||by[k2]!=a2)throw new ArgumentException("teacher-prefix disagrees with explicit two-slot k1/k2/a1/a2");
   }
   if(stops.Length!=0){stop=int.Parse(stops);if(stop<0||stop>prefixItems.Count)throw new ArgumentException("teacher-stop in prefix mode must be 0 or a prefix node index");}
  }
  if(Directory.Exists(output)&&Directory.EnumerateFileSystemEntries(output).Any())throw new IOException("refuse existing output");Directory.CreateDirectory(output);string pub=Path.Combine(output,"PUBLIC"),priv=Path.Combine(output,"PRIVATE_LABELS");Directory.CreateDirectory(pub);Directory.CreateDirectory(priv);
  PolicyNet.Sequential=true;var net=new PolicyNet(model);StateEncoder.EncodeAllies|=net.EncodeAllies;var driver=new RunDriver(pump,vocab);var sw=Stopwatch.StartNew();using var events=new StreamWriter(Path.Combine(priv,"events.jsonl"));using var features=new StreamWriter(Path.Combine(pub,"strategic_observations.jsonl"));var prefix=new StringBuilder();int eligible=0,callbacks=0,changed=0,visited=0;bool capped=false;
  if(prefixItems==null)File.WriteAllText(Path.Combine(priv,"RUNNING.json"),JsonSerializer.Serialize(new{pid=Environment.ProcessId,seed,k1,k2,a1,a2,stop,model_sha256=FileH(model),dll_sha256=FileH(Assembly.GetExecutingAssembly().Location),started=DateTimeOffset.Now}));
  else File.WriteAllText(Path.Combine(priv,"RUNNING.json"),JsonSerializer.Serialize(new{pid=Environment.ProcessId,seed,teacher_decisions=decisionsSpec,prefix=prefixSpec,prefix_length=prefixItems.Count,k1,k2,a1,a2,stop,model_sha256=FileH(model),dll_sha256=FileH(Assembly.GetExecutingAssembly().Location),started=DateTimeOffset.Now}));
  driver.Policy=(d,enc)=>{
   ulong before=enc.B.Hash();var y=net.Forward(enc.B);int greedy=Best(y.Probs),chosen=greedy,node=0;
   if(driver.Steps>=2000){capped=true;driver.AbortRequested=true;}
   bool typeEligible=teacherDecisions.Contains(d.Type);bool rewardShape=d.Type!=DecisionType.CardReward||(d.Actions.Any(a=>Skip(a.Label))&&d.Actions.Any(a=>a.Type==ActionType.SelectCard));bool legal=typeEligible&&rewardShape&&!CombatManager.Instance.IsInProgress&&enc.B.NumActions==d.Actions.Count&&d.Actions.Count>=2&&d.Actions.Count<=16;
   if(legal){eligible++;if(prefixItems!=null){node=0;for(int n=0;n<prefixItems.Count;n++)if(eligible==prefixItems[n].Ordinal){node=n+1;break;}}else node=eligible==k1?1:eligible==k2?2:0;}
   if(node!=0){
    visited++;string row="node_"+node;var record=PublicCriticRecord.Capture(row,enc.B);var stable=PublicCriticRecord.Capture("",enc.B);string root=H(JsonSerializer.Serialize(stable));string expected=arg("--expected-node"+node,"");if(expected.Length>0&&expected!=root)throw new Exception("public node replay mismatch");
    var sigs=Enumerable.Range(0,d.Actions.Count).Select(i=>H(d.Actions[i].Label+"|"+string.Join(',',enc.B.ActCat.Skip(i*ObsSpec.NActCat).Take(ObsSpec.NActCat))+"|"+string.Join(',',enc.B.ActRef.Skip(i*2).Take(2))+"|"+Pack(enc.B.ActNum,i*ObsSpec.FAct,ObsSpec.FAct))).ToArray();
    var reps=Enumerable.Range(0,d.Actions.Count).GroupBy(i=>sigs[i]).Select(g=>g.Contains(greedy)?greedy:g.Min()).ToArray();var selected=new List<int>();void Add(int i){if(i>=0&&!selected.Contains(i))selected.Add(i);}Add(greedy);Add(Array.FindIndex(d.Actions.Select(a=>Skip(a.Label)).ToArray(),x=>x));foreach(int i in reps.OrderByDescending(i=>y.Probs[i]).ThenBy(i=>i)){if(selected.Count>=4)break;Add(i);}selected=selected.Take(4).ToList();
    int forced=prefixItems!=null?prefixItems[node-1].Action:(node==1?a1:a2);chosen=forced<0?greedy:forced;if(chosen<0||chosen>=d.Actions.Count)throw new Exception("forced action not legal");if(chosen!=greedy)changed++;
    File.WriteAllText(Path.Combine(pub,$"node{node}.observation.json"),JsonSerializer.Serialize(record));
    var candidates=Enumerable.Range(0,d.Actions.Count).Select(i=>new{index=i,candidate_id=H(root+"|"+sigs[i]),public_signature=sigs[i],label=d.Actions[i].Label,kind=Skip(d.Actions[i].Label)?"true_skip":d.Actions[i].Type==ActionType.SelectCard?"card":d.Actions[i].Type.ToString(),prior_probability=y.Probs[i],is_greedy=i==greedy,selected_width=selected.Contains(i)}).ToArray();
    File.WriteAllText(Path.Combine(pub,$"node{node}.candidates.json"),JsonSerializer.Serialize(new{schema="teacher-public-candidates-v1",public_observation_sha256=root,eligible_ordinal=eligible,floor=driver.State.TotalFloor,act=driver.State.CurrentActIndex,greedy_action=greedy,selected_indices=selected,full_action_count=d.Actions.Count,public_equivalence_representatives=reps.Length,width_cap=4,candidates}));
    File.WriteAllText(Path.Combine(priv,$"node{node}.assignment.json"),JsonSerializer.Serialize(new{node,chosen,greedy,forced,eligible,prefix_before_sha256=H(prefix.ToString()),public_observation_sha256=root,observation_fnv=before.ToString()}));
    var copy=JsonSerializer.Deserialize<PublicCriticRecord>(JsonSerializer.Serialize(record))!;var replay=net.Forward(copy.NumTokens,copy.TokCat,copy.TokenNumbers(),copy.NumActions,copy.ActCat,copy.ActRef,copy.ActionNumbers());if(copy.Hash()!=before||replay.PWin!=y.PWin||!replay.Probs.SequenceEqual(y.Probs))throw new Exception("public feature serialization mismatch");
    if(stop==node){capped=true;driver.AbortRequested=true;}
   }
   if(d.Type==DecisionType.CardReward||d.Type==DecisionType.Rest||d.Type==DecisionType.Shop||d.Type==DecisionType.CardSelect&&!CombatManager.Instance.IsInProgress)features.WriteLine(JsonSerializer.Serialize(PublicCriticRecord.Capture("s"+callbacks,enc.B)));
   events.WriteLine(JsonSerializer.Serialize(new{index=callbacks++,type=d.Type.ToString(),floor=driver.State.TotalFloor,act=driver.State.CurrentActIndex,public_hash=before.ToString(),greedy,chosen,node,eligible}));prefix.Append((int)d.Type).Append('|').Append(before).Append('|').Append(chosen).Append(';');
   if(enc.B.Hash()!=before)throw new Exception("teacher changed public state");return chosen;
  };
  driver.StartRun(RunDriver.CharacterIndex("Ironclad"),10,seed);driver.PlayToEnd();events.Flush();features.Flush();var l=CriticDataCollector.Classify(driver.Won,driver.Player.Creature.IsDead,driver.Over,driver.Stalemate,driver.NoOpLoop,capped,driver.Error);
  object result=prefixItems==null
   ?(object)new{schema="privileged-two-card-node-LABEL-only-v1",teacher_decisions=decisionsSpec,seed,actual_canonical_seed=driver.SeedString,k1,k2,a1,a2,stop,visited,eligible,changed,status=l.status,valid_terminal=l.terminal,y_win=l.terminal?l.win:null,won_fact=driver.Won,dead_fact=driver.Player.Creature.IsDead,floor=driver.State.TotalFloor,act=driver.State.CurrentActIndex,steps=driver.Steps,error=driver.Error,capped,seconds=sw.Elapsed.TotalSeconds,policy="official frozen greedy except at up to two prespecified CardReward ordinals; offline forced actions only",no_online_teacher=true}
   :new{schema="privileged-prefix-card-node-LABEL-only-v1",teacher_decisions=decisionsSpec,seed,actual_canonical_seed=driver.SeedString,prefix=prefixSpec,prefix_length=prefixItems.Count,k1,k2,a1,a2,stop,visited,eligible,changed,status=l.status,valid_terminal=l.terminal,y_win=l.terminal?l.win:null,won_fact=driver.Won,dead_fact=driver.Player.Creature.IsDead,floor=driver.State.TotalFloor,act=driver.State.CurrentActIndex,steps=driver.Steps,error=driver.Error,capped,seconds=sw.Elapsed.TotalSeconds,policy="official frozen greedy except forced prefix at specified eligible out-of-combat decision ordinals; offline forced actions only",no_online_teacher=true};
  File.WriteAllText(Path.Combine(priv,"terminal.json"),JsonSerializer.Serialize(result));File.WriteAllText(Path.Combine(output,"DONE"),"COMPLETE");print(JsonSerializer.Serialize(result));driver.EndRun();
 }
}
