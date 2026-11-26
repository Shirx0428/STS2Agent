using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using MegaCrit.Sts2.Core.Combat;
using Sts2Ai.Shared.Decisions;
using Sts2Ai.Shared.Encoding;
using Sts2Ai.Shared.Inference;
namespace Sts2Sim.Engine;
// Privileged offline labeler / oracle. Modes:
//  - dagger (default): the STUDENT policy walks the run; forked children
//    label each student-reached node with expected outcomes over K futures.
//  - oracle (--oracle 1): at every eligible node all candidates are forked
//    IN PARALLEL and the walk commits the best mean_win (tie -> official
//    greedy). This measures the online conversion rate of privilege itself
//    at out-of-combat decisions; combat stays frozen official. Offline
//    diagnostic only; never linked into deployable play.
// Children reseed the downstream future (RNG sets + encounter queues,
// observed public prefix preserved), force one candidate, continue GREEDY
// to terminal. Same fork key pairs candidates within a future.
public static class DaggerForkTeacher {
 [DllImport("libc")]static extern int fork();
 [DllImport("libc")]static extern int waitpid(int pid,out int status,int options);
 [DllImport("libc")]static extern int kill(int pid,int signal);
 [DllImport("libc")]static extern void _exit(int status);
 static string H(string s)=>Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(s))).ToLowerInvariant();
 static string J(object? o)=>JsonSerializer.Serialize(o);
 static string F(object? o)=>FutureSampling.Digest(o);
 static int Best(float[] p){int j=0;for(int i=1;i<p.Length;i++)if(p[i]>p[j])j=i;return j;}
 static bool Skip(string s)=>s.Equals("skip",StringComparison.OrdinalIgnoreCase)||s.Equals("alt Skip",StringComparison.OrdinalIgnoreCase);
 static readonly string[] DefaultDecisions={"CardReward","Shop","Rest","Event","Map","Treasure","RelicSelect","BundleSelect","CardSelect"};

 static (bool ok,bool? won,int? floor,int? steps) ReadChild(string path) {
  if(!File.Exists(path))return (false,null,null,null);
  try {
   using var doc=JsonDocument.Parse(File.ReadAllText(path));
   var r=doc.RootElement;
   if(!r.TryGetProperty("won",out var w))return (false,null,null,null);
   int? fl=r.TryGetProperty("floor",out var f)?f.GetInt32():null;
   int? st=r.TryGetProperty("steps",out var s)?s.GetInt32():null;
   return (true,w.GetBoolean(),fl,st);
  }catch{return (false,null,null,null);}
 }

 public static void Run(Func<string,string,string> arg,PumpContext pump,Vocab vocab,Action<string> print) {
  if(arg("--offline-teacher-only","0")!="1")throw new ArgumentException("offline privileged LABEL-only opt-in required");
  Searcher.EnsureForkSafe();
  string seed=arg("--seed",""),output=arg("--teacher-out","");
  if(seed.Length==0||output.Length==0)throw new ArgumentException("explicit seed/output required");
  if(Directory.Exists(output)&&Directory.EnumerateFileSystemEntries(output).Any())throw new IOException("refuse existing output");
  string model=arg("--model","weights/ironclad.bin"),studentModel=arg("--student-model","");
  int oracle=int.Parse(arg("--oracle","0"));
  if(studentModel.Length==0&&oracle==0)throw new ArgumentException("--student-model required unless --oracle 1");
  var decisions=new HashSet<DecisionType>(arg("--student-decisions",string.Join(',',DefaultDecisions))
      .Split(',',StringSplitOptions.RemoveEmptyEntries|StringSplitOptions.TrimEntries)
      .Select(s=>(DecisionType)Enum.Parse(typeof(DecisionType),s,true)));
  if(decisions.Contains(DecisionType.Combat)||decisions.Contains(DecisionType.None))throw new ArgumentException("student may never route Combat/None");
  int labelNodes=Math.Clamp(int.Parse(arg("--label-nodes",oracle==1?"128":"24")),1,128);
  int futures=Math.Clamp(int.Parse(arg("--futures","2")),1,8);
  int width=Math.Clamp(int.Parse(arg("--max-candidates","4")),2,4);
  int childTimeout=Math.Clamp(int.Parse(arg("--child-timeout","150")),30,600);
  Directory.CreateDirectory(output);
  string pub=Path.Combine(output,"PUBLIC"),priv=Path.Combine(output,"PRIVATE_LABELS");
  Directory.CreateDirectory(pub);Directory.CreateDirectory(priv);
  PolicyNet.Sequential=true;var net=new PolicyNet(model);
  PolicyNet? student=studentModel.Length==0?null:new PolicyNet(studentModel);
  if(student!=null&&student.EncodeAllies!=net.EncodeAllies)throw new ArgumentException("student EncodeAllies mismatch");
  StateEncoder.EncodeAllies|=net.EncodeAllies;
  var driver=new RunDriver(pump,vocab);var sw=Stopwatch.StartNew();
  File.WriteAllText(Path.Combine(priv,"RUNNING.json"),J(new{pid=Environment.ProcessId,seed,oracle,
    model_sha256=Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(model))).ToLowerInvariant(),
    student_model_sha256=studentModel.Length==0?null:Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(studentModel))).ToLowerInvariant(),
    student_decisions=string.Join(',',decisions),label_nodes=labelNodes,futures,started=DateTimeOffset.Now}));
  int eligible=0,labeled=0,callbacks=0;bool capped=false;
  var nodeRows=new List<object>();
  bool isChild=false;int childNode=-1,childAction=-1,childKey=-1;string childPath="";
  driver.Policy=(d,enc)=>{
   if(driver.Steps>=2000){capped=true;driver.AbortRequested=true;}
   bool routed=decisions.Contains(d.Type)&&!CombatManager.Instance.IsInProgress;
   float[] probs=(routed&&student!=null?student:net).Forward(enc.B).Probs;
   int action=Best(probs);
   int studentAction=action;
   int node=0;
   bool legal=routed&&enc.B.NumActions==d.Actions.Count&&d.Actions.Count>=2&&d.Actions.Count<=16;
   if(legal&&!isChild){eligible++;if(labeled<labelNodes)node=++labeled;}
   if(node!=0) {
    int greedy=Best(net.Forward(enc.B).Probs);
    var order=Enumerable.Range(0,d.Actions.Count).OrderByDescending(i=>probs[i]).ThenBy(i=>i).ToArray();
    var sel=new List<int>();void Add(int i){if(i>=0&&i<d.Actions.Count&&!sel.Contains(i))sel.Add(i);}
    Add(action);Add(greedy);Add(Array.FindIndex(d.Actions.Select(a=>Skip(a.Label)).ToArray(),x=>x));
    foreach(var i in order){if(sel.Count>=width)break;Add(i);}
    var chosen=sel.Take(width).ToList();
    string beforeVisible=FutureSampling.Visible(driver,d,vocab),beforeHidden=F(FutureSampling.Hidden(driver));
    var record=PublicCriticRecord.Capture("node_"+node,enc.B);
    File.WriteAllText(Path.Combine(pub,$"node{node}.observation.json"),J(record));
    File.WriteAllText(Path.Combine(pub,$"node{node}.candidates.json"),J(new{schema="dagger-fork-candidates-v1",node,eligible_ordinal=eligible,
      floor=driver.State.TotalFloor,type=d.Type.ToString(),student_action=action,official_greedy=greedy,selected=chosen,full_action_count=d.Actions.Count,
      candidates=Enumerable.Range(0,d.Actions.Count).Select(i=>new{index=i,label=d.Actions[i].Label,type=d.Actions[i].Type.ToString(),
        is_greedy=i==greedy,is_student=i==action,selected=chosen.Contains(i)})}));
    // Spawn ALL children for this node first so they run in parallel.
    var spawned=new List<object[]>();
    foreach(int a in chosen) {
     for(int k=0;k<futures;k++) {
      string keyStr=H(seed+"|"+node+"|"+k);
      string cpath=Path.Combine(priv,$"node{node}_a{a}_k{k}.child.json");
      int pid=fork();if(pid<0)throw new Exception("fork failed");
      if(pid==0) {
       isChild=true;childNode=node;childAction=a;childKey=k;
       Console.SetOut(TextWriter.Null);Console.SetError(TextWriter.Null);
       childPath=cpath;
       try {
        FutureSampling.ResetRunAndPlayers(driver,keyStr);
        var encounters=FutureSampling.EncounterComponents(driver,keyStr);
        string afterVisible=FutureSampling.Visible(driver,d,vocab);
        File.WriteAllText(cpath+".started",J(new{node,k,a,visibleUnchanged=beforeVisible==afterVisible,encounters}));
        return a;
       }catch(Exception ex){File.WriteAllText(cpath,J(new{node,k,a,error=ex.ToString()}));_exit(250);}
      }
      spawned.Add(new object[]{pid,a,k,cpath});
     }
    }
    var outcomes=new List<object>();
    var typed=new List<(int a,double mw,bool valid)>();
    foreach(int a in chosen) {
     var forkRows=new List<object>();int wonCount=0,validFutures=0;
     foreach(var s in spawned) {
      if((int)s[1]!=a)continue;
      var timer=Stopwatch.StartNew();int status=0;bool hung=false;
      while(waitpid((int)s[0],out status,1)==0){
       if(timer.Elapsed.TotalSeconds>childTimeout){kill((int)s[0],9);waitpid((int)s[0],out status,0);hung=true;break;}
       Thread.Sleep(20);}
      var (ok,won,fl,st)=ReadChild((string)s[3]);
      forkRows.Add(new{k=(int)s[2],hung,exit=status,ok,won,floor=fl,steps=st});
     }
     foreach(var fr in forkRows){var p=fr.GetType().GetProperty("won")?.GetValue(fr);if(p is bool b){validFutures++;if(b)wonCount++;}}
     double? mw=validFutures>0?(double?)((double)wonCount/validFutures):null;
     outcomes.Add(new{action=a,futures=forkRows,valid_futures=validFutures,mean_win=mw});
     typed.Add((a,mw??-1,mw!=null));
    }
    bool parentUnchanged=beforeVisible==FutureSampling.Visible(driver,d,vocab)&&beforeHidden==F(FutureSampling.Hidden(driver));
    int committed=action;
    if(oracle==1) {
     committed=typed[0].a;double best=double.MinValue;
     foreach(var t in typed){if(t.valid&&t.mw>best+1e-9){best=t.mw;committed=t.a;}}
     if(best<0)committed=greedy; // no valid future anywhere: keep official greedy
     action=committed;
    }
    var nodeRow=new{node,eligible_ordinal=eligible,type=d.Type.ToString(),floor=driver.State.TotalFloor,student_action=studentAction,official_greedy=greedy,committed=committed,oracle=oracle==1,selected=chosen,parentUnchanged,outcomes};
    File.WriteAllText(Path.Combine(pub,$"node{node}.forks.json"),J(nodeRow));
    nodeRows.Add(nodeRow);
    if(!parentUnchanged)throw new Exception("parent mutated by fork probes at node "+node);
   }
   File.AppendAllText(Path.Combine(priv,"events.jsonl"),J(new{index=callbacks++,type=d.Type.ToString(),floor=driver.State.TotalFloor,eligible,node,routed,action})+"\n");
   if(isChild)return childNode==node?childAction:Best(net.Forward(enc.B).Probs);
   return action;
  };
  driver.StartRun(RunDriver.CharacterIndex("Ironclad"),10,seed);driver.PlayToEnd();
  if(isChild){
   File.WriteAllText(childPath,J(new{node=childNode,k=childKey,a=childAction,won=driver.Won,floor=driver.State.TotalFloor,act=driver.State.CurrentActIndex,steps=driver.Steps,error=driver.Error}));
   _exit(driver.Error==null?0:250);
  }
  var l=CriticDataCollector.Classify(driver.Won,driver.Player.Creature.IsDead,driver.Over,driver.Stalemate,driver.NoOpLoop,capped,driver.Error);
  var result=new{schema="dagger-fork-teacher-v1",seed,actual_canonical_seed=driver.SeedString,oracle,student_model=studentModel,
    student_decisions=string.Join(',',decisions),labeled_nodes=labeled,eligible,futures_per_candidate=futures,
    status=l.status,valid_terminal=l.terminal,y_win=l.terminal?l.win:null,floor=driver.State.TotalFloor,act=driver.State.CurrentActIndex,
    steps=driver.Steps,error=driver.Error,capped,seconds=sw.Elapsed.TotalSeconds,
    policy=oracle==1
      ?"ORACLE: per-node parallel fork argmax(mean_win, tie->greedy); combat frozen official; privileged diagnostic, not deployable"
      :"DAgger: student routes out-of-combat, official combat; fork labels are K-future expected outcomes; children continue greedy",
    no_online_teacher=true};
  File.WriteAllText(Path.Combine(priv,"terminal.json"),J(result));File.WriteAllText(Path.Combine(output,"DONE"),"COMPLETE");
  print(J(result));driver.EndRun();
 }
}
