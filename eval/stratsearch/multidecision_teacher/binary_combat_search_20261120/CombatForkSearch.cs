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
// Honest in-combat fork search, online (play mode). At every Combat decision
// the parent forks (candidate x determinization) children. A child re-rolls
// the run/player RNG streams and reshuffles the draw pile (common random
// numbers: determinization j is the SAME reshuffle for every candidate),
// takes its candidate action, then continues official-greedy until the fight
// ends (or the run ends), and reports fightWon + hp. The parent commits the
// best mean score (ties keep official greedy). Every out-of-combat decision
// is frozen official greedy. Honesty: children re-sample unknowns they may
// not see (draw order, RNG), and never read future run queues; monster-side
// RNG streams that live outside RunRngSet/PlayerRngSet are NOT re-rolled, so
// they act as common random numbers across candidates (never leaked as
// information: they are re-experienced, not read).
public static class CombatForkSearch {
 [DllImport("libc")]static extern int fork();
 [DllImport("libc")]static extern int waitpid(int pid,out int status,int options);
 [DllImport("libc")]static extern int kill(int pid,int signal);
 [DllImport("libc")]static extern void _exit(int status);
 static string H(string s)=>Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(s))).ToLowerInvariant();
 static int Best(float[] p){int j=0;for(int i=1;i<p.Length;i++)if(p[i]>p[j])j=i;return j;}
 static void Determinize(RunDriver driver,string key){
  FutureSampling.ResetRunAndPlayers(driver,key);
  var draw=driver.Player.PlayerCombatState?.DrawPile;
  if(draw==null)return;
  var cards=(List<MegaCrit.Sts2.Core.Models.CardModel>)typeof(MegaCrit.Sts2.Core.Entities.Cards.CardPile)
   .GetField("_cards",System.Reflection.BindingFlags.Instance|System.Reflection.BindingFlags.Public|System.Reflection.BindingFlags.NonPublic)!.GetValue(draw)!;
  uint ks=0;foreach(char c in key)ks=ks*31+c;
  var r=new Random(unchecked((int)ks));
  for(int i=cards.Count-1;i>0;i--){int j=r.Next(i+1);(cards[i],cards[j])=(cards[j],cards[i]);}
 }
 public static void Run(Func<string,string,string> arg,PumpContext pump,Vocab vocab,Action<string> print){
  Searcher.EnsureForkSafe();
  string model=arg("--model","weights/ironclad.bin");
  string seed=arg("--game-seed",""),outRoot=arg("--search-out","eval/stratsearch/combat_search/run");
  if(seed.Length==0)throw new ArgumentException("--game-seed required");
  int k=Math.Clamp(int.Parse(arg("--k","3")),1,8);            // candidates per decision
  int n=Math.Clamp(int.Parse(arg("--n","2")),1,8);            // determinizations per candidate
  double margin=double.Parse(arg("--margin","0"));            // deviate only if mean lead over greedy exceeds this
  int sampleEvery=Math.Clamp(int.Parse(arg("--sample","1")),1,20); // fork only every Nth combat decision
  bool recordData=arg("--record","0")=="1";                   // dump observations + per-child post-action states for value training
  double minP=double.Parse(arg("--min-p","0.02"));
  int childTimeout=Math.Clamp(int.Parse(arg("--child-timeout","90")),15,600);
  int stepCap=Math.Clamp(int.Parse(arg("--step-cap","400")),50,2000);
  Directory.CreateDirectory(outRoot);
  string priv=Path.Combine(outRoot,"CHILDREN");Directory.CreateDirectory(priv);
  PolicyNet.Sequential=true;var net=new PolicyNet(model);
  string valuePath=arg("--value-model","");
  PolicyNet? vnet=valuePath.Length==0?null:new PolicyNet(valuePath);
  if(vnet!=null&&vnet.EncodeAllies!=net.EncodeAllies)throw new ArgumentException("value model EncodeAllies mismatch");
  double vMargin=double.Parse(arg("--value-margin","0.02"));
  StateEncoder.EncodeAllies|=net.EncodeAllies;
  var driver=new RunDriver(pump,vocab);var sw=Stopwatch.StartNew();
  int searched=0,combats=0;bool isChild=false;string childFile="";
  int childFightStart=-1;long childDeadline=0;bool childPostObsDone=false;
  driver.Policy=(d,enc)=>{
   var probs=net.Forward(enc.B).Probs;
   int greedy=Best(probs);
   if(isChild){
    if(!childPostObsDone&&d.Type==DecisionType.Combat){
     childPostObsDone=true;
     try{File.WriteAllText(childFile+".postobs.json",
       JsonSerializer.Serialize(PublicCriticRecord.Capture("post",enc.B)));}catch{}
     if(vnet!=null)_exit(0); // value mode: one step only, no rollout
    }
    if(driver.CombatsWon>childFightStart||!CombatManager.Instance.IsInProgress||driver.Player.Creature.CurrentHp<=0||driver.Steps>childDeadline){
     bool won=driver.CombatsWon>childFightStart&&driver.Player.Creature.CurrentHp>0;
     File.WriteAllText(childFile,JsonSerializer.Serialize(new{fightWon=won,hp=driver.Player.Creature.CurrentHp,
       maxhp=driver.Player.Creature.MaxHp,steps=driver.Steps,error=(string?)null}));
     _exit(0);
    }
    return greedy;
   }
   bool combat=d.Type==DecisionType.Combat&&CombatManager.Instance.IsInProgress&&d.Actions.Count>=2;
   if(!combat)return greedy;
   if(driver.Steps>=4000){return greedy;}
   combats++;
   if(combats%sampleEvery!=0)return greedy;
   var order=Enumerable.Range(0,d.Actions.Count).OrderByDescending(i=>probs[i]).ThenBy(i=>i).ToArray();
   var sel=new List<int>();void Add(int i){if(i>=0&&i<d.Actions.Count&&!sel.Contains(i))sel.Add(i);}
   Add(greedy);foreach(var i in order){if(probs[i]<minP)break;if(sel.Count>=k)break;Add(i);}
   int node=searched++;
   if(recordData){
    var pub=Path.Combine(outRoot,"PUBLIC");Directory.CreateDirectory(pub);
    File.WriteAllText(Path.Combine(pub,$"node{node}.observation.json"),
      JsonSerializer.Serialize(PublicCriticRecord.Capture("node_"+node,enc.B)));
   }
   string beforeHp=driver.Player.Creature.CurrentHp+"/"+driver.Player.Creature.MaxHp;
   // spawn all children (parallel), CRN per j
  var spawned=new List<(int pid,int a,int j,string file)>();
   foreach(int a in sel)for(int j=0;j<n;j++){
    string file=Path.Combine(priv,$"d{node}_a{a}_j{j}.json");
    string key=H(seed+"|c"+node+"|"+j);
    int pid=fork();if(pid<0)throw new Exception("fork failed");
    if(pid==0){
     isChild=true;childFile=file;Console.SetOut(TextWriter.Null);Console.SetError(TextWriter.Null);
     childFightStart=driver.CombatsWon;childDeadline=driver.Steps+stepCap;
     try{Determinize(driver,key);}catch(Exception ex){
      File.WriteAllText(file,JsonSerializer.Serialize(new{fightWon=false,hp=0,maxhp=0,steps=0,error=ex.ToString()}));_exit(250);}
     return a;
    }
    spawned.Add((pid,a,j,file));
   }
   var scores=sel.ToDictionary(a=>a,a=>new List<double>());
   if(vnet!=null){
    foreach(var s in spawned){
     var timer=Stopwatch.StartNew();int status=0;
     while(waitpid(s.pid,out status,1)==0){
      if(timer.Elapsed.TotalSeconds>childTimeout){kill(s.pid,9);waitpid(s.pid,out status,0);break;}
      Thread.Sleep(2);}
    }
    foreach(int a in sel){
     string pf=Path.Combine(priv,$"d{node}_a{a}_j0.json.postobs.json");
     double v=double.NaN;
     if(File.Exists(pf)){
      try{
       var rec=JsonSerializer.Deserialize<PublicCriticRecord>(File.ReadAllText(pf));
       if(rec!=null){
        var o=vnet.Forward(rec.NumTokens,rec.TokCat,rec.TokenNumbers(),rec.NumActions,rec.ActCat,rec.ActRef,rec.ActionNumbers());
        v=o.PWin;
       }
      }catch{}
     }
     if(!double.IsNaN(v))scores[a].Add(v);
    }
   }
   else foreach(var s in spawned){
    var timer=Stopwatch.StartNew();int status=0;bool hung=false;
    while(waitpid(s.pid,out status,1)==0){
     if(timer.Elapsed.TotalSeconds>childTimeout){kill(s.pid,9);waitpid(s.pid,out status,0);hung=true;break;}
     Thread.Sleep(10);}
    double sc=double.NaN;
    if(!hung&&File.Exists(s.file)){
     try{using var doc=JsonDocument.Parse(File.ReadAllText(s.file));
      if(doc.RootElement.TryGetProperty("fightWon",out var w)){
       int hp=doc.RootElement.TryGetProperty("hp",out var h)?h.GetInt32():0;
       sc=(w.GetBoolean()?10000.0:0.0)+hp;}}catch{}}
    if(!double.IsNaN(sc))scores[s.a].Add(sc);
   }
   int commit=greedy;double best=double.MinValue;
   double effMargin=vnet!=null?vMargin:margin;
   double greedyMean=scores[greedy].Count>0?scores[greedy].Average():double.NaN;
   foreach(var a in sel){if(a==greedy||scores[a].Count==0)continue;double m=scores[a].Average();
    if(m>best+1e-9){best=m;commit=a;}}
   if(double.IsNaN(greedyMean)||best<greedyMean+effMargin)commit=greedy;
   if(node<400)File.WriteAllText(Path.Combine(priv,$"d{node}.decision.json"),JsonSerializer.Serialize(new{node,floor=driver.State.TotalFloor,hp=beforeHp,greedy,commit,candidates=sel.ToDictionary(x=>x,x=>scores[x])}));
   return commit;
  };
  driver.StartRun(RunDriver.CharacterIndex("Ironclad"),10,seed);driver.PlayToEnd();
  if(isChild){ // run ended before fight end (e.g., final boss): report honestly
   bool won=driver.CombatsWon>childFightStart&&driver.Player.Creature.CurrentHp>0;
   File.WriteAllText(childFile,JsonSerializer.Serialize(new{fightWon=won,hp=driver.Player.Creature.CurrentHp,
     maxhp=driver.Player.Creature.MaxHp,steps=driver.Steps,error=(string?)null}));
   _exit(0);
  }
  var l=CriticDataCollector.Classify(driver.Won,driver.Player.Creature.IsDead,driver.Over,driver.Stalemate,false,false,driver.Error);
  var result=new{schema="combat-fork-search-play-v1",seed,k,n,searched_decisions=searched,combat_decisions=combats,
    status=l.status,valid_terminal=l.terminal,won=driver.Won,floor=driver.State.TotalFloor,act=driver.State.CurrentActIndex,
    steps=driver.Steps,error=driver.Error,seconds=sw.Elapsed.TotalSeconds,
    policy="combat fork search (CRN determinizations, fight-local rollouts); all out-of-combat frozen official greedy",
    honest_no_hidden_run_queues=true};
  File.WriteAllText(Path.Combine(outRoot,"result.json"),JsonSerializer.Serialize(result));
  print(JsonSerializer.Serialize(result));driver.EndRun();
 }
}
