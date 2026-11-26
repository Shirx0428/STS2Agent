using System.Collections;
using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Random;
using Sts2Ai.Shared.Decisions;
using Sts2Ai.Shared.Encoding;
using Sts2Ai.Shared.Inference;

namespace Sts2Sim.Engine;

/// <summary>Source-boundary DIAGNOSTICS ONLY; no online candidate adoption.</summary>
public static class VisibleBoundaryDiagnostics
{
    [DllImport("libc")]static extern int fork();
    [DllImport("libc")]static extern int waitpid(int pid,out int status,int options);
    [DllImport("libc")]static extern int kill(int pid,int signal);
    [DllImport("libc")]static extern void _exit(int status);
    static RunDriver D=null!;static PolicyNet Net=null!;static Vocab V=null!;
    static bool child,usedSecond,finishing,skipBoundary;
    static int second=-1,world;
    static string childFile="",rootDeck="",initialHidden="",initialPublic="";
    static string Hidden()=>FutureSampling.Digest(new{state=FutureSampling.Hidden(D),chaotic=Rng.Chaotic.Counter});
    static string MapDigest()=>FutureSampling.Digest(D.State.Map.GetAllMapPoints().OrderBy(p=>p.coord.ToString(),StringComparer.Ordinal).Select(p=>new{position=p.coord.ToString(),type=p.PointType.ToString(),children=p.Children.Select(c=>c.coord.ToString()).OrderBy(x=>x,StringComparer.Ordinal).ToArray()}));
    static string PublicRoot(Decision d)=>FutureSampling.Digest(new{visible=FutureSampling.Visible(D,d,V),map=MapDigest()});
    static string Deck()=>FutureSampling.Digest(D.Player.Deck.Cards.Select(c=>new{id=c.Id.Entry,up=c.CurrentUpgradeLevel,enchant=c.Enchantment?.Id.Entry}));
    static void Finish(object result) {
        finishing=true;
        try{File.WriteAllText(childFile,FutureSampling.J(result));}catch{}
        _exit(0);
    }
    static int Best(float[] p){int b=0;for(int i=1;i<p.Length;i++)if(p[i]>p[b])b=i;return b;}
    static object Snapshot(Decision d,StateEncoder enc,bool forced) {
        var b=enc.B;
        // Deep-copy only the genuine policy-visible encoding. Value inference gets NO game objects.
        int[] tc=b.TokCat.Take(b.NumTokens*ObsSpec.NTokCat).ToArray(),ac=b.ActCat.Take(b.NumActions*ObsSpec.NActCat).ToArray(),ar=b.ActRef.Take(b.NumActions*2).ToArray();
        float[] tn=b.TokNum.Take(b.NumTokens*ObsSpec.FTok).ToArray(),an=b.ActNum.Take(b.NumActions*ObsSpec.FAct).ToArray();
        var outCopy=Net.Forward(b.NumTokens,tc,tn,b.NumActions,ac,ar,an);var live=Net.Forward(b);
        return new{type=d.Type.ToString(),d.Context,forced,newDiagnosticBoundary=forced,observation=b.Hash().ToString(),
            numTokens=b.NumTokens,numActions=b.NumActions,droppedTokens=b.DroppedTokens,deckTokens=Enumerable.Range(0,b.NumTokens).Count(i=>tc[i*ObsSpec.NTokCat]==(int)TokenType.DeckCard),
            publicEncodingSha256=FutureSampling.Digest(new{nt=b.NumTokens,tc,tn,na=b.NumActions,ac,ar,an}),mapSha256=MapDigest(),PWin=outCopy.PWin,VReturn=outCopy.VReturn,publicArrayRoundTripEqual=outCopy.PWin==live.PWin&&outCopy.VReturn==live.VReturn,
            deck=Deck(),deckChanged=rootDeck!=Deck(),floor=D.State.TotalFloor,gold=D.Player.Gold,hp=D.Player.Creature.CurrentHp,
            actions=d.Actions.Select(a=>new{a.Label,type=a.Type.ToString()}).ToArray()};
    }
    static void NullCollections(object o) {
        foreach(var f in o.GetType().GetFields(BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Instance))
            if(typeof(IList).IsAssignableFrom(f.FieldType)||typeof(IDictionary).IsAssignableFrom(f.FieldType))f.SetValue(o,null);
    }
    static void PoisonRng(Rng rng)=>FutureSampling.Field(typeof(Rng),"_random").SetValue(rng,null);
    static void MutateHidden(int node,int w) {
        FutureSampling.ResetRunAndPlayers(D,$"source-boundary-node-{node}-world-{w}");
        var rand=new Random(971+node*43+w);
        void Shuffle(IList x){for(int i=x.Count-1;i>0;i--){int j=rand.Next(i+1);object? a=x[i];x[i]=x[j];x[j]=a;}}
        foreach(var act in D.State.Acts) {
            var rooms=FutureSampling.Field(act.GetType(),"_rooms").GetValue(act)!;
            if(w==2)NullCollections(rooms);
            else foreach(var f in rooms.GetType().GetFields(BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Instance))if(f.GetValue(rooms) is IList list)Shuffle(list);
        }
        foreach(var bag in new object[]{D.State.SharedRelicGrabBag,D.Player.RelicGrabBag}) {
            if(w==2)NullCollections(bag);
            else foreach(DictionaryEntry e in (IDictionary)FutureSampling.Field(bag.GetType(),"_deques").GetValue(bag)!)if(e.Value is IList list)Shuffle(list);
        }
        if(w==2) {
            foreach(var set in new object[]{D.State.Rng,D.Player.PlayerRng})
                foreach(DictionaryEntry e in (IDictionary)FutureSampling.Field(set.GetType(),"_rngs").GetValue(set)!)PoisonRng((Rng)e.Value!);
            PoisonRng(Rng.Chaotic);
        }
    }
    static object Controls() {
        var rng=new Rng(73u);bool rngBefore=rng.NextInt(10)>=0;PoisonRng(rng);bool rngThrows=false;try{rng.NextInt(10);}catch(NullReferenceException){rngThrows=true;}
        var rooms=new RoomSet();rooms.normalEncounters.Add(ModelDb.AllEncounters.First());bool queueBefore=rooms.NextNormalEncounter!=null;
        NullCollections(rooms);bool queueThrows=false;try{_=rooms.NextNormalEncounter;}catch(NullReferenceException){queueThrows=true;}
        if(!(rngBefore&&rngThrows&&queueBefore&&queueThrows))throw new Exception("poison controls failed");
        return new{rngBefore,rngThrows,queueBefore,queueThrows,mechanism="actual state poisoning, no method interception or JIT flags"};
    }
    static bool Scope()=>!CombatManager.Instance.IsInProgress&&D.State.CurrentRoom is CombatRoom or RestSiteRoom or MerchantRoom;
    static bool InScope(Decision d,int a)=>d.Type switch {
        DecisionType.CardReward=>d.Actions[a].Type is ActionType.SelectCard or ActionType.Skip,
        DecisionType.CardSelect=>true,
        DecisionType.Rest=>d.Actions[a].Label is "rest HEAL" or "rest SMITH"||d.Actions[a].Type==ActionType.Proceed,
        DecisionType.Shop=>d.Actions[a].Type is ActionType.RemoveCardService or ActionType.Proceed||d.Actions[a].Label.StartsWith("buy card ",StringComparison.Ordinal),
        _=>false};
    public static void Run(Func<string,string,string> arg,PumpContext pump,Vocab vocab,Action<string> print) {
        Searcher.EnsureForkSafe();V=vocab;string output=arg("--boundary-out","eval/stratsearch/visible_counterfactual/stage2/diagnostic");
        Directory.CreateDirectory(output);if(File.Exists(Path.Combine(output,"DONE")))throw new IOException("refusing completed output overwrite");
        // Controls use artificial objects, not the run's hidden future; no RNG alias in the main run is touched.
        File.WriteAllText(Path.Combine(output,"controls.json"),FutureSampling.J(Controls()));
        Net=new PolicyNet(arg("--model","weights/ironclad.bin"));StateEncoder.EncodeAllies|=Net.EncodeAllies;D=new RunDriver(pump,vocab);
        using var log=new StreamWriter(Path.Combine(output,"nodes.jsonl")){AutoFlush=true};
        using var boundaries=new StreamWriter(Path.Combine(output,"parent_boundaries.jsonl")){AutoFlush=true};
        using var standardValues=new StreamWriter(Path.Combine(output,"standard_values.jsonl")){AutoFlush=true};
        D.DiagnosticDecisionBoundary=(d,enc,forced)=> {
            if(child) {
                if(d.Type==DecisionType.CardSelect&&!usedSecond) {
                    if(second<0)Finish(new{status="NEED_SECONDARY",count=d.Actions.Count,labels=d.Actions.Select(x=>x.Label).ToArray()});
                    if(second>=d.Actions.Count)Finish(new{status="REJECT_SECONDARY_RANGE"});usedSecond=true;return;
                }
                if(skipBoundary)return; // negative control: source BeforeExecute must prevent the next Map action.
                if(d.Type is DecisionType.Combat or DecisionType.Event or DecisionType.CardSelect)Finish(new{status="REJECT_CONTEXT",type=d.Type.ToString()});
                string? after=world==2?null:Hidden();
                var snap=Snapshot(d,enc,forced);
                Finish(new{status="SOURCE_BOUNDARY_CAPTURE",world,hiddenUnchanged=world==2?(bool?)null:after==initialHidden,
                    gameError=D.Error,gameLoggedException=FutureSampling.Field(typeof(RunDriver),"_gameException").GetValue(D),snapshot=snap});
            }
            if(d.Type!=DecisionType.Combat)boundaries.WriteLine(FutureSampling.J(new{step=D.Steps,snapshot=Snapshot(d,enc,forced)}));
        };
        D.DiagnosticBeforeExecute=(d,a)=> {if(child&&d.Type==DecisionType.Map)Finish(new{status="SOURCE_MAP_EXECUTION_FENCE",world,negativeControl=skipBoundary});};
        var quotas=new Dictionary<DecisionType,int>{{DecisionType.CardReward,3},{DecisionType.Rest,2},{DecisionType.Shop,1},{DecisionType.CardSelect,2}};
        int nodes=0,forks=0,hung=0,errors=0;var runs=new List<object>();var timer=Stopwatch.StartNew();
        foreach(string seed in arg("--seeds","AX67DW3X0K,WLHSV4VHNZ").Split(',')) {
            using var actions=new StreamWriter(Path.Combine(output,seed+".actions.jsonl"));
            D.Policy=(d,enc)=> {
                if(child) {if(d.Type==DecisionType.CardSelect&&usedSecond)return second;Finish(new{status="REJECT_POLICY_WITHOUT_BOUNDARY"});}
                var policyOutput=Net.Forward(enc.B);int greedy=Best(policyOutput.Probs);
                standardValues.WriteLine(FutureSampling.J(new{seed,step=D.Steps,type=d.Type.ToString(),floor=D.State.TotalFloor,PWin=policyOutput.PWin,numTokens=enc.B.NumTokens,numActions=enc.B.NumActions}));
                actions.WriteLine(FutureSampling.J(new{step=D.Steps,floor=D.State.TotalFloor,type=d.Type.ToString(),hash=enc.B.Hash(),action=greedy,label=d.Actions[greedy].Label}));
                if(!Scope()||!quotas.TryGetValue(d.Type,out int left)||left<=0)return greedy;
                quotas[d.Type]--;int node=++nodes;string before=Hidden(),visible=PublicRoot(d),deck=Deck();
                var plans=new Queue<(int a,int b)>();foreach(int a in Enumerable.Range(0,d.Actions.Count).Where(a=>InScope(d,a)).OrderBy(a=>a==greedy?0:1).ThenBy(a=>a).Take(32))plans.Enqueue((a,-1));
                log.WriteLine(FutureSampling.J(new{kind="node",seed,node,step=D.Steps,type=d.Type.ToString(),floor=D.State.TotalFloor,greedy,
                    publicRelics=D.Player.Relics.Select(r=>r.GetType().Name).ToArray(),publicCards=D.Player.Deck.Cards.Select(c=>new{model=c.GetType().Name,up=c.CurrentUpgradeLevel,enchantment=c.Enchantment?.GetType().Name}).ToArray(),
                    actions=d.Actions.Select((a,i)=>new{i,a.Label,type=a.Type.ToString(),inScope=InScope(d,i)}).ToArray()}));
                while(plans.Count>0) {
                    var p=plans.Dequeue();bool expanded=false;
                    // Fourth world is an explicit source-fence negative control on the first root only.
                    int worlds=node==1&&p.a==greedy&&p.b<0?6:3;
                    for(int w=0;w<worlds;w++) {
                        string file=Path.Combine(output,$"n{node}_a{p.a}_b{p.b}_w{w}.json");Console.Out.Flush();int pid=fork();forks++;
                        if(pid==0) {
                            child=true;world=w;childFile=file;second=p.b;usedSecond=false;skipBoundary=w==3;rootDeck=deck;finishing=false;
                            Console.SetOut(TextWriter.Null);Console.SetError(TextWriter.Null);
                            try {
                                if(w is 1 or 2)MutateHidden(node,w);
                                if(w==4)D.Player.GetType().GetProperty("Gold")!.SetValue(D.Player,D.Player.Gold+1);
                                if(w==5) {
                                    var point=D.State.Map.GetAllMapPoints().First();point.PointType=point.PointType==MegaCrit.Sts2.Core.Map.MapPointType.Monster?MegaCrit.Sts2.Core.Map.MapPointType.RestSite:MegaCrit.Sts2.Core.Map.MapPointType.Monster;
                                }
                                bool publicChanged=visible!=PublicRoot(d);
                                if(w is 4 or 5)Finish(new{status=publicChanged?"CONTROL_PUBLIC_CHANGE_DETECTED":"CONTROL_PUBLIC_CHANGE_MISSED",world=w,control=w==4?"gold":"visible_map_point"});
                                if(publicChanged)Finish(new{status="REJECT_CHANGED_PUBLIC_ROOT",world=w});
                                initialPublic=visible;initialHidden=w==2?"":Hidden();
                                AppDomain.CurrentDomain.FirstChanceException+=(_,e)=>{if(!finishing)Finish(new{status="REJECT_FIRST_CHANCE_EXCEPTION",world=w,exception=e.Exception.GetType().Name,message=e.Exception.Message});};
                                return p.a;
                            }catch(Exception e){Finish(new{status="SETUP_ERROR",world=w,error=e.ToString()});}
                        }
                        if(pid<0){errors++;continue;}
                        var sw=Stopwatch.StartNew();int st=0;bool timeout=false;
                        while(waitpid(pid,out st,1)==0){if(sw.Elapsed.TotalSeconds>5){kill(pid,9);waitpid(pid,out st,0);hung++;timeout=true;break;}Thread.Sleep(5);}
                        string result=File.Exists(file)?File.ReadAllText(file):FutureSampling.J(new{status=timeout?"TIMEOUT":"MISSING_CHILD",exit=st});if(st!=0||!File.Exists(file))errors++;
                        log.WriteLine(FutureSampling.J(new{kind="branch",node,action=p.a,secondary=p.b,world=w,pid,seconds=sw.Elapsed.TotalSeconds,result=System.Text.Json.JsonSerializer.Deserialize<object>(result)}));
                        using var doc=System.Text.Json.JsonDocument.Parse(result);
                        if(p.b<0&&doc.RootElement.GetProperty("status").GetString()=="NEED_SECONDARY") {
                            if(!expanded){for(int b=0;b<Math.Min(32,doc.RootElement.GetProperty("count").GetInt32());b++)plans.Enqueue((p.a,b));expanded=true;}break;
                        }
                    }
                }
                bool unchanged=before==Hidden()&&visible==PublicRoot(d)&&deck==Deck();log.WriteLine(FutureSampling.J(new{kind="parent_audit",node,unchanged}));
                if(!unchanged)throw new Exception("parent changed");return greedy;
            };
            D.StartRun(RunDriver.CharacterIndex("Ironclad"),10,seed);D.PlayToEnd();if(child)Finish(new{status="NO_BOUNDARY",error=D.Error});
            var run=new{seed,D.Won,floor=D.State.TotalFloor,D.Steps,error=D.Error};runs.Add(run);print(FutureSampling.J(run));D.EndRun();
        }
        var done=new{status="SOURCE_BOUNDARY_DIAGNOSTIC_NOT_GLOBAL_SAFETY_CERTIFICATE",nodes,forks,hung,errors,changed=0,minutes=timer.Elapsed.TotalMinutes,runs};
        File.WriteAllText(Path.Combine(output,"DONE"),FutureSampling.J(done));print(FutureSampling.J(done));
    }
}
