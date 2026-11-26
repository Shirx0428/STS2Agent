using System.Collections;
using System.Diagnostics;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.InteropServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Combat;
using Sts2Ai.Shared.Decisions;
using Sts2Ai.Shared.Encoding;
using Sts2Ai.Shared.Inference;

namespace Sts2Sim.Engine;

/// <summary>DIAGNOSTIC ONLY. No provisional value may select a parent action.</summary>
public static class VisibleCounterfactual
{
    [DllImport("libc")]static extern int fork();
    [DllImport("libc")]static extern int waitpid(int pid,out int status,int options);
    [DllImport("libc")]static extern int kill(int pid,int signal);
    [DllImport("libc")]static extern void _exit(int status);
    static bool active,child,usedSecond;
    static string childFile="",sourceDeck="",sourceVisible="";
    static int second=-1;
    static RunDriver D=null!;
    static PolicyNet Net=null!;
    static Vocab V=null!;
    static readonly Dictionary<MethodBase,string> denied=new();
    static readonly Dictionary<short,OpCode> codes=typeof(OpCodes).GetFields(BindingFlags.Static|BindingFlags.Public).Where(f=>f.FieldType==typeof(OpCode)).Select(f=>(OpCode)f.GetValue(null)!).ToDictionary(o=>o.Value);
    static readonly string[] hiddenTypes={"Rng","RunRngSet","PlayerRngSet","AbstractOdds","CardRarityOdds","PotionRewardOdds","UnknownMapPointOdds","RoomSet","EncounterSet","RelicGrabBag"};
    static readonly HashSet<string> safeUpgradeModels=new(){"StrikeIronclad","DefendIronclad","Bash"};
    static bool Desc(Type? t,Type root)=>t!=null&&t!=root&&root.IsAssignableFrom(t);
    static bool OpaqueModel(Type? t)=>t!=null&&(Desc(t,typeof(RelicModel))||Desc(t,typeof(PotionModel))||Desc(t,typeof(EnchantmentModel))||Desc(t,typeof(EventModel))||Desc(t,typeof(CardModel)));
    static bool HiddenField(FieldInfo f) {
        string t=f.DeclaringType?.Name??"";
        if(hiddenTypes.Contains(t))return !(t=="RoomSet"&&f.Name.Contains("Boss",StringComparison.OrdinalIgnoreCase));
        // Conservative: state private to concrete card/relic/event implementations is not assumed public.
        if(OpaqueModel(f.DeclaringType)&&!f.IsStatic)return true;
        return false;
    }
    static IEnumerable<FieldInfo> ReadFields(MethodInfo m) {
        var bytes=m.GetMethodBody()?.GetILAsByteArray();if(bytes==null)yield break;
        for(int p=0;p<bytes.Length;) {
            short b=bytes[p++];if(b==0xfe)b=(short)(0xfe00|bytes[p++]);if(!codes.TryGetValue(b,out var op))yield break;
            int n=op.OperandType switch {OperandType.InlineNone=>0,OperandType.ShortInlineBrTarget or OperandType.ShortInlineI or OperandType.ShortInlineVar=>1,OperandType.InlineVar=>2,OperandType.InlineI8 or OperandType.InlineR=>8,OperandType.InlineSwitch=>4+4*BitConverter.ToInt32(bytes,p),_=>4};
            if(op.OperandType==OperandType.InlineField && (op==OpCodes.Ldfld||op==OpCodes.Ldflda||op==OpCodes.Ldsfld||op==OpCodes.Ldsflda)) {
                FieldInfo? f=null;try{f=m.Module.ResolveField(BitConverter.ToInt32(bytes,p),m.DeclaringType?.GetGenericArguments(),m.GetGenericArguments());}catch{}
                if(f!=null)yield return f;
            }
            p+=n;
        }
    }
    static string? Denial(MethodInfo m) {
        var t=m.DeclaringType!;string n=t.Name;
        if(hiddenTypes.Contains(n)&&!(n=="RoomSet"&&m.Name is "get_Boss" or "get_SecondBoss"))return "hidden_rng_odds_or_queue_type";
        if(typeof(EventModel).IsAssignableFrom(t))return "event_state_outside_visible_scope";
        if(m.Name.StartsWith("Generate",StringComparison.Ordinal)||m.Name.StartsWith("Populate",StringComparison.Ordinal)) {
            if((t.Namespace??"").Contains("Rewards")||t==typeof(ActModel)||(t.Namespace??"").Contains("Merchant"))return "hidden_generation_entry";
        }
        if(OpaqueModel(t)&&!m.IsSpecialName&&m.IsVirtual&&m.GetBaseDefinition().DeclaringType!=t) {
            if(!(safeUpgradeModels.Contains(n)&&m.Name=="OnUpgrade"))return "unapproved_concrete_model_override";
        }
        foreach(var f in ReadFields(m))if(HiddenField(f))return "hidden_or_opaque_field_read:"+f.DeclaringType!.Name+"."+f.Name;
        return null;
    }
    static void Prefix(MethodBase __originalMethod) {
        if(active)Finish(new{status="REJECT_HIDDEN_OR_OPAQUE",reason=denied[__originalMethod],method=__originalMethod.DeclaringType!.FullName+"."+__originalMethod.Name});
    }
    static object Install(string output) {
        var harmony=new Harmony("sts2ai.visible-counterfactual.diagnostic");var rows=new List<object>();int skippedGeneric=0;
        foreach(var t in typeof(EventModel).Assembly.GetTypes())foreach(var m in t.GetMethods(BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Static|BindingFlags.Instance|BindingFlags.DeclaredOnly)) {
            if(m.IsAbstract||m.GetMethodBody()==null)continue;
            string? reason;try{reason=Denial(m);}catch(Exception e){rows.Add(new{method=t.FullName+"."+m.Name,status="CLASSIFICATION_FAILED",error=e.GetType().Name});continue;}
            if(reason==null)continue;
            if(m.ContainsGenericParameters||t.ContainsGenericParameters){skippedGeneric++;continue;}
            denied[m]=reason;
            try{harmony.Patch(m,prefix:new HarmonyMethod(typeof(VisibleCounterfactual),nameof(Prefix)));rows.Add(new{method=t.FullName+"."+m.Name,reason,status="PATCHED"});}
            catch(Exception e){rows.Add(new{method=t.FullName+"."+m.Name,reason,status="PATCH_FAILED",error=e.ToString()});}
        }
        var result=new{status="PROVISIONAL_GUARD_NOT_CERTIFIED",skippedGeneric,methods=rows,
            blockers=new[]{"No exhaustive public/hidden field schema", "Inlining interception not proven", "Generic/open methods not all patched", "Metamorphic perturbations do not span every hidden state"}};
        File.WriteAllText(Path.Combine(output,"guard_manifest.json"),FutureSampling.J(result));return result;
    }
    static string Deck()=>FutureSampling.Digest(D.Player.Deck.Cards.Select(c=>new{id=c.Id.Entry,up=c.CurrentUpgradeLevel,enchant=c.Enchantment?.Id.Entry}).ToArray());
    static void Finish(object row) {
        active=false;
        try{File.WriteAllText(childFile,FutureSampling.J(row));}catch{}
        _exit(0);
    }
    static void Perturb(int node,int world) {
        FutureSampling.ResetRunAndPlayers(D,$"visible-diagnostic-node-{node}-world-{world}");
        var random=new Random(1391+node*31+world);
        void Shuffle(IList a){for(int i=a.Count-1;i>0;i--){int j=random.Next(i+1);object? x=a[i];a[i]=a[j];a[j]=x;}}
        foreach(var act in D.State.Acts) {
            var rooms=FutureSampling.Field(act.GetType(),"_rooms").GetValue(act)!;
            foreach(var f in rooms.GetType().GetFields(BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Instance))
                if(f.GetValue(rooms) is IList list && list.Count>1)Shuffle(list);
        }
        foreach(var bag in new object[]{D.State.SharedRelicGrabBag,D.Player.RelicGrabBag}) {
            var dict=(IDictionary)FutureSampling.Field(bag.GetType(),"_deques").GetValue(bag)!;
            foreach(DictionaryEntry e in dict)if(e.Value is IList list)Shuffle(list);
        }
    }
    static int Best(float[] p){int b=0;for(int i=1;i<p.Length;i++)if(p[i]>p[b])b=i;return b;}
    static bool Scope()=>!CombatManager.Instance.IsInProgress&&D.State.CurrentRoom is CombatRoom or RestSiteRoom or MerchantRoom;
    static bool ActionScope(Decision d,int a)=>d.Type switch {
        DecisionType.CardReward=>true,
        DecisionType.CardSelect=>true,
        DecisionType.Rest=>d.Actions[a].Label is "rest SMITH" or "rest REST" || d.Actions[a].Label.Contains("smith",StringComparison.OrdinalIgnoreCase)||d.Actions[a].Label.Contains("rest",StringComparison.OrdinalIgnoreCase),
        DecisionType.Shop=>d.Actions[a].Type is ActionType.RemoveCardService or ActionType.Proceed||d.Actions[a].Label.StartsWith("buy card ",StringComparison.Ordinal),
        _=>false};
    public static void Run(Func<string,string,string> arg,PumpContext pump,Vocab vocab,Action<string> print) {
        Searcher.EnsureForkSafe();V=vocab;
        if(Environment.GetEnvironmentVariable("COMPlus_JitNoInline")!="1"||Environment.GetEnvironmentVariable("COMPlus_JitMinOpts")!="1")
            throw new InvalidOperationException("Visible diagnostics require the tested process-wide COMPlus_JitNoInline=1 COMPlus_JitMinOpts=1 settings; default mode remains disabled.");
        string output=arg("--visible-out","eval/stratsearch/visible_counterfactual/diagnostic");Directory.CreateDirectory(output);
        if(File.Exists(Path.Combine(output,"DONE")))throw new IOException("refusing completed output overwrite");
        Net=new PolicyNet(arg("--model","weights/ironclad.bin"));StateEncoder.EncodeAllies|=Net.EncodeAllies;
        var sw=Stopwatch.StartNew();var manifest=Install(output);D=new RunDriver(pump,vocab);
        // Isolated negative controls: both MUST reject before drawing/reading an empty queue.
        foreach(string probe in new[]{"rng","queue"}) {
            string file=Path.Combine(output,"canary_"+probe+".json");int pid=fork();
            if(pid==0) {
                childFile=file;Console.SetOut(TextWriter.Null);Console.SetError(TextWriter.Null);
                try {
                    var rng=new MegaCrit.Sts2.Core.Random.Rng(71u);var rooms=new RoomSet();active=true;
                    if(probe=="rng")rng.NextInt(100);else _=rooms.NextNormalEncounter;
                    Finish(new{status="CANARY_FAILED_NOT_INTERCEPTED"});
                }catch(Exception e){Finish(new{status="CANARY_FAILED_EXCEPTION",error=e.ToString()});}
            }
            if(pid<0)throw new Exception("canary fork failed");
            var t=Stopwatch.StartNew();int st=0;
            while(waitpid(pid,out st,1)==0){if(t.Elapsed.TotalSeconds>5){kill(pid,9);waitpid(pid,out st,0);throw new Exception("canary timeout");}Thread.Sleep(5);}
            if(!File.Exists(file)||!File.ReadAllText(file).Contains("REJECT_HIDDEN_OR_OPAQUE"))throw new Exception("guard negative control failed: "+probe);
        }
        if(arg("--visible-canary-only","0")=="1") {
            var done=new{status="NEGATIVE_CONTROLS_ONLY_NOT_FULL_CERTIFICATION",jitNoInline=Environment.GetEnvironmentVariable("COMPlus_JitNoInline"),jitMinOpts=Environment.GetEnvironmentVariable("COMPlus_JitMinOpts")};
            File.WriteAllText(Path.Combine(output,"DONE"),FutureSampling.J(done));print(FutureSampling.J(done));return;
        }
        var quotas=new Dictionary<DecisionType,int>{{DecisionType.CardReward,3},{DecisionType.Rest,2},{DecisionType.Shop,1},{DecisionType.CardSelect,2}};
        int nodes=0,forks=0,hung=0,errors=0;var runRows=new List<object>();
        using var log=new StreamWriter(Path.Combine(output,"nodes.jsonl")){AutoFlush=true};
        foreach(string seed in arg("--seeds","AX67DW3X0K,WLHSV4VHNZ").Split(',')) {
            using var actions=new StreamWriter(Path.Combine(output,seed+".actions.jsonl"));
            D.Policy=(d,enc)=> {
                if(child) {
                    if(d.Type==DecisionType.CardSelect&&!usedSecond) {
                        if(second<0)Finish(new{status="NEED_SECONDARY",type=d.Type.ToString(),context=d.Context,count=d.Actions.Count,labels=d.Actions.Select(x=>x.Label).ToArray(),greedy=Best(Net.Forward(enc.B).Probs)});
                        if(second>=d.Actions.Count)Finish(new{status="REJECT_SECONDARY_RANGE"});
                        usedSecond=true;return second;
                    }
                    if(d.Type is DecisionType.Combat or DecisionType.Event or DecisionType.CardSelect)Finish(new{status="REJECT_NEXT_CONTEXT",type=d.Type.ToString()});
                    active=false; // no further game execution: normal builder/encoding was under guards.
                    var y=Net.Forward(enc.B);
                    Finish(new{status="PROVISIONAL_NORMAL_CALLBACK",certified=false,type=d.Type.ToString(),context=d.Context,
                        observation=enc.B.Hash().ToString(),deck=Deck(),deckChanged=sourceDeck!=Deck(),PWin=y.PWin,VReturn=y.VReturn,
                        floor=D.State.TotalFloor,gold=D.Player.Gold,hp=D.Player.Creature.CurrentHp,sourceVisible});
                }
                int greedy=Best(Net.Forward(enc.B).Probs);
                actions.WriteLine(FutureSampling.J(new{step=D.Steps,floor=D.State.TotalFloor,type=d.Type.ToString(),hash=enc.B.Hash(),action=greedy,label=d.Actions[greedy].Label}));
                if(!Scope()||!quotas.TryGetValue(d.Type,out int left)||left<=0)return greedy;
                quotas[d.Type]--;int node=++nodes;string before=FutureSampling.Digest(FutureSampling.Hidden(D));
                string visible=FutureSampling.Visible(D,d,V);string deck=Deck();
                var plans=new Queue<(int a,int b)>();
                foreach(int a in Enumerable.Range(0,d.Actions.Count).Where(x=>ActionScope(d,x)).OrderBy(x=>x==greedy?0:1).ThenBy(x=>x).Take(32))plans.Enqueue((a,-1));
                log.WriteLine(FutureSampling.J(new{kind="node",seed,node,step=D.Steps,floor=D.State.TotalFloor,type=d.Type.ToString(),context=d.Context,room=D.State.CurrentRoom!.GetType().Name,greedy,actions=d.Actions.Select((x,i)=>new{i,x.Label,type=x.Type.ToString(),inScope=ActionScope(d,i)}).ToArray(),planned=plans.Count,deck,visible}));
                while(plans.Count>0) {
                    var plan=plans.Dequeue();bool secondaryExpanded=false;
                    for(int world=0;world<2;world++) {
                        string file=Path.Combine(output,$"node{node}_a{plan.a}_b{plan.b}_w{world}.json");
                        Console.Out.Flush();int pid=fork();forks++;
                        if(pid==0) {
                            child=true;Console.SetOut(TextWriter.Null);Console.SetError(TextWriter.Null);childFile=file;second=plan.b;usedSecond=false;sourceDeck=deck;sourceVisible=visible;
                            try {
                                if(world==1)Perturb(node,world);
                                if(visible!=FutureSampling.Visible(D,d,V))Finish(new{status="REJECT_PERTURB_CHANGED_PUBLIC"});
                                active=true;return plan.a;
                            }catch(Exception e){Finish(new{status="CHILD_SETUP_ERROR",error=e.ToString()});}
                        }
                        if(pid<0){errors++;log.WriteLine(FutureSampling.J(new{kind="fork_error",node,plan.a,plan.b,world}));continue;}
                        var timer=Stopwatch.StartNew();int st=0;bool timed=false;
                        while(waitpid(pid,out st,1)==0){if(timer.Elapsed.TotalSeconds>5){kill(pid,9);waitpid(pid,out st,0);hung++;timed=true;break;}Thread.Sleep(5);}
                        string row=File.Exists(file)?File.ReadAllText(file):FutureSampling.J(new{status=timed?"TIMEOUT":"MISSING_CHILD_RESULT",exit=st});
                        if(!File.Exists(file)||st!=0)errors++;
                        log.WriteLine(FutureSampling.J(new{kind="branch",node,action=plan.a,secondary=plan.b,world,pid,seconds=timer.Elapsed.TotalSeconds,result=System.Text.Json.JsonSerializer.Deserialize<object>(row)}));
                        using var parsed=System.Text.Json.JsonDocument.Parse(row);
                        if(plan.b<0&&parsed.RootElement.GetProperty("status").GetString()=="NEED_SECONDARY") {
                            if(!secondaryExpanded){int count=parsed.RootElement.GetProperty("count").GetInt32();for(int b=0;b<Math.Min(32,count);b++)plans.Enqueue((plan.a,b));secondaryExpanded=true;}
                            break;
                        }
                    }
                }
                string after=FutureSampling.Digest(FutureSampling.Hidden(D));bool unchanged=before==after&&visible==FutureSampling.Visible(D,d,V)&&deck==Deck();
                log.WriteLine(FutureSampling.J(new{kind="parent_audit",node,unchanged}));if(!unchanged)throw new Exception("counterfactual changed parent");
                return greedy; // NEVER adopt a provisional counterfactual action.
            };
            D.StartRun(RunDriver.CharacterIndex("Ironclad"),10,seed);D.PlayToEnd();
            if(child)Finish(new{status="REJECT_NO_NORMAL_CALLBACK",error=D.Error});
            var run=new{seed,D.Won,floor=D.State.TotalFloor,D.Steps,error=D.Error};runRows.Add(run);print(FutureSampling.J(run));D.EndRun();
        }
        var result=new{status="FEASIBILITY_ONLY_GUARD_NOT_CERTIFIED",nodes,forks,hung,errors,changed=0,minutes=sw.Elapsed.TotalMinutes,runs=runRows};
        File.WriteAllText(Path.Combine(output,"DONE"),FutureSampling.J(result));print(FutureSampling.J(result));
    }
}
