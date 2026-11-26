using System.Collections;
using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Combat;
using Sts2Ai.Shared.Decisions;
using Sts2Ai.Shared.Encoding;
using Sts2Ai.Shared.Inference;

namespace Sts2Sim.Engine;

/// <summary>PARTIAL sampler components, NOT a full conditional future sampler.
/// Events, relic posteriors, ancient allocation and cached per-event outcomes are unresolved.
/// Only used by isolated tests; it MUST NOT enable strategic search.</summary>
public static class FutureSampling
{
    const BindingFlags F=BindingFlags.Instance|BindingFlags.Public|BindingFlags.NonPublic;
    public static FieldInfo Field(Type t,string name) {
        for(Type? q=t;q!=null;q=q.BaseType) {
            var f=q.GetField(name,F|BindingFlags.DeclaredOnly); if(f!=null)return f;
        }
        throw new MissingFieldException(t.FullName,name);
    }
    static object Value(object o,string name)=>Field(o.GetType(),name).GetValue(o)!;
    public static string J(object? o)=>JsonSerializer.Serialize(o);
    static uint Hash(string s) {uint h=2166136261;foreach(char c in s)h=(h^c)*16777619;return h;}
    public static string Digest(object? x)=>Convert.ToHexString(SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(J(x))));

    // Mutate the existing Rng object, not its dictionary reference: all captured aliases
    // (AbstractOdds, treasure synchronizer) must see the new generator too.
    public static void ResetSet(object set,string key,uint? playerSeed=null) {
        object fresh=set is RunRngSet ? new RunRngSet(key) : set is PlayerRngSet ? new PlayerRngSet(playerSeed??Hash(key)) : throw new ArgumentException("Unsupported RNG set");
        var old=(IDictionary)Value(set,"_rngs");var src=(IDictionary)Value(fresh,"_rngs");
        if(old.Count!=src.Count || old.Keys.Cast<object>().Any(k=>!src.Contains(k))) throw new InvalidOperationException("RNG stream inventory mismatch");
        var fields=typeof(Rng).GetFields(F);
        if(fields.Length!=3 || !fields.Any(f=>f.Name=="_random")) throw new InvalidOperationException("Unknown Rng layout; refusing partial reset");
        foreach(DictionaryEntry e in src) {
            var dst=(Rng)old[e.Key]!;
            foreach(var f in fields) f.SetValue(dst,f.GetValue(e.Value));
        }
        Field(set.GetType(),"<Seed>k__BackingField").SetValue(set,Value(fresh,"<Seed>k__BackingField"));
        if(set is RunRngSet) Field(set.GetType(),"<StringSeed>k__BackingField").SetValue(set,key);
    }
    public static void ResetRunAndPlayers(RunDriver d,string key) {
        ResetSet(d.State.Rng,key);
        foreach(var player in d.State.Players)
            ResetSet(player.PlayerRng,key,unchecked(d.State.Rng.Seed+(uint)d.State.GetPlayerSlotIndex(player)));
    }
    public static object AliasAudit(RunDriver d) {
        var pr=d.Player.PlayerRng;var po=d.Player.PlayerOdds;
        return new {
            card=ReferenceEquals(Value(po.CardRarity,"_rng"),pr.Rewards),
            potion=ReferenceEquals(Value(po.PotionReward,"_rng"),pr.Rewards),
            unknown=ReferenceEquals(Value(d.State.Odds.UnknownMapPoint,"_rng"),d.State.Rng.UnknownMapPoint),
            odds=d.Player.PlayerOdds.ToSerializable(),runOdds=d.State.Odds.ToSerializable(),
            cardSeed=((Rng)Value(po.CardRarity,"_rng")).Seed,rewardsSeed=pr.Rewards.Seed,
            unknownSeed=((Rng)Value(d.State.Odds.UnknownMapPoint,"_rng")).Seed,
            runUnknownSeed=d.State.Rng.UnknownMapPoint.Seed,
            officialPlayerSeedCoupling=d.Player.PlayerRng.Seed==unchecked(d.State.Rng.Seed+(uint)d.State.GetPlayerSlotIndex(d.Player))
        };
    }
    // Conditional encounter continuation under the official equal-weight draw law.
    // A prefix identifies the remaining bag exactly. Each legal next encounter is uniform
    // over non-repeating tags/ID; if none eligible, uniform over entire remaining bag.
    // Separate weak/regular bags and refill boundary match ActModel.GenerateRooms.
    public static List<EncounterModel> Continue(IReadOnlyList<EncounterModel> prefix,int total,int weak,
        IEnumerable<EncounterModel> weakPool,IEnumerable<EncounterModel> regularPool,Rng rng) {
        var output=new List<EncounterModel>();var bag=new List<EncounterModel>();
        for(int i=0;i<total;i++) {
            if(i==weak)bag.Clear();
            if(bag.Count==0)bag.AddRange(i<weak?weakPool:regularPool);
            if(bag.Count==0)throw new InvalidOperationException("Empty encounter source");
            var last=output.LastOrDefault();
            var allowed=bag.Where(e=>!e.SharesTagsWith(last) && e!=last).ToList();
            if(allowed.Count==0)allowed=bag.ToList();
            EncounterModel chosen;
            if(i<prefix.Count) {
                chosen=allowed.SingleOrDefault(e=>e.Id==prefix[i].Id)??throw new InvalidOperationException("Observed prefix violates generation constraints at "+i);
            } else chosen=allowed[rng.NextInt(allowed.Count)];
            output.Add(chosen);bag.Remove(chosen);
        }
        return output;
    }
    public static object EncounterComponents(RunDriver d,string key) {
        var report=new List<object>();
        // Only current/future acts. Completed acts and public bosses/maps/ancients untouched.
        for(int ai=d.State.CurrentActIndex;ai<d.State.Acts.Count;ai++) {
            var act=d.State.Acts[ai];var rooms=(RoomSet)Value(act,"_rooms");
            int weak=(int)act.GetType().GetProperty("NumberOfWeakEncounters",F)!.GetValue(act)!;
            foreach(bool elite in new[]{false,true}) {
                var list=elite?rooms.eliteEncounters:rooms.normalEncounters;
                int seen=elite?rooms.eliteEncountersVisited:rooms.normalEncountersVisited;
                // Lists are cyclic. Once all entries observed, no unseen order remains.
                int prefix=Math.Min(seen,list.Count);
                var old=list.ToArray();
                // A visited counter alone is NOT evidence of what was observed: explicit
                // encounter overrides can advance it. Require actual primary-room history.
                var observed=ai<d.State.MapPointHistory.Count
                    ? d.State.MapPointHistory[ai].Select(h=>h.Rooms.FirstOrDefault())
                        .Where(h=>h!=null && h.RoomType==(elite?RoomType.Elite:RoomType.Monster))
                        .Select(h=>h!.ModelId).ToArray()
                    : Array.Empty<ModelId?>();
                if(observed.Length!=seen || (seen>0 && old.Length==0) ||
                    observed.Where((id,i)=>id==null || id!=old[i%old.Length].Id).Any())
                    throw new InvalidOperationException("Unsupported encounter history/override: prefix is not proven public");
                var sampled=Continue(old.Take(prefix).ToArray(),old.Length,elite?0:weak,
                    elite?act.AllEliteEncounters:act.AllWeakEncounters,
                    elite?act.AllEliteEncounters:act.AllRegularEncounters,new Rng(Hash(key+"/enc/"+ai+"/"+elite)));
                if(!old.Take(prefix).Select(x=>x.Id).SequenceEqual(sampled.Take(prefix).Select(x=>x.Id)))throw new Exception("History changed");
                // Replaying the entire sampled list verifies every refill/tag/fallback transition.
                Continue(sampled,sampled.Count,elite?0:weak,elite?act.AllEliteEncounters:act.AllWeakEncounters,
                    elite?act.AllEliteEncounters:act.AllRegularEncounters,new Rng(0));
                list.Clear();list.AddRange(sampled);
                report.Add(new{act=ai,elite,seen,prefix,historyPreserved=true,publicPrefixVerified=true,observedIds=observed.Select(id=>id!.Entry),legal=true,
                    oldSuffix=Digest(old.Skip(prefix).Select(x=>x.Id.Entry)),newSuffix=Digest(sampled.Skip(prefix).Select(x=>x.Id.Entry)),
                    ids=sampled.Select(x=>x.Id.Entry)});
            }
        }
        return report;
    }
    public static object Hidden(RunDriver d) {
        return new {seed=d.State.Rng.Seed,playerSeed=d.Player.PlayerRng.Seed,
            run=d.State.Rng.ToSerializable(),player=d.Player.PlayerRng.ToSerializable(),
            acts=d.State.Acts.Select(a=>((RoomSet)Value(a,"_rooms")).ToSave()),
            shared=d.State.SharedRelicGrabBag.ToSerializable(),relics=d.Player.RelicGrabBag.ToSerializable()};
    }
    public static string Visible(RunDriver d,Decision decision,Vocab vocab) {
        // Re-encode from live state, not from the cached callback buffer. Includes public history.
        var enc=new StateEncoder(vocab);
        enc.EncodeState(d.State,d.Player,decision.Type,(RunHistorySummary)Value(d,"_history"));
        return Digest(new {hash=enc.B.Hash(),actions=decision.Actions.Select(a=>new{a.Label,a.Type,a.Vocab,a.Aux,a.Index}),
            map=d.State.Map.ToString(),boss=((RoomSet)Value(d.State.Act,"_rooms")).Boss.Id.Entry,
            currentRoom=d.State.CurrentRoom?.ModelId?.ToString(),
            // Known selected encounter/event itself is separate from future queues.
            deck=d.Player.Deck.Cards.Select(c=>new{id=c.Id.Entry,up=c.CurrentUpgradeLevel}),
            relics=d.Player.Relics.Select(r=>r.Id.Entry),d.Player.Gold});
    }
}

/// <summary>Fork-only component checks. NOT win-rate validation or full sampler certification.</summary>
public static class SamplingChecks
{
    [DllImport("libc")]static extern int fork();
    [DllImport("libc")]static extern int waitpid(int pid,out int status,int options);
    [DllImport("libc")]static extern int kill(int pid,int signal);
    [DllImport("libc")]static extern void _exit(int status);
    static int Argmax(float[] p) {int b=0;for(int i=1;i<p.Length;i++)if(p[i]>p[b])b=i;return b;}
    public static void Run(Func<string,string,string> arg,PumpContext pump,Vocab vocab,Action<string> print) {
        Searcher.EnsureForkSafe();
        var net=new PolicyNet(arg("--model","weights/ironclad.bin"));StateEncoder.EncodeAllies|=net.EncodeAllies;
        string root=arg("--sampling-out","eval/stratsearch/sampling_fix/checks");Directory.CreateDirectory(root);
        string[] seeds=arg("--seeds","AX67DW3X0K,WLHSV4VHNZ").Split(',');
        int maxNodes=int.Parse(arg("--nodes","3")),timeout=int.Parse(arg("--probe-timeout","60"));
        int probeSamples=Math.Clamp(int.Parse(arg("--probe-samples","3")),1,8);
        bool isChild=false;string childPath="";object? childProbe=null;int childStartAct=-1,childStartCombats=0;
        int nodes=0,hung=0,errors=0;
        var watch=Stopwatch.StartNew();
        foreach(var seed in seeds) {
            var driver=new RunDriver(pump,vocab);var acts=new HashSet<int>();
            driver.Policy=(d,enc)=>{
                int greedy=Argmax(net.Forward(enc.B).Probs);
                if(isChild)return greedy;
                if(nodes>=maxNodes || driver.State.TotalFloor<8 || acts.Contains(driver.State.CurrentActIndex) ||
                    CombatManager.Instance.IsInProgress || d.Type is not (DecisionType.CardReward or DecisionType.Shop or DecisionType.Rest or DecisionType.CardSelect))return greedy;
                acts.Add(driver.State.CurrentActIndex);int node=nodes++;
                string visible=FutureSampling.Visible(driver,d,vocab),hidden=FutureSampling.Digest(FutureSampling.Hidden(driver));
                File.WriteAllText(Path.Combine(root,$"node{node}.json"),FutureSampling.J(new{node,seed,floor=driver.State.TotalFloor,type=d.Type.ToString(),visible,hidden,aliases=FutureSampling.AliasAudit(driver)}));
                // Three common random keys, two candidates. Identical pre-action samples per key;
                // each fork continues on the selected candidate then greedy to run termination.
                for(int j=0;j<probeSamples;j++)for(int c=0;c<2;c++) {
                    int pid=fork();if(pid<0)throw new Exception("fork failed");
                    if(pid==0) {
                        isChild=true;Console.SetOut(TextWriter.Null);Console.SetError(TextWriter.Null);
                        childPath=Path.Combine(root,$"node{node}_j{j}_c{c}.json");
                        childStartAct=driver.State.CurrentActIndex;childStartCombats=driver.CombatsWon;
                        try {
                            var before=FutureSampling.AliasAudit(driver);
                            FutureSampling.ResetRunAndPlayers(driver,$"sampling_component_{node}_{j}");
                            var encounters=FutureSampling.EncounterComponents(driver,$"sampling_component_{node}_{j}");
                            string afterVisible=FutureSampling.Visible(driver,d,vocab);
                            var order=Enumerable.Range(0,d.Actions.Count).OrderByDescending(i=>net.Forward(enc.B).Probs[i]).ToArray();
                            int action=order[Math.Min(c,order.Length-1)];
                            childProbe=new{node,j,c,action,label=d.Actions[action].Label,seed,visibleUnchanged=visible==afterVisible,
                                beforeVisible=visible,afterVisible,beforeAliases=before,afterAliases=FutureSampling.AliasAudit(driver),
                                encounters,hiddenHash=FutureSampling.Digest(FutureSampling.Hidden(driver)),
                                status="PARTIAL_NOT_FAIR_FULL_RUN_SAMPLER"};
                            File.WriteAllText(childPath+".started",FutureSampling.J(childProbe));
                            return action;
                        } catch(Exception ex) {
                            File.WriteAllText(childPath,FutureSampling.J(new{node,j,c,error=ex.ToString()}));_exit(250);
                        }
                    }
                    var timer=Stopwatch.StartNew();int status=0;
                    while(waitpid(pid,out status,1)==0) {
                        if(timer.Elapsed.TotalSeconds>timeout) {kill(pid,9);waitpid(pid,out status,0);hung++;break;}
                        Thread.Sleep(20);
                    }
                    if(status!=0)errors++;
                }
                bool parentUnchanged=visible==FutureSampling.Visible(driver,d,vocab)&&hidden==FutureSampling.Digest(FutureSampling.Hidden(driver));
                File.WriteAllText(Path.Combine(root,$"node{node}_parent.json"),FutureSampling.J(new{node,parentUnchanged}));
                if(!parentUnchanged)throw new Exception("Parent mutated by probes");
                print($"sampling node={node} seed={seed} F{driver.State.TotalFloor} type={d.Type} parentUnchanged={parentUnchanged} elapsed={watch.Elapsed.TotalMinutes:F2}min");
                return greedy;
            };
            try {driver.StartRun(RunDriver.CharacterIndex("ironclad"),10,seed);driver.PlayToEnd();}
            catch(Exception ex) {
                if(isChild){File.WriteAllText(childPath,FutureSampling.J(new{probe=childProbe,error=ex.ToString()}));_exit(250);}throw;
            }
            if(isChild) {
                File.WriteAllText(childPath,FutureSampling.J(new{probe=childProbe,engineWon=driver.Won,floor=driver.State.TotalFloor,
                    act=driver.State.CurrentActIndex,combatsAfterProbe=driver.CombatsWon-childStartCombats,
                    crossedAct=driver.State.CurrentActIndex>childStartAct,hp=driver.Player.Creature.CurrentHp,error=driver.Error}));
                _exit(driver.Error==null?0:250);
            }
            print($"sampling parent seed={seed} won={driver.Won} floor={driver.State.TotalFloor} steps={driver.Steps} error={driver.Error??"-"}");
            driver.EndRun();
            if(nodes>=maxNodes)break;
        }
        var summary=new{status="COMPONENT_TESTS_ONLY_FULL_SAMPLER_NOT_PASSED",nodes,hung,errors,minutes=watch.Elapsed.TotalMinutes};
        File.WriteAllText(Path.Combine(root,"DONE"),FutureSampling.J(summary));print(FutureSampling.J(summary));
    }
}
