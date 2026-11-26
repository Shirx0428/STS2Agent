using System.Diagnostics;
using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Timeline.Epochs;
using Sts2Ai.Shared.Decisions;
using Sts2Ai.Shared.Encoding;
using Sts2Ai.Shared.Inference;

namespace Sts2Sim.Engine;

/// <summary>Read-only, PARTIAL public observation ledger. Never logs hidden event cursors,
/// skipped IDs, bag contents, draw-return values, or RNG seeds as public observations.
/// Unknown eligibility is explicit. NOT connected to rollout/search.</summary>
public sealed class PublicObservationLedger : IDisposable
{
    static PublicObservationLedger? Active;
    readonly RunDriver driver;
    readonly bool verifyPredicates;
    readonly string directory;
    readonly StreamWriter ledger,audit;
    readonly Harmony harmony=new("sts2ai.sampling.publicledger.stage2");
    readonly HashSet<string> seenPublicEvents=new();
    readonly Dictionary<int,int> knownNonQueueAdvances=new();
    readonly HashSet<int> unsupportedNonQueueContexts=new();
    Dictionary<string,int> previousRelics=new();
    object? pending;
    HashSet<string>? pendingPool;
    int sequence;
    public int Pulls,Reveals,AuditFailures,UnknownEligibility;
    public PublicObservationLedger(RunDriver driver,string directory,bool verifyPredicates=false) {
        this.driver=driver;this.directory=directory;this.verifyPredicates=verifyPredicates;Directory.CreateDirectory(directory);
        ledger=new(Path.Combine(directory,"public.jsonl")){AutoFlush=true};
        audit=new(Path.Combine(directory,"observer_audit.jsonl")){AutoFlush=true};
        if(Active!=null)throw new InvalidOperationException("one ledger per process");Active=this;
        harmony.Patch(AccessTools.Method(typeof(ActModel),nameof(ActModel.PullNextEvent)),prefix:new HarmonyMethod(typeof(PublicObservationLedger),nameof(BeforePull)));
        RunManager.Instance.RoomEntered+=OnRoomEntered;
    }
    void Emit(object o)=>ledger.WriteLine(FutureSampling.J(o));
    // Hidden-state checksum is confined to a separate invariance audit. No hidden value
    // or hash enters the PUBLIC ledger, eligibility decision, policy, or posterior input.
    string AuditHash()=>FutureSampling.Digest(new{hidden=FutureSampling.Hidden(driver),odds=FutureSampling.AliasAudit(driver)});
    void Audit(string boundary,string before) {
        bool unchanged=before==AuditHash();if(!unchanged)AuditFailures++;
        audit.WriteLine(FutureSampling.J(new{boundary,unchanged}));
    }
    public static (bool? allowed,string basis) PublicEligibility(EventModel e,RunState s) {
        // Never call arbitrary IsAllowed: LuminousChoir can prune/refresh a hidden relic bag.
        if(!AuditedEventPredicates.PublicRuleDomainPinned)return(null,"UNSUPPORTED_unpinned_game_assembly_or_loaded_mods");
        var additional=AuditedEventPredicates.Additional(e,s);if(additional.handled)return(additional.value,additional.basis);
        if(e.GetType().GetMethod(nameof(EventModel.IsAllowed))!.DeclaringType==typeof(EventModel))return(true,"base_IsAllowed_true");
        bool All(Func<MegaCrit.Sts2.Core.Entities.Players.Player,bool> p)=>s.Players.All(p);
        bool? value=e.GetType().Name switch {
            "DollRoom"=>s.CurrentActIndex==1,
            "TheFutureOfPotions"=>All(p=>p.Potions.Count()>=2),
            "TeaMaster"=>s.CurrentActIndex<2&&All(p=>p.Gold>=150),
            "BrainLeech" or "RoomFullOfCheese"=>s.CurrentActIndex<2,
            "PotionCourier" or "Symbiote"=>s.CurrentActIndex>0,
            "WhisperingHollow"=>All(p=>p.Gold>=44),
            "TrashHeap"=>All(p=>p.Creature.CurrentHp>5),
            "RoundTeaParty"=>All(p=>p.Creature.CurrentHp>=12),
            "UnrestSite"=>All(p=>(decimal)p.Creature.CurrentHp<=(decimal)p.Creature.MaxHp*.70m),
            "WaterloggedScriptorium"=>All(p=>p.Gold>=55),
            "EndlessConveyor"=>All(p=>p.Gold>=120),
            "PunchOff"=>s.TotalFloor>=6,
            "LuminousChoir" when s.Players.Any(p=>p.Gold<149)=>false,
            "DenseVegetation"=>s.Players.Count==1||All(p=>p.Creature.CurrentHp>8),
            _=>null
        };
        return(value,value==null?"UNSUPPORTED_predicate_not_in_public_pure_whitelist":"v0.107.1_audited_public_scalar_rule");
    }
    static List<EventModel> PublicPool(ActModel act,RunState s) {
        var pool=act.AllEvents.Concat(ModelDb.AllSharedEvents).ToList();
        if(!s.UnlockState.IsEpochRevealed<Event1Epoch>())pool.RemoveAll(e=>Event1Epoch.Events.Any(x=>x.Id==e.Id));
        if(!s.UnlockState.IsEpochRevealed<Event2Epoch>())pool.RemoveAll(e=>Event2Epoch.Events.Any(x=>x.Id==e.Id));
        if(!s.UnlockState.IsEpochRevealed<Event3Epoch>())pool.RemoveAll(e=>Event3Epoch.Events.Any(x=>x.Id==e.Id));
        return pool;
    }
    static void BeforePull(ActModel __instance,RunState runState) {
        var a=Active;if(a==null)return;
        string before=a.AuditHash();
        var pool=PublicPool(__instance,runState);a.pendingPool=pool.Select(x=>x.Id.Entry).ToHashSet();
        var eligible=pool.Select(e=>{
            var x=PublicEligibility(e,runState);
            bool? allowed=a.seenPublicEvents.Contains(e.Id.Entry)?false:x.allowed;
            return new{id=e.Id.Entry,allowed,basis=a.seenPublicEvents.Contains(e.Id.Entry)?"already_publicly_seen":x.basis};
        }).ToArray();
        int unknown=eligible.Count(x=>x.allowed==null);a.UnknownEligibility+=unknown;a.Pulls++;
        var blockers=AuditedEventPredicates.SamplingDomainBlockers(runState).ToList();
        if(a.unsupportedNonQueueContexts.Contains(runState.CurrentActIndex))blockers.Add("unsupported_nonqueue_visit_context");
        a.pending=new{sequence=a.sequence++,act=runState.CurrentActIndex,floor=runState.TotalFloor,
            origin="before_public_event_pull_no_cursor_or_result_read",pool=pool.Select(e=>e.Id.Entry).ToArray(),eligible,
            unknown,eligibilityTableComplete=unknown==0,eventSamplingDomainBlockers=blockers.ToArray(),
            publicKnownNonQueueAdvances=a.knownNonQueueAdvances.GetValueOrDefault(runState.CurrentActIndex),
            eventComponentRequestSupported=unknown==0&&blockers.Count==0,
            publicPlayers=runState.Players.Select(p=>new{p.Gold,hp=p.Creature.CurrentHp,maxHp=p.Creature.MaxHp,
                potions=p.Potions.Select(x=>x.Id.Entry).ToArray(),relics=p.Relics.Select(x=>x.Id.Entry).ToArray(),deck=p.Deck.Cards.Select(c=>c.Id.Entry).ToArray()}).ToArray(),
            visitedPublic=a.seenPublicEvents.Order().ToArray()};
        if(a.verifyPredicates) {
            var check=EventPredicateForkChecks.Check(a.driver,Path.Combine(a.directory,"private_predicate_truth"),a.Pulls);
            a.audit.WriteLine(FutureSampling.J(new{boundary="isolated_official_predicate_check",check}));
        }
        a.Audit("before_event_pull_observer",before);
    }
    void OnRoomEntered() {
        if(driver.State.CurrentRoom is not EventRoom er)return;
        string before=AuditHash();string id=er.CanonicalEvent.Id.Entry;Reveals++;
        bool nonQueue=pending==null;
        bool knownNonQueue=nonQueue&&(er.CanonicalEvent is AncientEventModel || er.CanonicalEvent.GetType().Name=="Neow");
        bool knownAdvance=knownNonQueue&&driver.State.CurrentRoomCount==1&&!er.IsPreFinished;
        if(knownAdvance)knownNonQueueAdvances[driver.State.CurrentActIndex]=knownNonQueueAdvances.GetValueOrDefault(driver.State.CurrentActIndex)+1;
        if(nonQueue&&!knownAdvance)unsupportedNonQueueContexts.Add(driver.State.CurrentActIndex);
        Emit(new{kind="event_revealed",id,act=driver.State.CurrentActIndex,floor=driver.State.TotalFloor,
            knownNonQueueCursorAdvance=knownAdvance,
            advanceRule=knownAdvance?"public_primary_Neow_or_Ancient_Event_visit_marks_Event_queue_once":"not_asserted",
            origin=pending==null?"ancient_start_or_unmatched_NOT_assumed_queue_draw":"matched_pending_event_pull",
            observedInGeneratedPool=pendingPool?.Contains(id),request=pending,
            evidence="RoomEntered after event room displayed; no PullNextEvent result/cursor observed"});
        seenPublicEvents.Add(id);pending=null;pendingPool=null;
        Audit("event_reveal_observer",before);
    }
    public void Decision(Decision d) {
        string before=AuditHash();
        var counts=driver.Player.Relics.GroupBy(r=>r.Id.Entry).ToDictionary(g=>g.Key,g=>g.Count());
        var added=counts.Where(p=>p.Value>previousRelics.GetValueOrDefault(p.Key)).ToDictionary(p=>p.Key,p=>p.Value-previousRelics.GetValueOrDefault(p.Key));
        var removed=previousRelics.Where(p=>p.Value>counts.GetValueOrDefault(p.Key)).ToDictionary(p=>p.Key,p=>p.Value-counts.GetValueOrDefault(p.Key));
        Emit(new{kind="public_decision",act=driver.State.CurrentActIndex,floor=driver.State.TotalFloor,type=d.Type.ToString(),
            visibleLegalActions=d.Actions.Select(a=>new{a.Label,type=a.Type.ToString()}),
            driver.Player.Gold,hp=driver.Player.Creature.CurrentHp,relics=counts,addedRelics=added,removedRelics=removed,
            acquisitionSource="NOT_inferred_from_hidden_bag_draws",bagOperationLedgerComplete=false});
        previousRelics=counts;Audit("decision_observer",before);
    }
    public void Dispose() {
        RunManager.Instance.RoomEntered-=OnRoomEntered;harmony.Unpatch(AccessTools.Method(typeof(ActModel),nameof(ActModel.PullNextEvent)),HarmonyPatchType.Prefix,harmony.Id);Active=null;ledger.Dispose();audit.Dispose();
    }
}

public static class PublicLedgerChecks
{
    static int Argmax(float[] p){int b=0;for(int i=1;i<p.Length;i++)if(p[i]>p[b])b=i;return b;}
    public static void Run(Func<string,string,string> arg,PumpContext pump,Vocab vocab,Action<string> print) {
        Searcher.EnsureForkSafe();
        bool enabled=arg("--ledger-enabled","1")=="1";
        string output=arg("--ledger-out","eval/stratsearch/sampling_fix/stage2/ledger_on");
        Directory.CreateDirectory(output);if(File.Exists(Path.Combine(output,"DONE")))throw new IOException("refusing completed ledger overwrite");
        var net=new PolicyNet(arg("--model","weights/ironclad.bin"));StateEncoder.EncodeAllies|=net.EncodeAllies;
        var rows=new List<object>();var timer=Stopwatch.StartNew();
        var driver=new RunDriver(pump,vocab); // one selector registration, reset via StartRun per seed
        foreach(string seed in arg("--seeds","AX67DW3X0K,WLHSV4VHNZ").Split(',')) {
            string dir=Path.Combine(output,seed);Directory.CreateDirectory(dir);
            PublicObservationLedger? ledger=enabled?new(driver,dir,arg("--predicate-fork-check","0")=="1"):null;
            using var trace=new StreamWriter(Path.Combine(dir,"actions.jsonl"));
            driver.Policy=(d,enc)=>{
                ulong hash=enc.B.Hash();int action=Argmax(net.Forward(enc.B).Probs);
                if(d.Type!=DecisionType.Combat)ledger?.Decision(d);
                trace.WriteLine(FutureSampling.J(new{step=driver.Steps,floor=driver.State.TotalFloor,type=d.Type.ToString(),hash,action,label=d.Actions[action].Label}));
                if(hash!=enc.B.Hash())throw new Exception("ledger mutated cached observation");return action;
            };
            driver.StartRun(RunDriver.CharacterIndex("ironclad"),10,seed);driver.PlayToEnd();
            var row=new{seed,driver.Won,floor=driver.State.TotalFloor,driver.Steps,error=driver.Error,
                pulls=ledger?.Pulls,reveals=ledger?.Reveals,auditFailures=ledger?.AuditFailures,unknownEligibility=ledger?.UnknownEligibility};
            rows.Add(row);print(FutureSampling.J(row));ledger?.Dispose();driver.EndRun();
        }
        string json=FutureSampling.J(new{status="PUBLIC_PARTIAL_LEDGER_ONLY_NOT_FULL_POSTERIOR",enabled,rows,minutes=timer.Elapsed.TotalMinutes});
        File.WriteAllText(Path.Combine(output,"DONE"),json);print(json);
    }
}
