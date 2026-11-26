using System.Collections;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Rooms;
using Sts2Ai.Shared.Encoding;

namespace Sts2Sim.Engine;

/// <summary>ISOLATED artificial small-pool fixtures invoking official game methods.
/// Internal cursors/deques in this file are TEST ORACLE OUTPUT ONLY, never public observations.</summary>
public static class PosteriorReferenceChecks
{
    static IEnumerable<T[]> Permutations<T>(T[] input,int pos=0) {
        if(pos==input.Length){yield return input.ToArray();yield break;}
        for(int i=pos;i<input.Length;i++){
            (input[pos],input[i])=(input[i],input[pos]);
            foreach(var p in Permutations(input,pos+1))yield return p;
            (input[pos],input[i])=(input[i],input[pos]);
        }
    }
    static string[] Names(IEnumerable<RelicModel> models)=>models.Select(r=>r.Id.Entry).ToArray();
    public static void Run(PumpContext pump,Vocab vocab,string output,Action<string> print) {
        Directory.CreateDirectory(output);if(File.Exists(Path.Combine(output,"DONE")))throw new IOException("refusing completed reference overwrite");
        var driver=new RunDriver(pump,vocab);driver.StartRun(0,10,"AX67DW3X0K");
        using var traces=new StreamWriter(Path.Combine(output,"official_traces.jsonl"));
        int eventRows=0,relicRows=0,probeMutations=0;
        var state=driver.State;var visited=(HashSet<ModelId>)FutureSampling.Field(typeof(RunState),"_visitedEventIds").GetValue(state)!;
        var oldVisited=visited.ToArray();int oldGold=driver.Player.Gold;
        var gold=driver.Player.GetType().GetProperty("Gold")!;
        EventModel[] epool={ModelDb.Event<WhisperingHollow>(),ModelDb.Event<EndlessConveyor>(),ModelDb.Event<TrashHeap>()};
        foreach(string name in new[]{"event_hidden_skip_two_steps","event_cycle_exhausted","event_public_initial_advance","event_public_interleaved_advance","event_public_advance_cycle"})
        foreach(var permutation in Permutations(epool.ToArray())) {
            visited.Clear();var rs=new RoomSet();rs.events.AddRange(permutation);
            var ops=new List<object>();var observations=new List<object>();int knownAdvances=0;
            for(int step=0;step<(name is "event_cycle_exhausted" or "event_public_advance_cycle"?4:2);step++) {
                // Synthetic publicly announced primary non-queue Event visits, using official cursor update.
                int advance=(name is "event_public_initial_advance" or "event_public_advance_cycle")&&step==0?1:
                    name=="event_public_interleaved_advance"&&step==1?1:
                    name=="event_public_advance_cycle"&&step==2?1:0;
                for(int j=0;j<advance;j++){rs.MarkVisited(RoomType.Event);knownAdvances++;}
                gold.SetValue(driver.Player,step==0?50:150);
                var allowed=epool.Where(e=>e.IsAllowed(state)).Select(e=>e.Id.Entry).ToArray();
                ops.Add(new{kind="event_draw",allowed,publicGold=driver.Player.Gold,knownAdvances});
                rs.EnsureNextEventIsValid(state);var selected=rs.NextEvent;
                state.AddVisitedEvent(selected);rs.MarkVisited(RoomType.Event);
                observations.Add(new{selected=selected.Id.Entry,cursor=rs.eventsVisited,visited=visited.Select(v=>v.Entry).Order().ToArray()});
            }
            traces.WriteLine(FutureSampling.J(new{kernel="event",name,pool=epool.Select(e=>e.Id.Entry),initialOrder=permutation.Select(e=>e.Id.Entry),operations=ops,observations,
                visibility="INTERNAL_SYNTHETIC_REFERENCE_NOT_PUBLIC_LEDGER"}));eventRows++;
        }
        visited.Clear();foreach(var id in oldVisited)visited.Add(id);gold.SetValue(driver.Player,oldGold);
        // Explicit scalar boundary fixture: floor41, where Girya is disallowed.
        // This is not asserted to be a legally played full run.
        int cumulative=0;
        for(int act=0;act<3;act++) {
            state.CurrentActIndex=act;cumulative+=act<2?15:11;
            while(state.TotalFloor<cumulative)state.AppendToMapPointHistory(MegaCrit.Sts2.Core.Map.MapPointType.Monster,RoomType.Monster,null);
        }
        var excluded=ModelDb.Relic<Girya>();
        if(state.TotalFloor!=41 || excluded.Rarity is not (RelicRarity.Common or RelicRarity.Uncommon or RelicRarity.Rare or RelicRarity.Shop))throw new Exception($"normal-rarity fixture required; actual floor={state.TotalFloor} rarity={excluded.Rarity}");
        var plain=ModelDb.AllRelics.Where(r=>r.Rarity==excluded.Rarity&&r.GetType().GetMethod(nameof(RelicModel.IsAllowed))!.DeclaringType==typeof(RelicModel)).OrderBy(r=>r.Id.Entry).Take(3).ToArray();
        if(plain.Length!=3 || excluded.IsAllowed(state))throw new Exception("synthetic fixture prerequisite failed");
        foreach(string name in new[]{"filtered_front","filtered_front_back","empty_filter","remove_then_draw","deterministic_refresh","remove_all_then_refresh","prune","probe_prunes","refresh_and_prune"}) {
            bool prune=name is "prune" or "probe_prunes" or "refresh_and_prune";
            var pool=prune?plain.Concat(new[]{excluded}).ToArray():plain;
            bool refresh=name is "deterministic_refresh" or "remove_all_then_refresh" or "refresh_and_prune";
            foreach(var permutation in Permutations(pool.ToArray())) {
                var bag=new RelicGrabBag(refresh);bag.Populate(pool,new Rng(17));
                var deques=(IDictionary)FutureSampling.Field(typeof(RelicGrabBag),"_deques").GetValue(bag)!;
                var live=(List<RelicModel>)deques[excluded.Rarity]!;live.Clear();live.AddRange(permutation);
                var operations=new List<object>();var observations=new List<object>();
                void Remove(IEnumerable<RelicModel> which) {
                    var x=which.ToArray();operations.Add(new{kind="remove",ids=Names(x)});
                    foreach(var relic in x)bag.Remove(relic);
                    observations.Add(new{selected=(string?)null,remaining=Names(live)});
                }
                void Pull(string side,IEnumerable<RelicModel> choices) {
                    var eligible=choices.ToArray();var allowed=pool.Where(r=>r.IsAllowed(state)).ToArray();
                    operations.Add(new{kind="draw",side,eligible=Names(eligible),allowed=Names(allowed)});
                    RelicModel? x=side=="front"?bag.PullFromFront(excluded.Rarity,r=>eligible.Contains(r),state):bag.PullFromBack(excluded.Rarity,r=>eligible.Contains(r),state);
                    observations.Add(new{selected=x?.Id.Entry,remaining=Names(live)});
                }
                if(name=="probe_prunes") {
                    operations.Add(new{kind="probe",allowed=Names(pool.Where(r=>r.IsAllowed(state)))});
                    var before=Names(live);bool available=bag.HasAvailableRelics(state);
                    if(!before.SequenceEqual(Names(live)))probeMutations++;
                    observations.Add(new{selected=(string?)null,available,remaining=Names(live)});
                }
                if(name=="remove_then_draw")Remove(new[]{plain[0]});
                if(name=="remove_all_then_refresh")Remove(pool);
                if(name=="empty_filter")Pull("front",Array.Empty<RelicModel>());
                if(name is "filtered_front" or "filtered_front_back")Pull("front",plain.Take(2));
                else Pull("front",pool);
                if(name=="filtered_front_back")Pull("back",plain.Skip(1));
                if(name=="deterministic_refresh" || name=="refresh_and_prune")for(int i=0;i<4;i++)Pull("front",pool);
                traces.WriteLine(FutureSampling.J(new{kernel="relic",name,pool=Names(pool),originalRefreshOrder=Names(pool),initialOrder=Names(permutation),refresh,
                    operations,observations,visibility="INTERNAL_SYNTHETIC_REFERENCE_NOT_PUBLIC_LEDGER"}));relicRows++;
            }
        }
        driver.EndRun();
        string result=FutureSampling.J(new{status="OFFICIAL_SMALL_POOL_REFERENCE_ONLY",eventRows,relicRows,probeMutations,loadedGameMods=MegaCrit.Sts2.Core.Modding.ModManager.GetLoadedMods().Count(),
            testMode=MegaCrit.Sts2.Core.TestSupport.TestMode.IsOn,forcedTutorial=RunManager.Instance.ForceDiscoveryOrderModifications,
            scope="single relic rarity, no multiplayer fallback/cross-bag coupling; three public-scalar event predicates; not full run posterior"});
        File.WriteAllText(Path.Combine(output,"DONE"),result);print(result);
    }
}
