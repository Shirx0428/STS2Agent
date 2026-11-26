using System.Collections;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Odds;

namespace Sts2Sim.Engine;

public static class SamplingUnitChecks {
    static object V(object o,string n)=>FutureSampling.Field(o.GetType(),n).GetValue(o)!;
    public static void Run(string output,Action<string> print) {
        var rows=new List<object>();
        var run=new RunRngSet("base");var odds=new RunOddsSet(run.UnknownMapPoint);
        var oldRng=(Rng)V(odds.UnknownMapPoint,"_rng");uint oldSeed=oldRng.Seed;
        odds.UnknownMapPoint.MonsterOdds=.27f;odds.UnknownMapPoint.ShopOdds=.11f;
        // Reproduce old bug on isolated disposable state, not on actual run.
        Diagnose.Reroll(run,"changed");
        bool oldBug=!ReferenceEquals(oldRng,run.UnknownMapPoint)&&oldRng.Seed==oldSeed;
        rows.Add(new{test="old_run_dictionary_replacement_leaks_captured_RNG",pass=oldBug});
        var p=new PlayerRngSet(37);var po=new PlayerOddsSet(p);
        var prior=(Rng)V(po.CardRarity,"_rng");
        var fresh=new PlayerRngSet(91);
        var dst=(IDictionary)V(p,"_rngs");var src=(IDictionary)V(fresh,"_rngs");
        foreach(DictionaryEntry e in src)dst[e.Key]=e.Value;
        rows.Add(new{test="old_player_dictionary_replacement_leaks_captured_RNG",pass=!ReferenceEquals(prior,p.Rewards)&&ReferenceEquals(prior,V(po.PotionReward,"_rng"))});
        // Correct reset starts from a pristine live alias graph. Existing broken aliases
        // cannot be repaired retroactively merely by resetting current dictionary objects.
        run=new RunRngSet("base");odds=new RunOddsSet(run.UnknownMapPoint);
        odds.UnknownMapPoint.MonsterOdds=.27f;odds.UnknownMapPoint.ShopOdds=.11f;
        p=new PlayerRngSet(37);po=new PlayerOddsSet(p);po.CardRarity.OverrideCurrentValue(.123f);po.PotionReward.OverrideCurrentValue(.456f);
        var captured=run.UnknownMapPoint;var capturedPlayer=p.Rewards;
        FutureSampling.ResetSet(run,"changed");FutureSampling.ResetSet(p,"player_changed");
        rows.Add(new{test="in_place_reset_preserves_all_three_odds_aliases",pass=ReferenceEquals(captured,run.UnknownMapPoint)&&ReferenceEquals(captured,V(odds.UnknownMapPoint,"_rng"))&&ReferenceEquals(capturedPlayer,p.Rewards)&&ReferenceEquals(capturedPlayer,V(po.CardRarity,"_rng"))&&ReferenceEquals(capturedPlayer,V(po.PotionReward,"_rng"))});
        rows.Add(new{test="odds_accumulators_not_reset",pass=odds.UnknownMapPoint.MonsterOdds==.27f&&odds.UnknownMapPoint.ShopOdds==.11f&&po.CardRarity.CurrentValue==.123f&&po.PotionReward.CurrentValue==.456f});
        var expected=new RunRngSet("changed");
        bool sequence=Enumerable.Range(0,20).All(_=>run.UnknownMapPoint.NextFloat()==expected.UnknownMapPoint.NextFloat());
        rows.Add(new{test="captured_stream_matches_fresh_expected_sequence",pass=sequence});
        FutureSampling.ResetSet(run,"changed");var first=Enumerable.Range(0,20).Select(_=>run.UnknownMapPoint.NextFloat()).ToArray();
        FutureSampling.ResetSet(run,"changed");var replay=Enumerable.Range(0,20).Select(_=>run.UnknownMapPoint.NextFloat()).ToArray();
        rows.Add(new{test="same_key_replay_even_after_consumption",pass=first.SequenceEqual(replay)});
        FutureSampling.ResetSet(run,"different");var other=Enumerable.Range(0,20).Select(_=>run.UnknownMapPoint.NextFloat()).ToArray();
        rows.Add(new{test="different_key_changes_future",pass=!first.SequenceEqual(other)});
        rows.Add(new{test="seed_metadata_matches_for_lazy_entity_and_map_generators",pass=run.Seed==new RunRngSet("different").Seed&&run.StringSeed=="different"});
        Directory.CreateDirectory(Path.GetDirectoryName(output)!);
        File.WriteAllText(output,FutureSampling.J(new{status="UNIT_TESTS_ONLY_NOT_FULL_SAMPLER",rows}));
        foreach(var row in rows)print(FutureSampling.J(row));
    }
}
