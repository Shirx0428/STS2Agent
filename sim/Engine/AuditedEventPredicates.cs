using System.Security.Cryptography;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.TestSupport;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Enchantments;
using MegaCrit.Sts2.Core.Models.Potions;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Sim.Engine;

/// <summary>v0.107.1 public-information eligibility rules. NOT a full posterior sampler.
/// Additional original IsAllowed calls are NEVER made here.</summary>
public static class AuditedEventPredicates
{
    const string ExpectedAssemblySha="D13F3F150B1413B24C3A9C5575CDF5398DC74270877D55DEC9A556DD8150BD03";
    public static readonly bool VersionMatches=Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(typeof(EventModel).Assembly.Location)))==ExpectedAssemblySha;
    public static bool PublicRuleDomainPinned=>VersionMatches&&!ModManager.GetLoadedMods().Any();
    public static readonly HashSet<string> Target16=new(){"SpiralingWhirlpool","CrystalSphere","FakeMerchant","RanwidTheElder","RelicTrader","SlipperyBridge","StoneOfAllTime","TheLegendsWereTrue","WarHistorianRepy","WelcomeToWongos","Amalgamator","ColorfulPhilosophers","ColossalFlower","FieldOfManSizedHoles","ZenWeaver","GraveOfTheForgotten"};
    static readonly HashSet<string> CardDependent=new(){"SpiralingWhirlpool","SlipperyBridge","Amalgamator","FieldOfManSizedHoles","GraveOfTheForgotten","MorphicGrove","WoodCarvings"};
    public static (bool handled,bool? value,string basis) Additional(EventModel e,RunState s) {
        string name=e.GetType().Name;
        if(!Target16.Contains(name)&&name is not ("ByrdonisNest" or "MorphicGrove" or "WoodCarvings"))return(false,null,"");
        if(!PublicRuleDomainPinned||e.GetType().Assembly!=typeof(EventModel).Assembly)return(true,null,"UNSUPPORTED_unpinned_model_version");
        if(CardDependent.Contains(name)&&s.Players.Any(p=>p.Deck.Cards.Any(c=>c.CombatState!=null)))return(true,null,"UNSUPPORTED_combat_keyword_hook_domain");
        bool All(Func<MegaCrit.Sts2.Core.Entities.Players.Player,bool> p)=>s.Players.All(p);
        bool Valid(CardTag tag,CardModel c)=>c.Tags.Contains(tag)&&c.Rarity==CardRarity.Basic&&c.IsRemovable;
        bool? v=name switch {
            "CrystalSphere"=>s.CurrentActIndex>0&&All(p=>p.Gold>=100),
            "FakeMerchant"=>s.CurrentActIndex>=1&&s.Players.Count==1&&All(p=>p.Gold>=100||p.Potions.Any(x=>x is FoulPotion)),
            "RanwidTheElder"=>s.CurrentActIndex!=0&&All(p=>p.Relics.Any(r=>r.IsTradable)&&p.Gold>=100&&p.Potions.Any()),
            "RelicTrader"=>s.CurrentActIndex!=0&&All(p=>p.Relics.Count(r=>r.IsTradable)>=5),
            "SlipperyBridge"=>s.TotalFloor>6&&All(p=>p.Deck.Cards.Any(c=>c.IsRemovable)),
            "StoneOfAllTime"=>s.CurrentActIndex==1&&All(p=>p.Potions.Any()),
            "TheLegendsWereTrue"=>s.CurrentActIndex==0&&All(p=>p.Deck.Cards.Count>0&&p.Creature.CurrentHp>=10),
            "WarHistorianRepy"=>false,
            "WelcomeToWongos"=>s.CurrentActIndex==1&&All(p=>p.Gold>=100),
            "Amalgamator"=>All(p=>p.Deck.Cards.Count(c=>Valid(CardTag.Strike,c))>=2&&p.Deck.Cards.Count(c=>Valid(CardTag.Defend,c))>=2),
            "ColorfulPhilosophers"=>All(p=>p.UnlockState.CharacterCardPools.Count()>1),
            "ColossalFlower"=>All(p=>p.Creature.CurrentHp>=19),
            "ZenWeaver"=>All(p=>p.Gold>=125),
            "SpiralingWhirlpool"=>All(p=>p.Deck.Cards.Any(ModelDb.Enchantment<Spiral>().CanEnchant)),
            "FieldOfManSizedHoles"=>All(p=>p.Deck.Cards.Any(ModelDb.Enchantment<PerfectFit>().CanEnchant)),
            "GraveOfTheForgotten"=>All(p=>p.Deck.Cards.Any(ModelDb.Enchantment<SoulsPower>().CanEnchant)),
            "ByrdonisNest"=>All(p=>!p.HasEventPet()),
            "MorphicGrove"=>All(p=>p.Gold>=100&&p.Deck.Cards.Count(c=>c.IsTransformable)>=2),
            "WoodCarvings"=>All(p=>p.Deck.Cards.Any(c=>c.Rarity==CardRarity.Basic&&c.IsRemovable)),
            _=>null
        };
        return(true,v,"v0.107.1_transitively_audited_public_predicate");
    }
    public static string[] SamplingDomainBlockers(RunState s) {
        var reasons=new List<string>();
        if(!VersionMatches)reasons.Add("unpinned_game_assembly");
        if(ModManager.GetLoadedMods().Any())reasons.Add("loaded_game_mods_not_audited");
        if(!TestMode.IsOn||RunManager.Instance.ForceDiscoveryOrderModifications)reasons.Add("tutorial_generation_not_audited");
        if(s.Players.Count!=1)reasons.Add("single_player_component_only");
        if(s.CurrentActIndex==2&&s.Players.Any(p=>p.Deck.Cards.Any(c=>c.GetType().Name=="LanternKey")))reasons.Add("LanternKey_ModifyNextEvent_override");
        return reasons.ToArray();
    }
}
