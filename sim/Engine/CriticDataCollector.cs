using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using MegaCrit.Sts2.Core.Combat;
using Sts2Ai.Shared.Decisions;
using Sts2Ai.Shared.Encoding;
using Sts2Ai.Shared.Inference;
namespace Sts2Sim.Engine;

public static class CriticDataCollector
{
    public sealed record Label(string status,int? win,bool terminal);
    public static Label Classify(bool won,bool dead,bool over,bool stalemate,bool noop,bool truncated,string? error) {
        if(error!=null)return new("engine_error",null,false);
        if(truncated)return new("truncated_step_cap",null,false);
        if(stalemate||noop)return new(stalemate?"censored_stalemate":"censored_noop",null,false);
        if(won&&over)return new("terminal_win",1,true);
        if(dead&&over)return new("terminal_death",0,true);
        return new("unknown_end",null,false);
    }
    static string Sha(string p)=>Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(p))).ToLowerInvariant();
    static int Best(float[] p){int b=0;for(int i=1;i<p.Length;i++)if(p[i]>p[b])b=i;return b;}
    public static void Run(Func<string,string,string> arg,PumpContext pump,Vocab vocab,Action<string> print) {
        string output=arg("--critic-out","eval/stratsearch/critic_data/run"),id=arg("--critic-run-id","contract");Directory.CreateDirectory(output);
        if(File.Exists(Path.Combine(output,"DONE")))throw new IOException("refusing completed data overwrite");
        var tests=new[]{Classify(true,false,true,false,false,false,null).win==1,Classify(false,true,true,false,false,false,null).win==0,Classify(false,false,false,false,false,true,null).win==null,Classify(false,true,true,false,false,false,"ERROR").win==null,Classify(false,false,true,true,false,false,null).win==null,Classify(false,false,true,false,true,false,null).win==null,Classify(true,true,true,false,false,false,null).win==1};
        if(tests.Any(x=>!x))throw new Exception("terminal label contract failed");File.WriteAllText(Path.Combine(output,"label_unit_tests.json"),JsonSerializer.Serialize(new{tests=tests.Length,pass=tests.All(x=>x)}));
        if(arg("--critic-contract-only","0")=="1"){File.WriteAllText(Path.Combine(output,"DONE"),"{\"status\":\"CONTRACT_ONLY\"}");return;}
        PolicyNet.Sequential=true;string model=arg("--model","weights/ironclad.bin"),seed=arg("--critic-seed","AX67DW3X0K"),split=arg("--critic-split","contract_only");
        string modelSha=Sha(model);var net=new PolicyNet(model);StateEncoder.EncodeAllies|=net.EncodeAllies;var driver=new RunDriver(pump,vocab);var timer=Stopwatch.StartNew();
        string fp=Path.Combine(output,"features.jsonl"),mp=Path.Combine(output,"rows.meta.jsonl");using var features=new StreamWriter(fp);using var meta=new StreamWriter(mp);
        int rows=0,roundtrip=0,cap=int.Parse(arg("--critic-max-steps","0"));bool truncated=false,rowCap=false;
        File.WriteAllText(Path.Combine(output,"RUNNING"),JsonSerializer.Serialize(new{run_id=id,seed,split,pid=Environment.ProcessId,started_hkt=DateTimeOffset.Now}));
        driver.Policy=(d,enc)=> {
            var y=net.Forward(enc.B);int action=Best(y.Probs);
            if(cap>0&&driver.Steps>=cap){truncated=true;driver.AbortRequested=true;}
            bool scope=!CombatManager.Instance.IsInProgress&&d.Type is DecisionType.CardReward or DecisionType.CardSelect or DecisionType.Rest or DecisionType.Shop;
            if(scope&&rows<256&&features.BaseStream.Position<67108864) {
                string rowId=id+"_"+rows.ToString("D5");ulong before=enc.B.Hash();var record=PublicCriticRecord.Capture(rowId,enc.B);string json=JsonSerializer.Serialize(record);
                if(rows<3) {
                    var replay=JsonSerializer.Deserialize<PublicCriticRecord>(json)!;
                    var z=net.Forward(replay.NumTokens,replay.TokCat,replay.TokenNumbers(),replay.NumActions,replay.ActCat,replay.ActRef,replay.ActionNumbers());
                    if(before!=replay.Hash()||y.PWin!=z.PWin||!y.Probs.SequenceEqual(z.Probs))throw new Exception("serialization or public-only forward roundtrip mismatch");roundtrip++;
                }
                features.WriteLine(json);
                meta.WriteLine(JsonSerializer.Serialize(new{row_id=rowId,run_id=id,step=driver.Steps,floor=driver.State.TotalFloor,decision_type=d.Type.ToString(),source="legacy_policy_callback",action,action_label=d.Actions[action].Label,behavior_kind="deterministic_greedy",behavior_probability=1.0,model_softmax_probability_NOT_PROPENSITY=y.Probs[action],original_pwin_NOT_LABEL=y.PWin,observation_hash=before.ToString(),policy_version="official-bin-greedy-"+modelSha}));rows++;
                if(before!=enc.B.Hash())throw new Exception("exporter mutated observation");
            }else if(scope)rowCap=true;
            return action;
        };
        driver.StartRun(RunDriver.CharacterIndex("Ironclad"),10,seed);driver.PlayToEnd();features.Flush();meta.Flush();
        var label=Classify(driver.Won,driver.Player.Creature.IsDead,driver.Over,driver.Stalemate,driver.NoOpLoop,truncated,driver.Error);
        var result=new{schema="sts2-public-observation-v1",run_id=id,split,seed,actual_canonical_seed=driver.SeedString,seed_protocol=driver.SeedProtocol,label_schema="terminal-label-v1.1",terminal_room=driver.State.CurrentRoom?.GetType().Name,terminal_room_is_victory=driver.State.CurrentRoom?.IsVictoryRoom,game_over=driver.State.IsGameOver,status=label.status,y_win=label.win,label_mask=label.terminal,y_final_floor=label.terminal?(int?)driver.State.TotalFloor:null,observed_floor=driver.State.TotalFloor,final_hp=label.terminal?(decimal?)driver.Player.Creature.CurrentHp:null,won_fact=driver.Won,dead_fact=driver.Player.Creature.IsDead,over_fact=driver.Over,stalemate=driver.Stalemate,noop=driver.NoOpLoop,truncated,error=driver.Error,rows,row_cap_reached=rowCap,serialization_roundtrips=roundtrip,steps=driver.Steps,minutes=timer.Elapsed.TotalMinutes,features_sha256=Sha(fp),metadata_sha256=Sha(mp),model_sha256=modelSha,behavior="deterministic_greedy",continuation_policy="same frozen greedy"};
        File.WriteAllText(Path.Combine(output,"label.json"),JsonSerializer.Serialize(result));File.WriteAllText(Path.Combine(output,"DONE"),JsonSerializer.Serialize(new{status="COLLECTION_DONE",run_id=id,label_status=label.status,rows,label_sha256=Sha(Path.Combine(output,"label.json"))}));print(JsonSerializer.Serialize(result));driver.EndRun();
    }
}
