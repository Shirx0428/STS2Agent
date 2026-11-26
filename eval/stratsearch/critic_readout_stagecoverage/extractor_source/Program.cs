using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using Sts2Ai.Shared.Inference;
using Sts2Sim.Engine;
static string Sha(string p)=>Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(p))).ToLowerInvariant();
static void Keys(JsonElement e,params string[] allowed){if(!e.EnumerateObject().Select(x=>x.Name).ToHashSet().SetEquals(allowed))throw new InvalidDataException("unexpected public input columns");}
if(args.Length!=3)throw new ArgumentException("model public-input-manifest output");
PolicyNet.Sequential=true;var net=new PolicyNet(args[0]);string modelSha=Sha(args[0]),dllSha=Sha(Assembly.GetExecutingAssembly().Location);
var paths=JsonSerializer.Deserialize<string[]>(File.ReadAllText(args[1]))!;using var writer=new StreamWriter(args[2]);
foreach(string p in paths){
 var lines=File.ReadAllLines(Path.Combine(p,"features.jsonl"));if(lines.Length!=1)throw new InvalidDataException("exactly one public root required");
 using var jd=JsonDocument.Parse(lines[0]);Keys(jd.RootElement,"row_id","num_tokens","num_actions","tok_cat","tok_num_f32_le_b64","act_cat","act_ref","act_num_f32_le_b64");var r=JsonSerializer.Deserialize<PublicCriticRecord>(lines[0])!;ulong before=r.Hash();
 using var cj=JsonDocument.Parse(File.ReadAllText(Path.Combine(p,"candidates.public.json")));var c=cj.RootElement;Keys(c,"schema","row_id","public_observation_sha256","candidates");
 using var aj=JsonDocument.Parse(File.ReadAllText(Path.Combine(p,"action.public.json")));var a=aj.RootElement;Keys(a,"row_id","chosen_action_index","chosen_candidate_id");int chosen=a.GetProperty("chosen_action_index").GetInt32();if(chosen<0||chosen>=r.NumActions)throw new InvalidDataException("chosen action");
 var cs=c.GetProperty("candidates").EnumerateArray().ToArray();if(cs.Length!=r.NumActions)throw new InvalidDataException("candidate count");
 for(int i=0;i<cs.Length;i++){
  Keys(cs[i],"candidate_id","source_action_index","label","kind","act_cat","act_ref","act_num_f32_le_b64","public_signature_sha256");
  if(cs[i].GetProperty("source_action_index").GetInt32()!=i||!cs[i].GetProperty("act_cat").EnumerateArray().Select(x=>x.GetInt32()).SequenceEqual(r.ActCat.Skip(i*3).Take(3))||!cs[i].GetProperty("act_ref").EnumerateArray().Select(x=>x.GetInt32()).SequenceEqual(r.ActRef.Skip(i*2).Take(2)))throw new InvalidDataException("candidate encoding mismatch");
 }
 if(cs[chosen].GetProperty("candidate_id").GetString()!=a.GetProperty("chosen_candidate_id").GetString())throw new InvalidDataException("selected candidate ID");
 var y=net.Forward(r.NumTokens,r.TokCat,r.TokenNumbers(),r.NumActions,r.ActCat,r.ActRef,r.ActionNumbers());if(before!=r.Hash())throw new Exception("network mutated public arrays");
 byte[] latent=new byte[y.FrozenActionLatents.Length*4];Buffer.BlockCopy(y.FrozenActionLatents,0,latent,0,latent.Length);
 writer.WriteLine(JsonSerializer.Serialize(new{run_id=Path.GetFileName(p),row_id=r.RowId,chosen_action_index=chosen,public_observation_sha256=c.GetProperty("public_observation_sha256").GetString(),observation_fnv=before.ToString(),num_actions=r.NumActions,latent_dim=net.D,all_action_latents_f32_le_b64=Convert.ToBase64String(latent),state_pwin=y.PWin,logits=y.Logits,probs=y.Probs,model_sha256=modelSha,extractor_dll_sha256=dllSha}));
}
