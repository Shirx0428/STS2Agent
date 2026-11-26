using System.Runtime.InteropServices;
using System.Text.Json.Serialization;
using Sts2Ai.Shared.Encoding;
namespace Sts2Sim.Engine;

/// <summary>Feature exporter dependency boundary: ONLY public ObsBuilder arrays, no RunDriver/game/seed/label access.</summary>
public sealed class PublicCriticRecord
{
    [JsonPropertyName("row_id")]public string RowId{get;set;}="";
    [JsonPropertyName("num_tokens")]public int NumTokens{get;set;}
    [JsonPropertyName("num_actions")]public int NumActions{get;set;}
    [JsonPropertyName("tok_cat")]public int[] TokCat{get;set;}=Array.Empty<int>();
    [JsonPropertyName("tok_num_f32_le_b64")]public string TokNumBytes{get;set;}="";
    [JsonPropertyName("act_cat")]public int[] ActCat{get;set;}=Array.Empty<int>();
    [JsonPropertyName("act_ref")]public int[] ActRef{get;set;}=Array.Empty<int>();
    [JsonPropertyName("act_num_f32_le_b64")]public string ActNumBytes{get;set;}="";
    static string Pack(float[] a,int n)=>Convert.ToBase64String(MemoryMarshal.AsBytes(a.AsSpan(0,n)));
    static float[] Unpack(string b64){byte[] b=Convert.FromBase64String(b64);if(b.Length%4!=0)throw new InvalidDataException("float byte length");float[] x=new float[b.Length/4];Buffer.BlockCopy(b,0,x,0,b.Length);return x;}
    public float[] TokenNumbers()=>Unpack(TokNumBytes);
    public float[] ActionNumbers()=>Unpack(ActNumBytes);
    public static PublicCriticRecord Capture(string rowId,ObsBuilder b) {
        if(!BitConverter.IsLittleEndian)throw new PlatformNotSupportedException("schema requires LE");
        return new(){RowId=rowId,NumTokens=b.NumTokens,NumActions=b.NumActions,TokCat=b.TokCat.Take(b.NumTokens*ObsSpec.NTokCat).ToArray(),TokNumBytes=Pack(b.TokNum,b.NumTokens*ObsSpec.FTok),ActCat=b.ActCat.Take(b.NumActions*ObsSpec.NActCat).ToArray(),ActRef=b.ActRef.Take(b.NumActions*2).ToArray(),ActNumBytes=Pack(b.ActNum,b.NumActions*ObsSpec.FAct)};
    }
    public ulong Hash() {
        ulong h=14695981039346656037UL;void Mix(int x){h=(h^(uint)x)*1099511628211UL;}
        Mix(NumTokens);Mix(NumActions);foreach(int x in TokCat)Mix(x);foreach(float x in TokenNumbers())Mix(BitConverter.SingleToInt32Bits(x));foreach(int x in ActCat)Mix(x);foreach(int x in ActRef)Mix(x);foreach(float x in ActionNumbers())Mix(BitConverter.SingleToInt32Bits(x));return h;
    }
}
