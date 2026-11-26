using System.Security.Cryptography;
using System.Text;
namespace Sts2Sim.Engine;
/// <summary>Experiment RNG: no game objects, game seed, or game RNG dependency.</summary>
public static class InterventionDraw {
 public sealed record Result(int value,uint word,int counter);
 public static Result Sample(string key,string domain,int bound) {
  if(key.Length!=64||!key.All(Uri.IsHexDigit)||bound<1)throw new ArgumentException("external key/bound");
  ulong limit=(1UL<<32)/(uint)bound*(uint)bound;
  for(int c=0;c<128;c++){byte[] b=SHA256.HashData(Encoding.UTF8.GetBytes($"{key}|{domain}|{c:D8}"));uint v=System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(b);if((ulong)v<limit)return new((int)(v%(uint)bound),v,c);}
  throw new Exception("bounded draw rejection limit");
 }
 public static bool RejectionCanary(){var q=new Queue<uint>(new[]{uint.MaxValue,5u});ulong limit=(1UL<<32)/3*3;int n=0;uint v;do{v=q.Dequeue();n++;}while(v>=limit);return n==2&&v%3==2;}
}
