using System.Diagnostics;
using System.Runtime.InteropServices;
using MegaCrit.Sts2.Core.Combat;
using Sts2Ai.Shared.Encoding;
using Sts2Ai.Shared.Inference;

namespace Sts2Sim.Engine;

/// <summary>
/// Strategic-node determinized rollout search by fork() (one-step policy improvement on deck-building decisions).
/// Only CardReward, Rest, Shop and out-of-combat CardSelect (removal / upgrade / transform screens) are searched;
/// fights, map, events, rewards etc. stay greedy. At a searched decision whose top probability is below --conf,
/// each of the top --k actions (probability at least --min-p) is tried in --n forked children. Sample j uses the
/// same determinization for every candidate (common random numbers): every RNG stream is re-rolled (and the draw
/// pile reshuffled if any), so no rollout sees hidden future information. A child takes its candidate, then plays
/// greedily until it has won --horizon more fights, or the act changes, or the run ends. Exit code (score):
/// died 0, run won 100, otherwise 100 * P(win) of the value head at the first decision after the horizon (exact
/// value via a /dev/shm file, exit code 1..99 as a rounded fallback). Exit 250 = engine error (sample dropped). The parent plays the candidate with the best mean score
/// (ties keep the policy's order). At most --par children are alive at a time.
///
///   Sts2Sim.dll stratplay --model m.bin --character ironclad --ascension 10 (--seeds A,B,.. | --seed 1 --runs 5)
///     [--k 3 --n 8 --horizon 2 --par 12 --conf 0.95 --min-p 0.02 --margin 0 --timeout 300 --search 0|1 --trace 1]
///   needs DOTNET_EnableWriteXorExecute=0 DOTNET_TieredCompilation=0
/// </summary>
public static class StratSearch
{
    [DllImport("libc", SetLastError = true)] static extern int fork();
    [DllImport("libc", SetLastError = true)] static extern int waitpid(int pid, out int status, int options);
    [DllImport("libc", SetLastError = true)] static extern int kill(int pid, int sig);
    [DllImport("libc")] static extern void _exit(int status);
    const int WNOHANG = 1, SIGKILL = 9, CodeError = 250;

    static int Argmax(float[] p) { int b = 0; for (int i = 1; i < p.Length; i++) if (p[i] > p[b]) b = i; return b; }

    static readonly System.Reflection.FieldInfo PileCards = typeof(MegaCrit.Sts2.Core.Entities.Cards.CardPile)
        .GetField("_cards", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
        ?? throw new MissingFieldException("CardPile._cards");

    static void Determinize(RunDriver driver, string key, int seed)
    {
        Diagnose.Reroll(driver.State.Rng, key);
        var draw = driver.Player.PlayerCombatState?.DrawPile;
        if (draw == null) return;
        var cards = (List<MegaCrit.Sts2.Core.Models.CardModel>)PileCards.GetValue(draw)!;
        var r = new Random(seed);
        for (int i = cards.Count - 1; i > 0; i--) { int j = r.Next(i + 1); (cards[i], cards[j]) = (cards[j], cards[i]); }
    }

    /// <summary>Deck-building decisions: card rewards, rest sites, shops, and card-select screens outside fights.</summary>
    public static bool IsStrategic(DecisionType t, bool inCombat) =>
        t is DecisionType.CardReward or DecisionType.Rest or DecisionType.Shop || t == DecisionType.CardSelect && !inCombat;

    static uint Fnv(string s) { uint h = 2166136261; foreach (char ch in s) { h ^= ch; h *= 16777619; } return h; }

    public static void Play(Func<string, string, string> arg, PumpContext pump, Vocab vocab, Action<string> print)
    {
        Searcher.EnsureForkSafe(); // env check + PolicyNet.Sequential (parent too)
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        var net = new PolicyNet(arg("--model", "model.bin"));
        StateEncoder.EncodeAllies |= net.EncodeAllies;
        int K = int.Parse(arg("--k", "3")), N = int.Parse(arg("--n", "8")), H = int.Parse(arg("--horizon", "2"));
        int par = Math.Max(1, int.Parse(arg("--par", "12")));
        float conf = float.Parse(arg("--conf", "0.95"), inv), minP = float.Parse(arg("--min-p", "0.02"), inv);
        double timeout = double.Parse(arg("--timeout", "300"), inv), margin = double.Parse(arg("--margin", "0"), inv);
        bool search = arg("--search", "1") != "0", trace = arg("--trace", "0") != "0";
        int character = RunDriver.CharacterIndex(arg("--character", "Ironclad")), asc = int.Parse(arg("--ascension", "0"));
        string[]? seeds = arg("--seeds", "") is { Length: > 0 } ss ? ss.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries) : null;
        int runs = seeds?.Length ?? int.Parse(arg("--runs", "1"));
        var rng = new Random(int.Parse(arg("--seed", "1")));
        var driver = new RunDriver(pump, vocab);
        driver.Trace = s => { if (s.StartsWith("ERROR")) print("  " + s.Split('\n')[0]); };
        bool child = false;
        int wins = 0; double floors = 0;
        var total = Stopwatch.StartNew();
        for (int r = 0; r < runs; r++)
        {
            ulong runSeed = seeds == null ? (ulong)rng.NextInt64() : 0;
            string runKey = seeds?[r] ?? runSeed.ToString();
            int strategic = 0, confident = 0, searched = 0, changed = 0, hung = 0, childErr = 0, noFile = 0, forks = 0;
            var sw = Stopwatch.StartNew();
            driver.Policy = (d, enc) =>
            {
                var o = net.Forward(enc.B);
                int greedy = Argmax(o.Probs);
                if (child || !search || !IsStrategic(d.Type, CombatManager.Instance.IsInProgress)) return greedy;
                strategic++;
                if (o.Probs[greedy] >= conf) { confident++; return greedy; }
                var cands = Enumerable.Range(0, o.Probs.Length).Where(i => o.Probs[i] >= minP)
                    .OrderByDescending(i => o.Probs[i]).Take(K).ToList();
                if (cands.Count < 2) return greedy;
                uint key = Fnv(runKey) * 31u + (uint)strategic * 7919u;
                int cw = driver.CombatsWon, act = driver.State.CurrentActIndex, floor = driver.State.TotalFloor;
                var dsw = Stopwatch.StartNew();
                Console.Out.Flush(); Console.Error.Flush();
                var jobs = new List<(int c, int j)>();
                for (int j = 0; j < N; j++) for (int c = 0; c < cands.Count; c++) jobs.Add((c, j));
                var score = new double[cands.Count]; var cnt = new int[cands.Count];
                var live = new List<(int pid, int c, Stopwatch t, string f)>();
                int next = 0;
                while (next < jobs.Count || live.Count > 0)
                {
                    while (next < jobs.Count && live.Count < par)
                    {
                        var (c, j) = jobs[next++];
                        string outFile = $"/dev/shm/stratsearch_{Environment.ProcessId}_{forks}";
                        File.Delete(outFile);
                        int pid = fork();
                        if (pid == 0)
                        {
                            child = true;
                            Console.SetOut(TextWriter.Null); Console.SetError(TextWriter.Null);
                            driver.Trace = null;
                            Determinize(driver, $"strat{key}_{j}", (int)(key * 31u + (uint)j * 104729u));
                            driver.Policy = (d2, e2) =>
                            {
                                var o2 = net.Forward(e2.B);
                                if (driver.CombatsWon >= cw + H || driver.State.CurrentActIndex != act)
                                {
                                    // the exit code only has 1% resolution (P(win) differences between candidates are
                                    // often smaller): the exact value goes through a file in /dev/shm
                                    double v = Math.Clamp(100.0 * o2.PWin, 0.001, 99.999);
                                    try { File.WriteAllText(outFile, v.ToString("R", inv)); } catch { }
                                    _exit(Math.Clamp((int)Math.Round(v), 1, 99));
                                }
                                return Argmax(o2.Probs);
                            };
                            return cands[c];
                        }
                        if (pid < 0) throw new InvalidOperationException($"fork failed: errno {Marshal.GetLastWin32Error()}");
                        live.Add((pid, c, Stopwatch.StartNew(), outFile));
                        forks++;
                    }
                    bool reaped = false;
                    for (int i = live.Count - 1; i >= 0; i--)
                    {
                        var (pid, c, t, f) = live[i];
                        int st, w = waitpid(pid, out st, WNOHANG);
                        if (w == 0)
                        {
                            if (t.Elapsed.TotalSeconds <= timeout) continue;
                            kill(pid, SIGKILL); waitpid(pid, out st, 0); hung++; File.Delete(f);
                            live.RemoveAt(i); reaped = true; continue;
                        }
                        live.RemoveAt(i); reaped = true;
                        if (w < 0 || (st & 0x7f) != 0) { childErr++; continue; }
                        int code = (st >> 8) & 0xff;
                        if (code > 100) { childErr++; File.Delete(f); continue; }
                        double val = code;
                        if (code is > 0 and < 100 && File.Exists(f) && double.TryParse(File.ReadAllText(f), System.Globalization.NumberStyles.Float, inv, out double fv)) val = fv;
                        else if (code is > 0 and < 100) noFile++;
                        File.Delete(f);
                        score[c] += val; cnt[c]++;
                    }
                    if (!reaped) Thread.Sleep(3);
                }
                var mean = Enumerable.Range(0, cands.Count).Select(c => cnt[c] > 0 ? score[c] / cnt[c] : -1).ToArray();
                int best = 0;
                for (int c = 1; c < cands.Count; c++) if (mean[c] > mean[best] + 1e-9) best = c; // ties keep policy order
                if (best != 0 && mean[best] < mean[0] + margin) best = 0; // --margin: deviate from greedy only on a clear gain
                searched++;
                if (cands[best] != greedy) changed++;
                if (trace)
                    print($"  S F{floor} [{d.Type}] {(cands[best] != greedy ? "CHANGED" : "same")} {dsw.Elapsed.TotalSeconds:F1}s " +
                          string.Join(" | ", cands.Select((a, c) => $"{d.Actions[a].Label} p={o.Probs[a]:F2} score={mean[c]:F2}/{cnt[c]}")));
                return cands[best];
            };
            try
            {
                if (seeds != null) driver.StartRun(character, asc, seeds[r]);
                else driver.StartRun(character, asc, runSeed);
                driver.PlayToEnd();
            }
            catch when (child) { _exit(CodeError); }
            if (child) _exit(driver.Error != null ? CodeError : driver.Won ? 100 : 0); // the run ended inside the horizon
            if (driver.Won) wins++;
            floors += driver.State.TotalFloor;
            print($"run {r}: won={driver.Won} floor={driver.State.TotalFloor} act={driver.State.CurrentActIndex + 1} steps={driver.Steps} " +
                  $"err={(driver.Error?.Split('\n')[0] ?? "-")} seed_string={driver.SeedString} strategic={strategic} confident={confident} searched={searched} " +
                  $"changed={changed} forks={forks} hung={hung} child_err={childErr} no_file={noFile} minutes={sw.Elapsed.TotalMinutes:F1}");
            Console.Out.Flush();
            driver.EndRun();
        }
        print($"stratplay: runs={runs} wins={wins} avgFloor={floors / Math.Max(1, runs):F1} search={(search ? 1 : 0)} k={K} n={N} horizon={H} margin={margin} time={total.Elapsed.TotalMinutes:F1}min");
    }
}
