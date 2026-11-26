using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using Sts2Ai.Shared.Decisions;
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
///     [--gate 0|1 --min-adv 0.5 --z 2 --diag 1 --diag-out path.jsonl]
///   --gate 0 (default): v2 rule, pick the best mean, --margin only.
///   --gate 1 (v3): deviate from greedy only if the paired (CRN) mean lead is at least
///     --min-adv PWin points and at least --z paired standard errors. Heuristic, not a
///     formal test (top-K choice of the best alternative is optimistic). Ties, fewer than
///     two common valid samples, or child errors/hangs with no pair fall back to greedy.
///     Death (score 0) is a valid sample and is kept in the pair.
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

    static readonly System.Reflection.FieldInfo RngsField = typeof(RunRngSet)
        .GetField("_rngs", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
        ?? throw new MissingFieldException("RunRngSet._rngs");

    /// <summary>Same idea as Diagnose.Reroll, but for any *RngSet with an _rngs dictionary and a Seed
    /// (PlayerRngSet: Rewards, Shops, Transformations). Streams already in the live set but missing from a
    /// fresh set are left as-is; new streams created later are derived from the replaced Seed.</summary>
    static void RerollObject(object set, string newSeed)
    {
        var t = set.GetType();
        object? fresh = null;
        uint u = Fnv(newSeed);
        foreach (var c in t.GetConstructors(System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic))
        {
            var ps = c.GetParameters();
            if (ps.Length != 1) continue;
            if (ps[0].ParameterType == typeof(string)) { fresh = c.Invoke(new object[] { newSeed }); break; }
            if (ps[0].ParameterType == typeof(uint)) { fresh = c.Invoke(new object[] { u }); break; }
            if (ps[0].ParameterType == typeof(int)) { fresh = c.Invoke(new object[] { unchecked((int)u) }); break; }
        }
        if (fresh == null) throw new InvalidOperationException("no string/uint ctor for " + t.FullName);
        var dst = RngDict(set) ?? throw new InvalidOperationException(t.Name + " has no _rngs");
        var src = RngDict(fresh) ?? throw new InvalidOperationException(t.Name + " fresh has no _rngs");
        foreach (System.Collections.DictionaryEntry e in src) dst[e.Key] = e.Value;
        const System.Reflection.BindingFlags F = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic;
        var seedF = t.GetField("<Seed>k__BackingField", F) ?? t.GetField("_seed", F) ?? t.GetField("Seed", F);
        if (seedF != null) seedF.SetValue(set, seedF.GetValue(fresh));
        else
        {
            var seedP = t.GetProperty("Seed", F);
            if (seedP?.CanWrite == true) seedP.SetValue(set, seedP.GetValue(fresh));
        }
    }

    static void Determinize(RunDriver driver, string key, int seed)
    {
        Diagnose.Reroll(driver.State.Rng, key);
        // PlayerRngSet is not in RunRngSet: card-reward / future-shop / transform streams would otherwise
        // keep the real seed's hidden future across the multi-fight horizon. Same key for every candidate
        // of sample j (plus a suffix so the two sets do not share a seed string).
        var playerSet = FindRngSet(driver.Player);
        if (playerSet != null) RerollObject(playerSet, key + "_p");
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

    static string Esc(string s) => s.Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\n", " ");

    static System.Collections.IDictionary? RngDict(object? set)
    {
        if (set == null) return null;
        var f = set.GetType().GetField("_rngs", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        return f?.GetValue(set) as System.Collections.IDictionary;
    }

    static object? FindRngSet(object obj)
    {
        const System.Reflection.BindingFlags F = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic;
        foreach (var p in obj.GetType().GetProperties(F))
        {
            if (p.GetIndexParameters().Length > 0 || p.GetValue(obj) is not { } v) continue;
            var n = p.Name + " " + v.GetType().Name;
            if (n.Contains("RngSet") || p.Name is "Rng" or "PlayerRng" or "RunRng") return v;
        }
        foreach (var f in obj.GetType().GetFields(F))
        {
            if (f.GetValue(obj) is not { } v) continue;
            if (f.Name.Contains("Rng") || v.GetType().Name.Contains("RngSet")) return v;
        }
        return null;
    }

    static string RngKeys(object? set)
    {
        var d = RngDict(set);
        if (d == null) return set == null ? "null" : "no_dict:" + set.GetType().Name;
        return string.Join(",", d.Keys.Cast<object>().Select(k => k.ToString()).OrderBy(x => x));
    }

    static ulong RngHash(object? set)
    {
        var d = RngDict(set);
        if (d == null) return 0;
        ulong h = 14695981039346656037;
        foreach (var k in d.Keys.Cast<object>().Select(x => x.ToString()).OrderBy(x => x))
        {
            var v = d[d.Keys.Cast<object>().First(x => x.ToString() == k)];
            string sig = k + ":" + (v?.GetType().Name ?? "null");
            // prefer a counter / seed-like field if present
            if (v != null)
            {
                const System.Reflection.BindingFlags F = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic;
                foreach (var n in new[] { "Counter", "Count", "State", "Seed", "_counter", "_count", "_state" })
                {
                    var p = v.GetType().GetProperty(n, F) ?? (object?)v.GetType().GetField(n, F);
                    object? pv = p is System.Reflection.PropertyInfo pi ? pi.GetValue(v) : p is System.Reflection.FieldInfo fi ? fi.GetValue(v) : null;
                    if (pv != null) { sig += "=" + pv; break; }
                }
            }
            foreach (char ch in sig) { h ^= ch; h *= 1099511628211; }
        }
        return h;
    }

    static string ReadSeed(object? set)
    {
        if (set == null) return "null";
        const System.Reflection.BindingFlags F = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic;
        var t = set.GetType();
        var f = t.GetField("<Seed>k__BackingField", F) ?? t.GetField("_seed", F) ?? t.GetField("Seed", F);
        if (f != null) return f.GetValue(set)?.ToString() ?? "na";
        var p = t.GetProperty("Seed", F);
        return p?.GetValue(set)?.ToString() ?? "na";
    }

    static string RerollAudit(RunDriver driver, string key, int seed, out int leftover, out string leftoverNames, out ulong hash, out int nRun, out int nFresh, out string playerInfo, out ulong pHash)
    {
        leftover = 0; leftoverNames = ""; hash = 0; nRun = 0; nFresh = 0; playerInfo = ""; pHash = 0;
        var dst = RngDict(driver.State.Rng);
        var before = dst?.Keys.Cast<object>().Select(k => k.ToString()!).ToHashSet() ?? new HashSet<string>();
        nRun = before.Count;
        var fresh = new RunRngSet(key);
        var src = RngDict(fresh);
        var freshKeys = src?.Keys.Cast<object>().Select(k => k.ToString()!).ToHashSet() ?? new HashSet<string>();
        nFresh = freshKeys.Count;
        var left = before.Where(k => !freshKeys.Contains(k)).OrderBy(x => x).ToList();
        leftover = left.Count;
        leftoverNames = string.Join(";", left);
        var playerSet = FindRngSet(driver.Player);
        var pBefore = RngKeys(playerSet);
        var pHashBefore = RngHash(playerSet);
        Determinize(driver, key, seed);
        hash = RngHash(driver.State.Rng);
        pHash = RngHash(playerSet);
        string pSeed = ReadSeed(playerSet), rSeed = ReadSeed(driver.State.Rng);
        playerInfo = $"type={(playerSet?.GetType().Name ?? "none")} keys_before={Esc(pBefore)} keys_after={Esc(RngKeys(playerSet))} hash_before={pHashBefore} hash_after={pHash} changed={(pHashBefore != pHash ? 1 : 0)} pseed={Esc(pSeed)} rseed={Esc(rSeed)}";
        return $"run_before={nRun} fresh={nFresh} leftover={leftover} leftover_names={Esc(leftoverNames)} run_hash={hash} {playerInfo}";
    }

    // written by a forked child just before _exit (path + payload)
    static string? ChildOutFile;
    static string? ChildMeta; // rng audit, sample ids
    static bool ChildDiag;

    static void ChildWrite(string why, double v, RunDriver driver, PolicyNet? net, StateEncoder? enc, Decision? d)
    {
        if (ChildOutFile == null) return;
        try
        {
            var inv = CultureInfo.InvariantCulture;
            var room = driver.State.CurrentRoom;
            string encName = room is CombatRoom cr ? cr.Encounter.Id.Entry : (room?.GetType().Name ?? "");
            string dtype = d?.Type.ToString() ?? (driver.Won ? "Won" : driver.Error != null ? "Error" : "Dead");
            int ntok = enc?.B.NumTokens ?? -1;
            float pwin = -1, vret = 0;
            // v already computed by caller when we have a forward; still record hp etc.
            var sb = new StringBuilder();
            sb.Append(v.ToString("R", inv)).Append('\n');
            if (ChildDiag)
            {
                sb.Append('{');
                sb.Append("\"v\":").Append(v.ToString("R", inv));
                sb.Append(",\"why\":\"").Append(why).Append('"');
                sb.Append(",\"floor\":").Append(driver.State.TotalFloor);
                sb.Append(",\"act\":").Append(driver.State.CurrentActIndex);
                sb.Append(",\"cw\":").Append(driver.CombatsWon);
                sb.Append(",\"hp\":").Append(driver.Player.Creature.CurrentHp);
                sb.Append(",\"maxhp\":").Append(driver.Player.Creature.MaxHp);
                sb.Append(",\"deck\":").Append(driver.Player.Deck.Cards.Count);
                sb.Append(",\"gold\":").Append(driver.Player.Gold);
                sb.Append(",\"dtype\":\"").Append(Esc(dtype)).Append('"');
                sb.Append(",\"room\":\"").Append(Esc(encName)).Append('"');
                sb.Append(",\"ntok\":").Append(ntok);
                sb.Append(",\"in_combat\":").Append(CombatManager.Instance.IsInProgress ? "true" : "false");
                sb.Append(",\"won\":").Append(driver.Won ? "true" : "false");
                sb.Append(",\"err\":\"").Append(Esc(driver.Error?.Split('\n')[0] ?? "")).Append('"');
                if (ChildMeta != null) sb.Append(",\"meta\":\"").Append(Esc(ChildMeta)).Append('"');
                sb.Append('}');
            }
            File.WriteAllText(ChildOutFile, sb.ToString());
        }
        catch { }
    }

    public static void Play(Func<string, string, string> arg, PumpContext pump, Vocab vocab, Action<string> print)
    {
        Searcher.EnsureForkSafe(); // env check + PolicyNet.Sequential (parent too)
        var inv = CultureInfo.InvariantCulture;
        var net = new PolicyNet(arg("--model", "model.bin"));
        StateEncoder.EncodeAllies |= net.EncodeAllies;
        int K = int.Parse(arg("--k", "3")), N = int.Parse(arg("--n", "8")), H = int.Parse(arg("--horizon", "2"));
        int par = Math.Max(1, int.Parse(arg("--par", "12")));
        float conf = float.Parse(arg("--conf", "0.95"), inv), minP = float.Parse(arg("--min-p", "0.02"), inv);
        double timeout = double.Parse(arg("--timeout", "300"), inv), margin = double.Parse(arg("--margin", "0"), inv);
        bool gate = arg("--gate", "0") != "0";
        double minAdv = double.Parse(arg("--min-adv", "0.5"), inv), zThr = double.Parse(arg("--z", "2"), inv);
        bool search = arg("--search", "1") != "0", trace = arg("--trace", "0") != "0";
        bool diag = arg("--diag", "0") != "0";
        string diagOut = arg("--diag-out", "");
        StreamWriter? dw = diag && diagOut.Length > 0 ? new StreamWriter(diagOut) { AutoFlush = true } : null;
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
            int strategic = 0, confident = 0, searched = 0, changed = 0, rejected = 0, fallback = 0, hung = 0, childErr = 0, noFile = 0, forks = 0;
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
                if (diag && searched == 0)
                {
                    var ps = FindRngSet(driver.Player);
                    var ctors = ps == null ? "null" : string.Join(" ; ", ps.GetType().GetConstructors(System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic).Select(c => c.Name + "(" + string.Join(",", c.GetParameters().Select(x => x.ParameterType.Name)) + ")"));
                    print($"  D player_rng type={ps?.GetType().FullName} ctor=[{ctors}] keys={RngKeys(ps)} run_rng type={driver.State.Rng.GetType().FullName}");
                }
                uint key = Fnv(runKey) * 31u + (uint)strategic * 7919u;
                int cw = driver.CombatsWon, act = driver.State.CurrentActIndex, floor = driver.State.TotalFloor;
                var dsw = Stopwatch.StartNew();
                int errorsBefore = childErr + hung + noFile;
                Console.Out.Flush(); Console.Error.Flush();
                var jobs = new List<(int c, int j)>();
                for (int j = 0; j < N; j++) for (int c = 0; c < cands.Count; c++) jobs.Add((c, j));
                var score = new double[cands.Count]; var cnt = new int[cands.Count];
                var samples = Enumerable.Range(0, cands.Count).Select(_ => new Dictionary<int, (double v, string why, string json)>()).ToArray();
                var live = new List<(int pid, int c, int j, Stopwatch t, string f)>();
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
                            ChildOutFile = outFile;
                            ChildDiag = diag;
                            Console.SetOut(TextWriter.Null); Console.SetError(TextWriter.Null);
                            driver.Trace = null;
                            string dkey = $"strat{key}_{j}";
                            int dseed = (int)(key * 31u + (uint)j * 104729u);
                            try
                            {
                                if (diag)
                                {
                                    string audit = RerollAudit(driver, dkey, dseed, out _, out _, out ulong rh, out _, out _, out _, out _);
                                    ChildMeta = $"c={c} j={j} {audit}";
                                }
                                else Determinize(driver, dkey, dseed);
                            }
                            catch (Exception ex)
                            {
                                try { File.WriteAllText(outFile, "250\nEX " + Esc(ex.ToString())); File.WriteAllText("/tmp/stratsearch_child_err.txt", ex.ToString()); } catch { }
                                _exit(CodeError);
                            }
                            driver.Policy = (d2, e2) =>
                            {
                                var o2 = net.Forward(e2.B);
                                if (driver.CombatsWon >= cw + H || driver.State.CurrentActIndex != act)
                                {
                                    string why = driver.State.CurrentActIndex != act ? "act" : "horizon";
                                    double v = Math.Clamp(100.0 * o2.PWin, 0.001, 99.999);
                                    ChildWrite(why, v, driver, net, e2, d2);
                                    _exit(Math.Clamp((int)Math.Round(v), 1, 99));
                                }
                                return Argmax(o2.Probs);
                            };
                            return cands[c];
                        }
                        if (pid < 0) throw new InvalidOperationException($"fork failed: errno {Marshal.GetLastWin32Error()}");
                        live.Add((pid, c, j, Stopwatch.StartNew(), outFile));
                        forks++;
                    }
                    bool reaped = false;
                    for (int i = live.Count - 1; i >= 0; i--)
                    {
                        var (pid, c, j, t, f) = live[i];
                        int st, w = waitpid(pid, out st, WNOHANG);
                        if (w == 0)
                        {
                            if (t.Elapsed.TotalSeconds <= timeout) continue;
                            kill(pid, SIGKILL); waitpid(pid, out st, 0); hung++; File.Delete(f);
                            live.RemoveAt(i); reaped = true; continue;
                        }
                        live.RemoveAt(i); reaped = true;
                        if (w < 0 || (st & 0x7f) != 0) { childErr++; File.Delete(f); continue; }
                        int code = (st >> 8) & 0xff;
                        if (code > 100) { childErr++; File.Delete(f); continue; }
                        double val = code;
                        string why = code == 0 ? "dead" : code == 100 ? "won" : "exit";
                        string json = "";
                        if (File.Exists(f))
                        {
                            var text = File.ReadAllText(f);
                            var nl = text.IndexOf('\n');
                            var first = nl >= 0 ? text[..nl] : text;
                            if (double.TryParse(first, NumberStyles.Float, inv, out double fv) && code is >= 0 and <= 100)
                            {
                                // prefer the file for non-terminal (and for diag of terminals)
                                if (code is > 0 and < 100) val = fv;
                                else if (diag && (code == 0 || code == 100)) { /* keep exit code, record json */ }
                            }
                            else if (code is > 0 and < 100) noFile++;
                            if (nl >= 0) json = text[(nl + 1)..].Trim();
                            if (json.Contains("\"why\""))
                            {
                                int q = json.IndexOf("\"why\":\"", StringComparison.Ordinal);
                                if (q >= 0)
                                {
                                    int a = q + 7; int b = json.IndexOf('"', a);
                                    if (b > a) why = json[a..b];
                                }
                            }
                        }
                        else if (code is > 0 and < 100) noFile++;
                        File.Delete(f);
                        score[c] += val; cnt[c]++;
                        samples[c][j] = (val, why, json);
                    }
                    if (!reaped) Thread.Sleep(3);
                }
                var mean = Enumerable.Range(0, cands.Count).Select(c => cnt[c] > 0 ? score[c] / cnt[c] : -1).ToArray();
                // Paired (CRN) lead of candidate c over greedy (c=0), on common valid samples only.
                // Score 0 (death) is valid and kept; hung / exit 250 are already absent from `samples`.
                bool Paired(int c, out double lead, out double se, out int n)
                {
                    lead = 0; se = double.NaN; n = 0;
                    if (c == 0) { n = samples[0].Count; return n > 0; }
                    var diffs = new List<double>();
                    foreach (var kv in samples[0])
                        if (samples[c].TryGetValue(kv.Key, out var o)) diffs.Add(o.v - kv.Value.v);
                    n = diffs.Count;
                    if (n == 0) return false;
                    lead = diffs.Average();
                    if (n >= 2)
                    {
                        double acc = 0; foreach (var x in diffs) acc += (x - lead) * (x - lead);
                        se = Math.Sqrt(acc / (n - 1) / n);
                    }
                    return true;
                }
                int best = 0; string verdict = "same";
                double bestLead = 0, bestSe = double.NaN; int bestN = 0, nCompared = 0;
                if (!gate)
                {
                    for (int c = 1; c < cands.Count; c++) if (mean[c] > mean[best] + 1e-9) best = c; // ties keep policy order
                    if (best != 0 && mean[best] < mean[0] + margin) best = 0; // --margin, v2 path only
                    if (cands[best] != greedy) { verdict = "CHANGED"; changed++; }
                }
                else
                {
                    for (int c = 1; c < cands.Count; c++)
                    {
                        if (!Paired(c, out double lead, out double se, out int n) || n < 2)
                            continue;
                        nCompared++;
                        if (lead > bestLead + 1e-9) { best = c; bestLead = lead; bestSe = se; bestN = n; }
                    }
                    // Fail closed for the entire node on any child error, hang or score-file failure.
                    // Pilot had zero such failures, so this guard cannot change any recorded action.
                    if (nCompared == 0 || childErr + hung + noFile > errorsBefore)
                    { best = 0; verdict = "FALLBACK"; fallback++; }
                    else if (best == 0) verdict = "same";
                    else if (double.IsNaN(bestSe) || bestLead < minAdv || bestLead < zThr * bestSe)
                    { best = 0; verdict = "REJECTED"; rejected++; }
                    else { verdict = "CHANGED"; changed++; }
                    // fill paired stats for the (possibly rejected) challenger when best was reset
                    if (verdict == "REJECTED")
                    { /* bestLead/bestSe/bestN already hold the challenger that failed the gate */ }
                }
                searched++;
                if (trace || gate || diag)
                {
                    var gateBits = new List<string>();
                    for (int c = 0; c < cands.Count; c++)
                    {
                        Paired(c, out double lead, out double se, out int n);
                        int dead = samples[c].Values.Count(x => x.why == "dead");
                        gateBits.Add($"{d.Actions[cands[c]].Label} p={o.Probs[cands[c]]:F2} score={mean[c]:F2}/{cnt[c]} paired={lead:+0.00;-0.00;0.00}/{n} se={se:F2} dead={dead}");
                    }
                    if (trace || gate)
                        print($"  S F{floor} [{d.Type}] {verdict} {dsw.Elapsed.TotalSeconds:F1}s lead={bestLead:+0.000;-0.000;0.000} se={bestSe:F3} n={bestN} z={(double.IsNaN(bestSe) || bestSe <= 0 ? 0 : bestLead / bestSe):F2} " +
                              $"gate={(gate ? 1 : 0)} min_adv={minAdv:F2} zthr={zThr:F1} " + string.Join(" | ", gateBits));
                }
                if (diag)
                {
                    double mass = cands.Sum(a => (double)o.Probs[a]);
                    var skipIdx = Enumerable.Range(0, d.Actions.Count).Where(i => d.Actions[i].Type == ActionType.Skip || d.Actions[i].Label.StartsWith("leave") || d.Actions[i].Label.StartsWith("alt Skip") || d.Actions[i].Label.StartsWith("proceed")).ToList();
                    string skipInfo = skipIdx.Count == 0 ? "skip_offered=0" : "skip_p=" + string.Join(",", skipIdx.Select(i => $"{i}:{o.Probs[i]:F3}:{(cands.Contains(i) ? "in" : "out")}"));
                    print($"  D F{floor} [{d.Type}] verdict={verdict} n_act={d.Actions.Count} mass_top={mass:F3} {skipInfo} lead={bestLead:F3} se={bestSe:F3} n={bestN}");
                    print($"  D actions: " + string.Join(" || ", Enumerable.Range(0, d.Actions.Count)
                        .OrderByDescending(i => o.Probs[i]).Select(i => $"{(cands.Contains(i) ? "*" : " ")}{d.Actions[i].Label} p={o.Probs[i]:F3}")));
                    var hashes = new Dictionary<int, HashSet<string>>();
                    for (int c = 0; c < cands.Count; c++)
                        foreach (var kv in samples[c].OrderBy(x => x.Key))
                        {
                            var srec = kv.Value;
                            print($"  D sample c={c} j={kv.Key} v={srec.v:F4} why={srec.why} {srec.json}");
                            if (srec.json.Contains("run_hash="))
                            {
                                int a = srec.json.IndexOf("run_hash=", StringComparison.Ordinal) + 9;
                                int b = srec.json.IndexOf(' ', a); if (b < 0) b = srec.json.IndexOf('"', a); if (b < 0) b = srec.json.Length;
                                hashes.TryAdd(kv.Key, new HashSet<string>());
                                hashes[kv.Key].Add(srec.json[a..b].Trim().TrimEnd('"'));
                            }
                        }
                    foreach (var kv in hashes.OrderBy(k => k.Key))
                        if (kv.Value.Count != 1) print($"  D CRN_MISMATCH j={kv.Key} hashes={string.Join(",", kv.Value)}");
                    if (dw != null)
                    {
                        dw.WriteLine($"{{\"seed\":\"{Esc(runKey)}\",\"floor\":{floor},\"type\":\"{d.Type}\",\"verdict\":\"{verdict}\",\"lead\":{bestLead.ToString("R", inv)},\"se\":{(double.IsNaN(bestSe) ? "null" : bestSe.ToString("R", inv))},\"n\":{bestN},\"n_act\":{d.Actions.Count},\"mass\":{mass.ToString("R", inv)}}}");
                    }
                }
                return cands[best];
            };
            try
            {
                if (seeds != null) driver.StartRun(character, asc, seeds[r]);
                else driver.StartRun(character, asc, runSeed);
                driver.PlayToEnd();
            }
            catch when (child)
            {
                ChildWrite("err", CodeError, driver, net, null, null);
                _exit(CodeError);
            }
            if (child)
            {
                int code = driver.Error != null ? CodeError : driver.Won ? 100 : 0;
                ChildWrite(driver.Error != null ? "err" : driver.Won ? "won" : "dead", code, driver, net, null, null);
                _exit(code); // the run ended inside the horizon
            }
            if (driver.Won) wins++;
            floors += driver.State.TotalFloor;
            print($"run {r}: won={driver.Won} floor={driver.State.TotalFloor} act={driver.State.CurrentActIndex + 1} steps={driver.Steps} " +
                  $"err={(driver.Error?.Split('\n')[0] ?? "-")} seed_string={driver.SeedString} strategic={strategic} confident={confident} searched={searched} " +
                  $"changed={changed} rejected={rejected} fallback={fallback} forks={forks} hung={hung} child_err={childErr} no_file={noFile} " +
                  $"gate={(gate ? 1 : 0)} min_adv={minAdv.ToString(inv)} z={zThr.ToString(inv)} minutes={sw.Elapsed.TotalMinutes:F1}");
            Console.Out.Flush();
            driver.EndRun();
        }
        dw?.Dispose();
        print($"stratplay: runs={runs} wins={wins} avgFloor={floors / Math.Max(1, runs):F1} search={(search ? 1 : 0)} k={K} n={N} horizon={H} margin={margin} gate={(gate ? 1 : 0)} min_adv={minAdv.ToString(inv)} z={zThr.ToString(inv)} time={total.Elapsed.TotalMinutes:F1}min");
    }
}
