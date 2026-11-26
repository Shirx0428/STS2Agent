"""Three-arm summary: greedy vs v2 vs v3. Wins, mean floor, discordants, exact McNemar."""
import re, sys
from math import comb
from pathlib import Path

def row(p):
    if not Path(p).exists():
        return None
    for l in Path(p).read_text().splitlines():
        if l.startswith("run 0:"):
            d = dict(re.findall(r"(\w+)=(\S+)", l))
            d["won"] = d.get("won") == "True"
            d["floor"] = int(d.get("floor", 0))
            d["err"] = d.get("err", "-") != "-"
            d["line"] = l
            return d
    return None

def mcnemar(a_win, b_win):
    only_a = sum(x and not y for x, y in zip(a_win, b_win))
    only_b = sum(y and not x for x, y in zip(a_win, b_win))
    m = only_a + only_b
    if m == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m)
    return only_a, only_b, p

def kv(l, k):
    m = re.search(rf"{k}=([\d.]+)", l)
    return float(m[1]) if m else 0.0

out, seedf = Path(sys.argv[1]), Path(sys.argv[2])
seeds = [s.strip() for s in seedf.read_text().splitlines() if s.strip()]
arms = {}
for name in ("greedy", "v2", "v3"):
    rows = []
    for s in seeds:
        r = row(out / name / f"{s}.log")
        rows.append((s, r))
    arms[name] = rows

# Report only the pre-specified contiguous prefix of fully completed three-arm seeds.
complete = []
for i, seed in enumerate(seeds):
    if not all(arms[n][i][1] for n in arms): break
    complete.append(i)

def stats(name, idxs):
    rs = [arms[name][i][1] for i in idxs]
    w = sum(r["won"] for r in rs)
    f = sum(r["floor"] for r in rs) / len(rs)
    e = sum(r["err"] for r in rs)
    return w, f, e, len(rs)

print(f"paired complete: {len(complete)} / {len(seeds)}")
if not complete:
    sys.exit(0)
for name in ("greedy", "v2", "v3"):
    w, f, e, n = stats(name, complete)
    print(f"{name:7}: wins {w}/{n} ({100*w/n:.1f}%)  mean floor {f:.2f}  engine errors {e}")

def wins(name):
    return [arms[name][i][1]["won"] for i in complete]

def floors(name):
    return [arms[name][i][1]["floor"] for i in complete]

for a, b in (("greedy", "v2"), ("greedy", "v3"), ("v2", "v3")):
    oa, ob, p = mcnemar(wins(a), wins(b))
    fd = [fb - fa for fa, fb in zip(floors(a), floors(b))]
    print(f"{b} vs {a}: only-{a} {oa}, only-{b} {ob}; exact McNemar p = {p:.3f}; "
          f"floor diff ({b}-{a}) mean {sum(fd)/len(fd):+.2f}  higher {sum(d>0 for d in fd)} lower {sum(d<0 for d in fd)} same {sum(d==0 for d in fd)}")

for name in ("v2", "v3"):
    keys = ["strategic", "confident", "searched", "changed", "rejected", "fallback", "forks", "hung", "child_err", "no_file", "minutes"]
    agg = {k: sum(kv(arms[name][i][1]["line"], k) for i in complete) for k in keys}
    n = len(complete)
    print(f"{name} totals: " + " ".join(f"{k}={v:g}" for k, v in agg.items()) + f"  (minutes/run {agg['minutes']/n:.1f})")

# list discordants
seeds_c = [seeds[i] for i in complete]
for a, b in (("greedy", "v2"), ("greedy", "v3"), ("v2", "v3")):
    only_a, only_b = [], []
    for s, wa, wb in zip(seeds_c, wins(a), wins(b)):
        if wa and not wb: only_a.append(s)
        if wb and not wa: only_b.append(s)
    print(f"discordant wins {b} vs {a}: only-{a}={only_a or '-'} only-{b}={only_b or '-'}")
