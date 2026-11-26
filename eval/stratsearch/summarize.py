"""Paired summary of run_compare.sh output: wins, mean floor, discordant seeds, exact McNemar p."""
import re, sys
from math import comb
from pathlib import Path
out = Path(sys.argv[1]); seeds = [s.strip() for s in open(sys.argv[2]) if s.strip()]
R = re.compile(r"^run 0: won=(\w+) floor=(\d+) .*?err=(\S+)")
def row(p):
    if not p.exists(): return None
    for l in p.read_text().splitlines():
        m = R.match(l)
        if m: return dict(won=m[1] == "True", floor=int(m[2]), err=m[3] != "-", line=l)
pairs = []
for s in seeds:
    g, t = row(out / "greedy" / f"{s}.log"), row(out / "strat" / f"{s}.log")
    if g and t: pairs.append((s, g, t))
n = len(pairs)
if not n: sys.exit("no complete pairs")
gw = sum(g["won"] for _, g, _ in pairs); tw = sum(t["won"] for _, _, t in pairs)
b = sum(g["won"] and not t["won"] for _, g, t in pairs); c = sum(t["won"] and not g["won"] for _, g, t in pairs)
k, m = min(b, c), b + c
p = min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
gf = sum(g["floor"] for _, g, _ in pairs) / n; tf = sum(t["floor"] for _, _, t in pairs) / n
fd = [t["floor"] - g["floor"] for _, g, t in pairs]
def kv(l, k):
    m = re.search(rf"{k}=([\d.]+)", l); return float(m[1]) if m else 0
agg = {k: sum(kv(t["line"], k) for _, _, t in pairs) for k in ["strategic", "confident", "searched", "changed", "forks", "hung", "child_err", "no_file", "minutes"]}
print(f"paired seeds: {n}")
print(f"greedy  : wins {gw}/{n} ({100*gw/n:.1f}%)  mean floor {gf:.2f}  engine errors {sum(g['err'] for _,g,_ in pairs)}")
print(f"strat   : wins {tw}/{n} ({100*tw/n:.1f}%)  mean floor {tf:.2f}  engine errors {sum(t['err'] for _,_,t in pairs)}")
print(f"only greedy won {b}, only strat won {c}; exact McNemar (two-sided binomial) p = {p:.3f}")
print(f"floor diff (strat-greedy): mean {sum(fd)/n:+.2f}; strat higher on {sum(d>0 for d in fd)}, lower on {sum(d<0 for d in fd)}, same on {sum(d==0 for d in fd)}")
print("strat totals: " + " ".join(f"{k}={v:g}" for k, v in agg.items()) + f"  (minutes/run {agg['minutes']/n:.1f})")
