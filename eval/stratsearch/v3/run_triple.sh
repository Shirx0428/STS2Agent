#!/bin/bash
# Three-arm paired comparison on a fixed seed list: greedy (official play),
# v2 stratplay (--gate 0), v3 stratplay (--gate 1 --min-adv 0.5 --z 2).
# Same k/n/horizon/par. Completes greedy, then v2, then v3 so load never exceeds
# 3 strat parents (par 8) + 2 greedy. Writes DONE and summary when finished.
# usage: run_triple.sh SEEDFILE OUTDIR [STRAT_COMMON_ARGS] [V3_EXTRA] [PARENTS] [GREEDY_PAR]
set -e
cd "$(dirname "$0")/.."
. ./env.sh
SEEDS=$1; OUT=$2; SARGS=${3:---k 3 --n 8 --horizon 2 --par 8}
V3X=${4:---gate 1 --min-adv 0.5 --z 2}
P=${5:-3}; GP=${6:-2}
mkdir -p "$OUT/greedy" "$OUT/v2" "$OUT/v3"
echo "common $SARGS" > "$OUT/args.txt"
echo "v3 $V3X" >> "$OUT/args.txt"
echo "model $M" >> "$OUT/args.txt"
sha256sum "$M" >> "$OUT/args.txt"
HERE=$(pwd)
greedy() { [ -s "$OUT/greedy/$1.log" ] && grep -q "^run 0:" "$OUT/greedy/$1.log" && return
  $DN $SIM play --model $M --character ironclad --ascension 10 --runs 1 --game-seed $1 --quiet > "$OUT/greedy/$1.log" 2>&1; }
v2() { [ -s "$OUT/v2/$1.log" ] && grep -q "^run 0:" "$OUT/v2/$1.log" && return
  $DN $SIM stratplay --model $M --character ironclad --ascension 10 --seeds $1 $SARGS --gate 0 --quiet > "$OUT/v2/$1.log" 2>&1; }
v3() { [ -s "$OUT/v3/$1.log" ] && grep -q "^run 0:" "$OUT/v3/$1.log" && return
  $DN $SIM stratplay --model $M --character ironclad --ascension 10 --seeds $1 $SARGS $V3X --quiet > "$OUT/v3/$1.log" 2>&1; }
export -f greedy v2 v3
export OUT SARGS V3X DN SIM M
xargs -P $GP -I{} bash -c 'greedy {}' < "$SEEDS"
xargs -P $P  -I{} bash -c 'v2 {}'     < "$SEEDS"
xargs -P $P  -I{} bash -c 'v3 {}'     < "$SEEDS"
python3 "$HERE/v3/summarize_triple.py" "$OUT" "$SEEDS" > "$OUT/summary.txt"
echo done > "$OUT/DONE"
