#!/bin/bash
# Paired comparison: greedy (`play`, the official evaluation path) vs stratplay on the same canonical seeds.
# usage: run_compare.sh SEEDFILE OUTDIR "STRAT_ARGS" [PARENTS] [GREEDY_PAR]
cd "$(dirname "$0")"; . ./env.sh
SEEDS=$1; OUT=$2; SARGS=$3; P=${4:-3}; GP=${5:-2}
mkdir -p $OUT/greedy $OUT/strat
echo "$SARGS" > $OUT/strat_args.txt
greedy() { [ -s $OUT/greedy/$1.log ] && grep -q "^run 0:" $OUT/greedy/$1.log && return
  $DN $SIM play --model $M --character ironclad --ascension 10 --runs 1 --game-seed $1 --quiet > $OUT/greedy/$1.log 2>&1; }
strat() { [ -s $OUT/strat/$1.log ] && grep -q "^run 0:" $OUT/strat/$1.log && return
  $DN $SIM stratplay --model $M --character ironclad --ascension 10 --seeds $1 $SARGS --quiet > $OUT/strat/$1.log 2>&1; }
export -f greedy strat; export OUT SARGS DN SIM M
xargs -P $GP -I{} bash -c 'greedy {}' < $SEEDS &
xargs -P $P -I{} bash -c 'strat {}' < $SEEDS
wait
echo done > $OUT/DONE
