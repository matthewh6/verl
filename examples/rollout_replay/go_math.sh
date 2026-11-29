#!/usr/bin/env bash
# Hold the shared verl queue after the named run, then run the replication chain on GSM8K + MATH for each seed,
# then release the queue.   usage: go_math.sh <queue run to hold after> <seed> [<seed> ...]
H=$(dirname "$(readlink -f "$0")"); P=$HOME/projects/tutor-curriculum; R=$P/runs/replay; Q=$P/verl_rg/queue.txt; A=$1; shift
n=$(grep -n -m1 "^$A " $Q | cut -d: -f1); [ -z "$n" ] && { echo "no queue line $A" >> $R/go.log; exit 1; }
[ -n "$(sed -n "$((n+1))p" $Q)" ] && sed -i "${n}G" $Q
echo "$(date +%F_%T) queue held after line $n ($A) for math seeds $*" >> $R/go.log
release() { m=$(grep -n -m1 "^$A " $Q | cut -d: -f1); [ -n "$m" ] && [ -z "$(sed -n "$((m+1))p" $Q)" ] && sed -i "$((m+1))d" $Q; echo "$(date +%F_%T) queue released" >> $R/go.log; }
trap release EXIT
export TC_ENV=plain TC_D=$HOME/datasets/replay_math TC_REWARD=$H/math_env.py TC_RESP=1024
for s in "$@"; do bash $H/chain.sh math_s$s data.seed=$s >> $R/go.log 2>&1; done
