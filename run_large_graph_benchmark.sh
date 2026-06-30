#!/bin/bash
#
# Throughput & memory benchmark for the appendix single-pass vs double-pass
# comparison on large (~500-node) graphs.

set -u

N=500
BATCH_SIZE=2
WARMUP=50
MEASURE=200
FLEX_BLOCK_SIZE=128

MODELS=("original" "singlepass" "doublepass")

OUT_FILE="benchmark_results_sbm500.md"

echo "# Benchmark Results (sbm500)" > "$OUT_FILE"
echo "| Profile | Model | Fwd Samples/s | Fwd Peak Mem (MB) | Fwd+Bwd Samples/s | Fwd+Bwd Peak Mem (MB) |" >> "$OUT_FILE"
echo "|---------|-------|---------------|-------------------|-------------------|-----------------------|" >> "$OUT_FILE"

for M in "${MODELS[@]}"; do
    echo "=================================================="
    echo "Running: Profile=sbm500 | Model=$M"
    echo "=================================================="

    if [ "$M" == "original" ]; then
        CMD="python benchmark_throughput.py --model $M --n ${N} --batch-size ${BATCH_SIZE} --warmup ${WARMUP} --measure ${MEASURE}"
    else
        CMD="python benchmark_throughput.py --model $M --n ${N} --batch-size ${BATCH_SIZE} --warmup ${WARMUP} --measure ${MEASURE} --flex-block-size ${FLEX_BLOCK_SIZE}"
    fi

    OUTPUT=$(eval "$CMD" 2>&1)

    if [ $? -ne 0 ]; then
        echo "Error running $M on sbm500. See output."
        echo "$OUTPUT" | tail -n 20
    fi

    FWD_SPS=$(echo "$OUTPUT" | grep "^  forward_only" | awk '{print $2}')
    FWD_MEM=$(echo "$OUTPUT" | grep "^  forward_only" | awk '{print $3}')
    FWD_BWD_SPS=$(echo "$OUTPUT" | grep "^  fwd_bwd" | awk '{print $2}')
    FWD_BWD_MEM=$(echo "$OUTPUT" | grep "^  fwd_bwd" | awk '{print $3}')

    [ -z "$FWD_SPS" ] && FWD_SPS="ERROR"
    [ -z "$FWD_MEM" ] && FWD_MEM="ERROR"
    [ -z "$FWD_BWD_SPS" ] && FWD_BWD_SPS="ERROR"
    [ -z "$FWD_BWD_MEM" ] && FWD_BWD_MEM="ERROR"

    echo "Results for sbm500 / $M: Fwd=${FWD_SPS} (Mem:${FWD_MEM}), Fwd+Bwd=${FWD_BWD_SPS} (Mem:${FWD_BWD_MEM})"
    echo "| sbm500 | $M | $FWD_SPS | $FWD_MEM | $FWD_BWD_SPS | $FWD_BWD_MEM |" >> "$OUT_FILE"
done

echo "=================================================="
echo "Benchmark complete. Results saved to $OUT_FILE:"
cat "$OUT_FILE"
