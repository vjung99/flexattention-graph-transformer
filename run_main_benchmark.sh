#!/bin/bash
#
# Throughput & memory benchmark for the main paper figure (planar / tree / sbm).
# We do not immediately import these datasets but rather use synthetic graphs. In the figure, we used the real datasets.

set -u

WARMUP=50
MEASURE=200

# profile_name -> "n batch_size flex_block_size"
declare -A N=(["planar"]=64 ["tree"]=64 ["sbm"]=64)
declare -A BS=(["planar"]=32 ["tree"]=32 ["sbm"]=32)
declare -A FBS=(["planar"]=64 ["tree"]=64 ["sbm"]=64)

MODELS=("original" "singlepass" "doublepass")

OUT_FILE="benchmark_results.md"

echo "# Benchmark Results" > "$OUT_FILE"
echo "| Profile | Model | Fwd Samples/s | Fwd Peak Mem (MB) | Fwd+Bwd Samples/s | Fwd+Bwd Peak Mem (MB) |" >> "$OUT_FILE"
echo "|---------|-------|---------------|-------------------|-------------------|-----------------------|" >> "$OUT_FILE"

for PROFILE in "${!N[@]}"; do
    for M in "${MODELS[@]}"; do
        echo "=================================================="
        echo "Running: Profile=$PROFILE | Model=$M"
        echo "=================================================="

        if [ "$M" == "original" ]; then
            CMD="python benchmark_throughput.py --model $M --n ${N[$PROFILE]} --batch-size ${BS[$PROFILE]} --warmup ${WARMUP} --measure ${MEASURE}"
        else
            CMD="python benchmark_throughput.py --model $M --n ${N[$PROFILE]} --batch-size ${BS[$PROFILE]} --warmup ${WARMUP} --measure ${MEASURE} --flex-block-size ${FBS[$PROFILE]}"
        fi

        OUTPUT=$(eval "$CMD" 2>&1)

        if [ $? -ne 0 ]; then
            echo "Error running $M on $PROFILE. See output."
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

        echo "Results for $PROFILE / $M: Fwd=${FWD_SPS} (Mem:${FWD_MEM}), Fwd+Bwd=${FWD_BWD_SPS} (Mem:${FWD_BWD_MEM})"
        echo "| $PROFILE | $M | $FWD_SPS | $FWD_MEM | $FWD_BWD_SPS | $FWD_BWD_MEM |" >> "$OUT_FILE"
    done
done

echo "=================================================="
echo "Benchmark complete. Results saved to $OUT_FILE:"
cat "$OUT_FILE"
