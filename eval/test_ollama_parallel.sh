#!/bin/bash
# Test parallel request handling on Ollama server
# Usage: bash eval/test_ollama_parallel.sh [num_parallel]

OLLAMA_URL="http://10.5.32.17:11434/api/chat"
MODEL="llama3.1:latest"
N=${1:-5}  # default 5 parallel requests

PROMPT='{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Odpověz jedním slovem: Jaké je hlavní město České republiky?"}],"stream":false,"options":{"num_predict":20}}'

echo "Testing $N parallel requests to $OLLAMA_URL"
echo "Model: $MODEL"
echo "---"

# Sequential baseline
echo ""
echo "=== SEQUENTIAL (1 request) ==="
SEQ_START=$(date +%s%N)
curl -s -o /dev/null -w "HTTP %{http_code} in %{time_total}s\n" \
    -X POST "$OLLAMA_URL" -H "Content-Type: application/json" -d "$PROMPT"
SEQ_END=$(date +%s%N)
SEQ_MS=$(( (SEQ_END - SEQ_START) / 1000000 ))
echo "Total: ${SEQ_MS}ms"

# Parallel test
echo ""
echo "=== PARALLEL ($N requests) ==="
PAR_START=$(date +%s%N)

PIDS=()
TMPDIR=$(mktemp -d)
for i in $(seq 1 $N); do
    (
        START=$(date +%s%N)
        HTTP_CODE=$(curl -s -o "$TMPDIR/resp_$i.json" -w "%{http_code}" \
            -X POST "$OLLAMA_URL" -H "Content-Type: application/json" -d "$PROMPT")
        END=$(date +%s%N)
        MS=$(( (END - START) / 1000000 ))
        echo "  Request $i: HTTP $HTTP_CODE in ${MS}ms"
    ) &
    PIDS+=($!)
done

# Wait for all
for pid in "${PIDS[@]}"; do
    wait "$pid"
done

PAR_END=$(date +%s%N)
PAR_MS=$(( (PAR_END - PAR_START) / 1000000 ))
echo "---"
echo "Total wall time: ${PAR_MS}ms"
echo "Speedup vs sequential ($N requests): $(echo "scale=1; $N * $SEQ_MS / $PAR_MS" | bc)x"

rm -rf "$TMPDIR"
