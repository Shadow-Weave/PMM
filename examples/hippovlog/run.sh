#!/bin/sh
set -eu

if [ "$#" -lt 1 ]; then
    printf '%s\n' "Usage: $0 PREPARED_DIR --root-url URL --root-model PATH --submodel-url URL" >&2
    exit 2
fi
prepared=$1
shift

exec pmm eval --questions "$prepared/questions.jsonl" --memory-dir "$prepared/memory" \
    --out "$prepared/runs" --frame-cache "$prepared/frame_cache" "$@"
