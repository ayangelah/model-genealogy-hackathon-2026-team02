#!/bin/bash
# Copy generations into the frozen tier01 corpus layout (see corpus.py). Idempotent:
# re-run as more teacher/student files finish. Reads the vector_math pilot read-only.
set -euo pipefail
C=/home/team02/ethan-weight-fingerprint/outputs/tier01/corpus
PILOT=/home/team02/model-genealogy/vector_math/data/pilot/gen
Q=/home/team02/model-genealogy/outputs
mkdir -p "$C/pilot" "$C/agentic"
cp "$PILOT"/*.jsonl "$PILOT"/*.meta.json "$C/pilot/"
# Queue outputs: route each label file by the prompt file named in its config.
for d in "$Q"/*/; do
  cfg="$d/config.json"
  [ -f "$cfg" ] && grep -q tier01/corpus/prompts_ "$cfg" || continue
  set_name=$(grep -o 'prompts_[a-z]*' "$cfg" | head -1 | sed 's/prompts_//')
  for f in "$d"*.jsonl "$d"*.meta.json; do
    [ -e "$f" ] && cp "$f" "$C/$set_name/"
  done
done
wc -l "$C"/pilot/*.jsonl "$C"/agentic/*.jsonl | sed "s|$C/||"
