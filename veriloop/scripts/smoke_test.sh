#!/usr/bin/env bash
# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we ran these scripts on our own machines (Windows, Docker) and reported the problems that changed them.
# End-to-end check of a running server: health, config, and a verification job on provided sources.
# Usage: BASE=http://localhost:8000 KEY=yourpassword bash scripts/smoke_test.sh
set -euo pipefail
BASE=${BASE:-http://localhost:8000}
H=(-H "Content-Type: application/json"); [ -n "${KEY:-}" ] && H+=(-H "X-API-Key: $KEY")
curl -sf "$BASE/healthz" >/dev/null && echo "health ok"
curl -sf "${H[@]}" "$BASE/api/config" | python3 -c "import json,sys;c=json.load(sys.stdin);print('local verifier:',c['local_verifier'],'| tiers:',[t['name'] for t in c['llm_tiers']])"
TIERS=${TIERS:-local}
JOB=$(curl -sf "${H[@]}" -X POST "$BASE/api/verify" -d @- <<JSON | python3 -c "import json,sys;print(json.load(sys.stdin)['job_id'])"
{"tiers": "$TIERS", "text": "# Test\n\nThe film will be released on 25 November 2015 [1]. Columbia Pictures will release the film [1].\n\n## Sources\n\n1. [Studio](https://example.com/a)\n",
 "sources": {"https://example.com/a": "Studio news. Columbia Pictures will release the film on November 20, 2015. A trailer follows in summer."}}
JSON
)
for i in $(seq 1 60); do
  S=$(curl -sf "${H[@]}" "$BASE/api/jobs/$JOB" | python3 -c "import json,sys;j=json.load(sys.stdin);print(j['status'])")
  [ "$S" = completed ] || [ "$S" = failed ] && break; sleep 1
done
curl -sf "${H[@]}" "$BASE/api/jobs/$JOB" | python3 -c "
import json,sys;j=json.load(sys.stdin);r=j['result']['verification']
for v in r['verdicts']: print(f\"{v['label']:16} {v['decided_by']:8} {v['claim']}\")
print('summary:', r['summary']['supported'], 'of', r['summary']['claims'], 'supported')"
