#!/usr/bin/env bash
# End-to-end smoke test against a running gateway (compose, kind, or local).
#   usage: scripts/smoke.sh <base-url> <api-key>
# The key should have burst=3 so the rate-limit check finishes quickly.
set -euo pipefail
BASE=${1:?base url}
KEY=${2:?api key}
AUTH=(-H "Authorization: Bearer ${KEY}" -H "Content-Type: application/json")
BODY='{"model":"fake-model","temperature":0,"messages":[{"role":"user","content":"smoke test"}]}'
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# expect "<description>" <command...>: run the command, fail the script if it fails.
expect() {
  local desc=$1
  shift
  if "$@"; then
    echo "  ok   ${desc}"
  else
    echo "  FAIL ${desc}" >&2
    exit 1
  fi
}

chat() { curl -fsS -D "$TMP/$1.h" -o "$TMP/$1.json" "${AUTH[@]}" -d "${BODY}" "${BASE}/v1/chat/completions"; }
status_of_chat() { curl -s -o /dev/null -w '%{http_code}' "${AUTH[@]}" -d "${BODY}" "${BASE}/v1/chat/completions"; }

hit_rate_limit() {
  local code
  for _ in 1 2 3 4; do
    code=$(status_of_chat)
    [[ "$code" == 429 ]] && return 0
  done
  echo "    last status: ${code}" >&2
  return 1
}

echo "smoke: ${BASE}"
expect "healthz" bash -c "[[ \$(curl -fsS '${BASE}/healthz') == '{\"status\":\"ok\"}' ]]"
expect "readyz (redis + postgres)" bash -c "curl -fsS '${BASE}/readyz' | grep -q '\"ready\":true'"
chat first
expect "first call is a cache MISS" grep -qi '^x-cache: MISS' "$TMP/first.h"
expect "fake provider answered" grep -q '"content":"echo: smoke test"' "$TMP/first.json"
chat second
expect "second call is a cache HIT" grep -qi '^x-cache: HIT' "$TMP/second.h"
expect "rate limit returns 429" hit_rate_limit
curl -fsS "${AUTH[@]}" "${BASE}/v1/usage" > "$TMP/usage.json"
expect "usage recorded (with cached requests)" grep -Eq '"cached_requests":[1-9]' "$TMP/usage.json"
curl -fsS "${BASE}/metrics" > "$TMP/metrics.txt"
expect "metrics exported" grep -q '^llmgw_rate_limited_total' "$TMP/metrics.txt"
echo "smoke: all checks passed"
