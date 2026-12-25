// Optional k6 load test for llm-gateway (non-streaming mixed cache + smart routing).
//
//   docker run --rm -i --network host grafana/k6 run \
//     -e BASE_URL=http://127.0.0.1:8080 -e API_KEY="$KEY" - < loadtest/k6-chat.js

import http from "k6/http";
import { check } from "k6";
import { Counter } from "k6/metrics";

const BASE_URL = __ENV.BASE_URL || "http://localhost:8080";
const API_KEY = __ENV.API_KEY || "";
const MODEL = __ENV.MODEL || "smart-chat";

const cacheHits = new Counter("llmgw_load_cache_hits");

export const options = {
  scenarios: {
    mixed_traffic: {
      executor: "ramping-arrival-rate",
      startRate: 10,
      timeUnit: "1s",
      preAllocatedVUs: 20,
      maxVUs: 100,
      stages: [
        { target: 40, duration: "10s" },
        { target: 40, duration: "20s" },
        { target: 0, duration: "5s" },
      ],
    },
  },
  thresholds: {
    http_req_failed: ["rate<0.01"],
    http_req_duration: ["p(95)<500"],
  },
};

const headers = {
  "Content-Type": "application/json",
  Authorization: `Bearer ${API_KEY}`,
};

export default function () {
  const r = Math.random();
  let content = `Summarize item ${__VU}-${__ITER}`;
  if (r < 0.3) {
    content = "What is a token bucket?";
  } else if (r < 0.6) {
    content = "Compare Redis token bucket vs sliding log trade-offs and design a resilient architecture.";
  }
  const res = http.post(
    `${BASE_URL}/v1/chat/completions`,
    JSON.stringify({ model: MODEL, temperature: 0, messages: [{ role: "user", content }] }),
    { headers },
  );
  check(res, { "status 200": (resp) => resp.status === 200 });
  if (res.headers["X-Cache"] === "HIT") {
    cacheHits.add(1);
  }
}
