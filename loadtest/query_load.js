// k6 load test for the /query endpoint, asserting the PRD latency targets.
//
//   BASE_URL=http://localhost:8000 TOKEN=<bearer> k6 run loadtest/query_load.js
//
// Thresholds encode the PRD goals: P95 end-to-end < 3s and a low error rate. Tune `vus`
// and `duration` to your target concurrency.
import http from "k6/http";
import { check, sleep } from "k6";

const BASE_URL = __ENV.BASE_URL || "http://localhost:8000";
const TOKEN = __ENV.TOKEN || "";

export const options = {
  scenarios: {
    steady: {
      executor: "ramping-vus",
      startVUs: 0,
      stages: [
        { duration: "30s", target: 25 },
        { duration: "2m", target: 50 },
        { duration: "30s", target: 0 },
      ],
    },
  },
  thresholds: {
    // PRD: P95 end-to-end < 3s.
    http_req_duration: ["p(95)<3000"],
    http_req_failed: ["rate<0.01"],
  },
};

const QUERIES = [
  "why did the checkout deployment fail?",
  "what caused the API latency to rise?",
  "how do we remediate database connection timeouts?",
  "what is the release cycle?",
];

export default function () {
  const payload = JSON.stringify({
    query: QUERIES[Math.floor(Math.random() * QUERIES.length)],
  });
  const params = {
    headers: {
      "Content-Type": "application/json",
      ...(TOKEN ? { Authorization: `Bearer ${TOKEN}` } : {}),
    },
  };
  const res = http.post(`${BASE_URL}/query`, payload, params);
  check(res, {
    "status is 200": (r) => r.status === 200,
    "has answer": (r) => r.json("answer") !== undefined,
  });
  sleep(1);
}
