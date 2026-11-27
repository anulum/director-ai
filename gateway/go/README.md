# Director-AI Gateway (Go)

Phase 2 of the multi-language refactor. The Go gateway is the
front-door HTTP endpoint clients talk to. In this phase it is a
pure **passthrough proxy** to an upstream OpenAI-compatible API —
the point is to own the Go hop (TLS termination, auth, rate limit,
audit) without yet wiring the Python scoring service. Phase 3 adds
the scoring integration.

## Why a Go front door

- Goroutine-based concurrency gives thousands of simultaneous
  SSE streams per process with flat memory. Python + Uvicorn
  reaches the same throughput only by scaling replicas.
- `net/http` has a mature streaming `Flusher` path that matches the
  SSE behaviour of OpenAI-compatible APIs without reinventing
  anything.
- The gateway is stateless — config on boot, buckets in memory,
  audit to disk. A replica can restart without losing correctness.

## Layout

```
gateway/go/
├── cmd/director-gateway/main.go   # binary entrypoint
├── go.mod / go.sum
├── internal/
│   ├── config/      # env-driven config loader
│   ├── auth/        # API-key middleware + fingerprint
│   ├── ratelimit/   # per-key token bucket
│   ├── proxy/       # upstream passthrough
│   ├── audit/       # JSONL audit sink
│   └── server/      # middleware chain + handlers
├── proto/director/v1/ # generated stubs (Phase 1)
└── bench/passthrough.js # k6 load test
```

## Configuration

All via environment variables so the binary can be dropped into any
process supervisor without a config file.

| Variable | Default | Meaning |
| --- | --- | --- |
| `DIRECTOR_LISTEN_ADDR` | `:8080` | HTTP listen address |
| `DIRECTOR_UPSTREAM_URL` | `https://api.openai.com` | target LLM API |
| `DIRECTOR_UPSTREAM_TIMEOUT_SECONDS` | `30` | per-request timeout |
| `DIRECTOR_API_KEYS` | *(empty)* | comma-separated valid keys |
| `DIRECTOR_API_KEY_TENANT_MAP` | *(empty)* | JSON object binding each API key to its tenant |
| `DIRECTOR_RATE_LIMIT_RPM` | `600` | per-key requests per minute |
| `DIRECTOR_RATE_LIMIT_BURST` | `60` | max tokens in bucket |
| `DIRECTOR_AUDIT_SALT` | — | salt for fingerprint HMAC |
| `DIRECTOR_AUDIT_SALT_FILE` | — | read salt from file |
| `DIRECTOR_AUDIT_LOG` | *(stdout)* | path to JSONL audit sink |
| `DIRECTOR_ALLOW_HTTP_UPSTREAM` | `0` | accept plain-HTTP upstream |
| `DIRECTOR_TRUSTED_PROXIES` | *(empty)* | proxies whose `X-Forwarded-For` is trusted |

If neither `DIRECTOR_AUDIT_SALT` nor `DIRECTOR_AUDIT_SALT_FILE` is
set, the legacy constant `director-ai-audit-v1` is used so
fingerprints stay comparable with older deployments. Production
deployments should override.

Empty `DIRECTOR_API_KEYS` disables authentication — useful in
integration tests, never in production; the binary prints a warning
at startup.

The tenant of a request comes from its key, never from the client.
`DIRECTOR_API_KEY_TENANT_MAP` binds each key to one tenant, for example
`{"sk-acme": "acme"}`. It is validated as the Python server validates
`api_key_tenant_map`: no blank, padded or repeated key, and every tenant
1–128 letters, numbers, dots, underscores, colons and dashes, starting with
a letter or number. Its keys are API keys too, so a gateway configured with
only a map still requires a key. A request may send `X-Tenant-ID`, but it
must name the key's own tenant: another tenant, or a key the map does not
bind, gets 403. Without a map, any non-empty `X-Tenant-ID` gets 403.

A request without a key is rate-limited by its client address. That address
is the connection's peer: the gateway ignores a client's own
`X-Forwarded-For`, since anyone can write it. Behind a load balancer or
another proxy, list it in `DIRECTOR_TRUSTED_PROXIES` as comma-separated CIDR
ranges or addresses, for example `10.0.0.0/8, 192.0.2.7`. The gateway then
walks a trusted peer's `X-Forwarded-For` from the right, skipping trusted
hops, and the first hop that is not trusted is the client; a hop that is not
an address ends the walk at the peer. Upstream, the gateway sends that
client address as `X-Forwarded-For`, replacing the header the client sent,
so a server behind it that trusts the gateway's header limits the same
client.

## Endpoints

| Path | Behaviour |
| --- | --- |
| `GET /health`, `/healthz`, `/ready` | returns `{"status":"ok"}` |
| `/v1/*` | passthrough to `DIRECTOR_UPSTREAM_URL` |
| `GET /metrics` | scoring outcomes by reason, Prometheus text format |

## Request pipeline

```
client ──► requestID ──► auth ──► audit ──► rate ──► proxy ──► upstream
                                     │
                                     └─► JSONL audit sink
```

- `requestID` echoes `X-Request-ID` or mints one.
- `auth` validates `Authorization: Bearer` / `X-API-Key` and
  stamps the audit fingerprint onto the request context.
- `audit` captures status + bytes + latency + fingerprint.
- `rate` token-bucket per fingerprint (or remote host in no-auth
  mode). 429 + `Retry-After` on overflow.
- `proxy` forwards path, query, headers (hop-by-hop stripped) and
  body. Streams SSE chunks with `Flusher`.

## Running

```bash
# From the repo root
cd gateway/go
go build -o director-gateway ./cmd/director-gateway

DIRECTOR_API_KEYS="sk-test-1,sk-test-2" \
DIRECTOR_AUDIT_SALT="deployment-local" \
./director-gateway
```

## Testing

```bash
cd gateway/go
go test ./...
```

Coverage (Phase 2):

- `config` — 8 cases (defaults, env overrides, salt file, invalid
  timeout, invalid RPM, HTTPS enforcement, key splitting)
- `auth` — 13 cases (fingerprint stability, salt sensitivity, 16-hex
  length, exempt paths, no-auth mode, missing/wrong/valid key,
  context propagation, key rotation, Bearer precedence, extract
  edge cases)
- `ratelimit` — 10 cases (unlimited mode, burst, refill, cap, per-key
  isolation, 429 body + Retry-After, X-Forwarded-For, port strip,
  concurrency, reset)
- `proxy` — 7 cases (scheme validation, body/status passthrough,
  path+query, SSE chunk streaming, 502 on unreachable, auth
  forwarding on/off, hop-by-hop strip)
- `audit` — 7 cases (JSONL round-trip, auto-timestamp, concurrency,
  file perms 0o600, append-across-reopen, unwritable path, nil
  writer fallback)
- `server` — 5 integration cases (health open, 401 without key,
  end-to-end with echo + audit record, 429 enforcement, X-Request-ID
  echo)

## Benchmark source qualification

The required CI lint job checks `bench/passthrough.js` with TypeScript 6.0.3,
full `strict` JavaScript checking, `exactOptionalPropertyTypes` and
`skipLibCheck: false`, using the actual `@types/k6` 2.3.1 declarations.
Node tools and tests use their separate Node host profile. The native profile
uses Node.js 26.13.1 and k6 2.3.0 on Linux x86-64; it does not certify other hosts.

From the repository root, with the pinned k6 binary installed:

```bash
npm --prefix packages/vercel-ai ci --ignore-scripts --no-audit --no-fund
npm --prefix gateway/go/bench ci --ignore-scripts --no-audit --no-fund
K6_BINARY="$(command -v k6)" npm --prefix gateway/go/bench test
npm --prefix gateway/go/bench run docs
```

The test command explicitly prepares the locked upstream declaration before
checking. The publisher's refined `responseType` optional property includes
`undefined`, contrary to its base interface under exact optional typing. The
preparation command accepts only the original or corrected SHA-256 and changes
that property to `Exclude<RT, undefined>`. The original package, APIs and MIT
licence remain; the installed declaration is locally corrected, not an
unmodified publisher payload. Explicit `undefined` remains invalid, matching
the native HTTP API. A publisher update requires review of the correction and
full requalification, rather than accepting new bytes or relaxing the compiler.

Tests invoke the real k6 binary: they inspect its schedule, reject an invalid
host import and response member, and send one loopback HTTP request with and
without a gateway key. These are functional host/benchmark-source checks, not
Go gateway load tests, model inference or comparative performance measurements.
Node coverage includes the complete preparation tool and both test files at
100% lines, branches and functions. The benchmark itself runs in k6, not Node;
no V8 coverage claim is made for that native script. CI also audits the complete
benchmark dependency lock with failures blocking at every head.

## Benchmarking

`bench/passthrough.js` is a k6 scenario that hammers the gateway's
`/v1/chat/completions` endpoint against a fake upstream. Install k6
from <https://k6.io> or `apt install k6`, then run:

```bash
# spin up a mock upstream
go run ./cmd/director-gateway &  # with DIRECTOR_UPSTREAM_URL=http://localhost:9001

DIRECTOR_URL=http://localhost:8080 \
DIRECTOR_KEY=sk-test-1 \
DIRECTOR_VUS=100 \
DIRECTOR_DURATION=30s \
k6 run gateway/go/bench/passthrough.js
```

Thresholds in the script flag `http_req_duration` p95 > 500 ms and
failure rate > 1%. Numbers should **not** be quoted as fact until
they come from a run on representative hardware with a real
upstream; Gemini-style "8-12× speedup" claims are explicitly out of
scope for this phase.

## Scoring integration (Phase 3)

When `DIRECTOR_SCORING_ADDR` is set, the gateway wraps the proxy
with a scoring middleware that:

1. buffers the upstream response (chat-completion JSON only),
2. extracts the assistant message,
3. calls `director.v1.CoherenceScoring/ScoreClaim` over gRPC,
4. stamps `X-Coherence-Score` + `X-Coherence-Halted` response
   headers, and
5. rewrites halted responses as HTTP 422 with a JSON error body.

Additional env vars:

| Variable | Default | Meaning |
| --- | --- | --- |
| `DIRECTOR_SCORING_ADDR` | *(empty)* | `host:port` of the gRPC scoring server |
| `DIRECTOR_SCORING_TIMEOUT_MS` | `2000` | per-RPC timeout |
| `DIRECTOR_STREAM_POLICY` | `refuse` | `refuse` or `passthrough_unscored` |
| `DIRECTOR_SCORING_FAILURE` | `fail_closed` | `fail_closed` or `fail_open` |

Clients may tighten the scoring server's threshold per request with
`X-Coherence-Threshold: 0.72`, never loosen it: the server applies the
stricter of the two. A value that is not a number in (0, 1] gets 400
`bad_threshold`, before the upstream is called.

A streamed response cannot be scored here. By default it gets 406
`stream_scoring_unavailable`, whether `Accept: text/event-stream` or the
request body asked for it. `DIRECTOR_STREAM_POLICY=passthrough_unscored`
forwards it unscored, stamped `X-Coherence-Unscored: stream`.

When scoring fails, the gateway answers 503 `scoring_unavailable` and sends
none of the upstream body. `DIRECTOR_SCORING_FAILURE=fail_open` forwards the
unscored response with `X-Coherence-Error: scoring unavailable` instead.

`/metrics` counts each refusal and each unscored forward by reason in
`director_gateway_scoring_outcomes_total`: `bad_threshold`,
`stream_scoring_unavailable`, `stream_passthrough_unscored`,
`scoring_unavailable` and `scoring_failed_open`.

The Python-side server lives in `src/director_ai/grpc_scoring.py`;
run it with `make grpc-scoring` or `python -m
director_ai.grpc_scoring`.

## A/B benchmark

`bench/ab_bench.sh` boots a mock upstream, then runs k6 twice — once
with scoring off and once with the Python gRPC sidecar in place —
and writes k6 summaries to `bench/out/`. No numbers are quoted
until they come from a run on representative hardware.

With `jq` installed, the summary prints request and failure counts plus p95
and p99 latency in milliseconds. Both flat and nested k6 metric exports are
accepted; the runner explicitly exports both percentiles. Set
`DIRECTOR_BENCH_OUT_DIR` to choose a different output directory.
The failure count uses the rate metric's `passes` counter: it counts requests
for which `http_req_failed` is true.

```bash
make ab-bench          # defaults: VUS=50 DURATION=30s
```

## Not in this phase

- Streaming scoring integration (requires SSE parsing + a `ScoreStream`
  wrapper around the upstream token stream).
- Distributed rate limiting across replicas (Redis backend).
- Circuit breaker on upstream errors.
- Structured metrics (Prometheus or OpenTelemetry).
- TLS termination on the gateway itself (still recommend a
  reverse proxy / load balancer in front).

## Failure response messages

An unreachable upstream returns 502 with the fixed JSON message
`upstream unreachable`. Scoring transport failures retain the upstream response
and set `X-Coherence-Error: scoring unavailable`, so clients can detect that the
optional score is absent. Native HTTP/gRPC error details are logged on the
server and do not enter these response bodies or headers.
