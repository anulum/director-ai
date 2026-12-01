# Director-AI Gateway (Go)

The Go gateway forwards HTTP requests to an upstream OpenAI-compatible API.
It handles API-key authentication, rate limiting and audit logging. Set
`DIRECTOR_SCORING_ADDR` to enable [response scoring](#response-scoring-over-grpc)
through the Python gRPC service.

## Why a Go front door

- The proxy uses `net/http` to flush server-sent events (SSE) during
  passthrough.
- Each replica loads its configuration at startup and keeps rate-limit
  buckets in memory. Audit output goes to stdout or a local JSONL file.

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
│   ├── scoring/     # response middleware and gRPC client
│   └── server/      # middleware chain + handlers
├── proto/director/v1/ # generated scoring service bindings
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
| `/v1/*` | forwards to `DIRECTOR_UPSTREAM_URL`, with optional scoring of assistant responses |
| `GET /metrics` | scoring outcomes by reason, Prometheus text format |

## Request pipeline

```
client → request ID → auth → audit → optional risk budget → rate limit
       → optional response scoring → proxy → upstream
```

- `requestID` echoes `X-Request-ID` or mints one.
- `auth` validates `Authorization: Bearer` / `X-API-Key` and
  stamps the audit fingerprint onto the request context.
- `audit` captures status + bytes + latency + fingerprint.
- `rate` token-bucket per fingerprint (or remote host in no-auth
  mode). 429 + `Retry-After` on overflow.
- When enabled, response scoring wraps the proxy and evaluates the assistant
  response before it reaches the client.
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

The suite exercises the assembled HTTP pipeline, including upstream
forwarding, tenant binding, rate limits, audit output and scoring policies.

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

`bench/passthrough.js` sends load to the gateway's `/v1/chat/completions`
endpoint. With the gateway and its upstream already running, use the pinned
k6 binary from the repository root:

```bash
DIRECTOR_URL=http://localhost:8080 \
DIRECTOR_KEY=sk-test-1 \
DIRECTOR_VUS=100 \
DIRECTOR_DURATION=30s \
k6 run gateway/go/bench/passthrough.js
```

The thresholds flag p95 request duration above 500 ms and a failure rate
above 1%. Use representative hardware and a real upstream for performance
claims.

## Response scoring over gRPC

When `DIRECTOR_SCORING_ADDR` is set, the scoring middleware buffers the
upstream response to inspect its status, media type and body. An explicit
streaming request can take the separate stream path described below. The
middleware forwards upstream errors, unexpected media types and JSON with
no assistant message content without calling the scorer.

For an eligible response, the middleware sends the assistant message to
`director.v1.CoherenceScoring/ScoreClaim`. A verdict adds `X-Coherence-Score`
and `X-Coherence-Halted` headers. If the verdict halts the response, the
gateway replaces the body with a JSON error and returns HTTP 422.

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

By default, a POST with `Accept: text/event-stream` gets 406
`stream_scoring_unavailable` before forwarding. The gateway also returns 406
if the upstream responds with a successful event stream, including when the
request body asked for one. `DIRECTOR_STREAM_POLICY=passthrough_unscored`
forwards streams with the `X-Coherence-Unscored: stream` header.

When an attempted scoring RPC fails, the gateway answers 503
`scoring_unavailable` and discards the upstream body. Set
`DIRECTOR_SCORING_FAILURE=fail_open` to forward the unscored response with
`X-Coherence-Error: scoring unavailable`.

`/metrics` counts each refusal and each unscored forward by reason in
`director_gateway_scoring_outcomes_total`: `bad_threshold`,
`stream_scoring_unavailable`, `stream_passthrough_unscored`,
`scoring_unavailable` and `scoring_failed_open`.

Install the Python service with `pip install 'director-ai[grpc]'`. For a local
deployment, run the scorer and set the gateway's `DIRECTOR_SCORING_ADDR` to
`127.0.0.1:50052`:

```bash
python -m director_ai.grpc_scoring --listen 127.0.0.1:50052
```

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

## Deployment boundaries

- Each replica enforces its own rate limit.
- Terminate client TLS at a reverse proxy or load balancer in front of the
  gateway.
- The gateway's connection to the scorer uses plaintext gRPC. Client-facing
  TLS ends at the front proxy. Keep the scorer on loopback as shown above,
  or protect the scoring connection with a separate secure transport.

## Failure response messages

An unreachable upstream returns 502 with the fixed JSON message
`upstream unreachable`. Failed scoring RPCs return 503 by default.
With `DIRECTOR_SCORING_FAILURE=fail_open`, the gateway forwards the upstream
body with `X-Coherence-Error: scoring unavailable`. Native HTTP and gRPC error
details go to the server logs.
