<!--
SPDX-License-Identifier: Apache-2.0
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
Director-AI — Streaming halt cookbook
-->

# Streaming Halt

Post-hoc review catches the hallucination too late — by the time
the user reads paragraph three, the fabricated number is already
cached in their summary. Streaming halt severs the token stream
the moment coherence crosses a floor. This guide walks through
the three halt mechanisms the kernel ships with, how to observe
them, and where to put the ceiling for different deployment
profiles.

## Minimal reproduction

Use fixed example scores to observe the kernel independently of model
calibration. The callback receives the accumulated text. In a service,
supply the score from the configured verifier.

```python
from director_ai.core.runtime.streaming import StreamingKernel

tokens = ["Report", " verified.", " Unsupported claim."]
scores = {
    "Report": 0.90,
    "Report verified.": 0.85,
    "Report verified. Unsupported claim.": 0.20,
}


def coherence(accumulated: str) -> float:
    """Return the score supplied for this sample prefix."""
    return scores[accumulated]


kernel = StreamingKernel(
    hard_limit=0.4,
    window_size=4,
    window_threshold=0.5,
    trend_window=4,
    trend_threshold=0.25,
)
session = kernel.stream_tokens(tokens, coherence_callback=coherence)
assert session.halted
assert session.halt_reason.startswith("hard_limit")
prefix = "".join(session.tokens[: session.halt_index])
assert prefix == "Report verified."
assert session.events[-1].token == " Unsupported claim."
print("halted:", session.halt_reason)
print("prefix:", prefix)
```

The session trace retains the trigger. The example slices the output
prefix before that token. The kernel checks three conditions on the supplied
scores:

* `hard_limit` — one token's coherence drops below 0.4 → halt.
* `window_avg` — the four-token average dips below 0.5 → halt.
* `downward_trend` — coherence fell by more than 0.25 over the
  last four tokens → halt.

## Which halt triggers when

| Halt mechanism | Catches | Misses |
| --- | --- | --- |
| `hard_limit` | Abrupt fabrications ("…instead, the answer is 42") | Gradual drift — each token is individually plausible |
| `window_avg` | Short-burst hallucinations — two or three consecutive off-source tokens | One borderline token in otherwise clean output |
| `downward_trend` | Slow drift into speculation, where no single token crosses the floor but the whole passage walks off-source | Flat but wrong responses — coherence stays stable at a wrong value |

The three are complementary; keeping all of them on gives the
broadest catch. Tune the thresholds per deployment:

* **Sensitive domains** — evaluate false halts and missed unsupported
  claims before setting thresholds or changing the window.
* **Creative writing / general chat** — measure how the scorer handles
  stylistic variation before making the halt policy stricter.
* **Code generation** — defer to `director_ai.core.verification`
  (AST + type check) rather than coherence scores; the kernel
  still catches policy violations but the scoring channel is not
  the primary signal.

## Live token observation

Continue with the same tokens and scorer callback.

`StreamingKernel.stream_tokens` accepts a list of
`TokenTraceCallback` objects (see
`director_ai.core.observability`). Each callback receives trace events, including the trigger token that
a hard halt withholds from the output:

```python
from director_ai.core.observability import (
    TokenTraceCallback,
    TokenTraceEvent,
)


class PrintCallback(TokenTraceCallback):
    """Record trace events and print their scores."""

    def __init__(self) -> None:
        """Start with an empty trace."""
        self.events: list[TokenTraceEvent] = []

    def on_token(self, event: TokenTraceEvent) -> None:
        """Record one token event."""
        self.events.append(event)
        print(f"{event.index:02d} score={event.coherence:.3f}")


trace = PrintCallback()
traced_kernel = StreamingKernel(hard_limit=0.4)
session = traced_kernel.stream_tokens(
    iter(tokens),
    coherence_callback=coherence,
    trace_callbacks=[trace],
    tenant_id="acme-corp",
    request_id="sample-request",
)
assert trace.events[-1].halted
assert trace.events[-1].request_id == "sample-request"
```

The same protocol wires into Langfuse via
`LangfuseTokenCallback(client)` — one trace per `request_id`, one
span and one `coherence` score entry per token, one trace update
at `on_stream_end` with the halt reason. Token text defaults to a
truncated SHA-256 hash; pass `record_token_text=True` when the
deployment has a legal basis for storing raw assistant output.

## Seeing it in the browser

`demo/streaming_halt_live.py` is a Gradio app that streams one
token at a time with a live coherence gauge. Three scenarios
ship: a truthful stream, an abrupt hard-halt case, and a gradual
drift trend-halt. Run locally:

```bash
pip install -e ".[demo]"
python demo/streaming_halt_live.py
```

The app uses the same `TokenTraceCallback` hook — the demo's
queue-based sink is a concrete example of pushing tokens to a UI
without stalling the scoring loop.

## Edge runtime

`backfire-kernel/crates/backfire-wasm` builds the halt check as a
WebAssembly module that any browser, Cloudflare Worker,
or Deno runtime can load. The WASM path covers the halt decision
only; the host must supply a coherence score per token (typically
a quantised Transformers.js model running in a Web Worker). Build
and run the browser example:

```bash
make wasm-build
cd backfire-kernel/crates/backfire-wasm
python3 -m http.server 8000 --bind 127.0.0.1
```

Open `http://127.0.0.1:8000/example/`. Serving the crate root lets the
page load its generated module and binary from `pkg/`.

The supported host targets live in
[WASM Runtime](../deployment/wasm-runtime.md).

## Audit and forensics

`StreamSession` carries the full token trace after the stream
ends. The `.events` list has one `TokenEvent` per observed token
including its coherence, timestamp, and any halt evidence; the
`halt_evidence_structured` attribute (when a `CoherenceScorer` is
passed in) lists the top-K contradicting source chunks with their
NLI scores. It also carries trace attribution: fact source,
retrieval path, scorer path, token offset, threshold, and the halt
margin. With the advanced causal verifier installed, a counterfactual
diagnostic tests each retrieved fact as
a single intervention and reports which branch would have prevented
the halt. This is the artefact to hand to an incident reviewer — it
shows *which* token failed, *which* source document contradicted it,
and which fact branch explains the halt boundary.

## Operating notes

* **Scoring every token is the slow path.** `score_every_n=4` with
  `adaptive=True` keeps the cadence low during high-coherence
  sections and accelerates to per-token when coherence dips.
* **Always keep the hard limit.** Lower to 0.2 if you tolerate
  borderline outputs, but do not disable it — a single
  low-coherence token is the strongest signal you have.
* **Benchmark on your text.** The AggreFact per-dataset mean
  (75.6% BA for FactCG at threshold 0.5) is a baseline; your
  retrieval quality and your dialogue style dominate the numbers
  more than any single parameter.
* **Pair with the gateway risk router.** The Go middleware in
  `gateway/go/internal/risk` refuses obvious attacks before any
  streaming happens, so the streaming kernel only sees prompts
  that cleared the gateway's budget check.

## See also

- [`docs-site/cookbook/long-context-rag-drift.md`](./long-context-rag-drift.md)
  — chunked NLI strategies when a response is long enough that the
  three halt mechanisms cannot localise the drift on their own.
- [`docs-site/cookbook/multi-agent-handoff-failures.md`](./multi-agent-handoff-failures.md)
  — catching the same drift across agent boundaries with
  `HandoffScorer` + `SwarmGuardian`.
- `docs/BENCHMARKS.md` — tiered scorer latency and AggreFact
  per-dataset breakdown.
