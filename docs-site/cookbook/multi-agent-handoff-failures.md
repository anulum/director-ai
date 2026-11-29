# Multi-Agent Handoff Failures

One agent's output is the next agent's prompt. When a researcher
hallucinates a number and hands off to a writer, the writer confidently
restates it; by the time a reviewer spots the error the final document
has already travelled three links down the chain. This cookbook shows
how to catch that failure at the handoff boundary with
`SwarmGuardian.score_handoff` and a `HandoffScorer`, and how to stop the
rest of the chain with a cascading quarantine.

Every code block on this page runs as written, in order;
`tests/test_cookbook_multi_agent_handoff.py` executes them.

## Minimal reproduction

```python
from director_ai.agentic.agent_profile import AgentProfile
from director_ai.agentic.handoff_scorer import HandoffScorer
from director_ai.agentic.swarm_guardian import SwarmGuardian

context = "ANULUM reported CHF 4.2M in revenue for FY2025 (audited)."

guardian = SwarmGuardian(hallucination_threshold=0.6, cascade_halt=True)
for agent_id, threshold in (("researcher", 0.65), ("writer", 0.55), ("reviewer", 0.6)):
    guardian.register_agent(
        AgentProfile(agent_id=agent_id, role=agent_id, coherence_threshold=threshold)
    )
handoff = HandoffScorer(threshold=0.4)

# A grounded handoff passes.
grounded = guardian.score_handoff(
    "researcher",
    "writer",
    "ANULUM reported CHF 4.2M in revenue for FY2025, audited.",
    context,
    scorer=handoff,
)
assert not grounded.should_halt

# The researcher hallucinates.
research_output = "ANULUM posted CHF 7.8M in 2025, up from CHF 3.1M in 2024."
result = guardian.score_handoff(
    "researcher", "writer", research_output, context, scorer=handoff
)

if result.should_halt:
    # The writer never sees the wrong number, and every agent that took the
    # researcher's output is stopped with it.
    print(f"BLOCKED at handoff: {result.reasons}")
    quarantined = guardian.quarantine_agent(
        "researcher", reason="ungrounded revenue figure"
    )
    print(quarantined)  # ['researcher', 'writer']
```

`score_handoff` returns a `HandoffResult`: the divergence `score`
(0 grounded, 1 hallucinated), `should_halt`, the `reasons`, and a
`safety_event` for trace explorers and tenant-safe audit logs, whose
`hook_id` is `swarm.guardian.handoff`.

## What this catches

* **Unsupported figures**: `7.8M` and `3.1M` share too little with the
  source context, so the handoff's divergence (0.7) exceeds the scorer's
  threshold (0.4) and `should_halt` is true. The default scorer measures
  keyword overlap; pass `HandoffScorer(nli_scorer=CoherenceScorer(...))` to
  judge each handoff with NLI instead.
* **A tainted chain**: `SwarmGuardian` records who handed off to whom.
  With `cascade_halt=True`, quarantining an agent also quarantines every
  agent that received its output, and the agents downstream of those.
* **A quarantined sender**: any later handoff from it is refused outright,
  whatever its content:

```python
again = guardian.score_handoff(
    "researcher", "writer", "Revenue was CHF 4.2M.", context, scorer=handoff
)
print(again.should_halt, again.reasons)
# True ['source agent quarantined: ungrounded revenue figure']
```

## Diagnosing with the swarm metrics

```python
from director_ai.agentic.swarm_metrics import SwarmMetrics

metrics = SwarmMetrics(hallucination_threshold=0.4)
for scored in (grounded, result):
    metrics.record_handoff(scored.from_agent, scored.to_agent, scored.score)
metrics.record_quarantine("researcher")
metrics.record_quarantine("writer", cascade=True)

report = metrics.report()
print(report["agents"]["researcher"]["hallucination_rate"])  # 0.5
print(report["swarm"]["cascade_events"])  # 1
```

A rising `hallucination_rate` for one agent while others stay flat is a
sign that agent needs either a stricter `AgentProfile.coherence_threshold`
or a broader knowledge base. Cascade events above zero are an escalation
signal: a hallucination left one agent and reached others before it was
caught.

## LangGraph

`director_ai.integrations.langgraph_swarm.guardian_edge` turns a guarded
handoff into a LangGraph conditional edge. The function it returns reads
the state's last message and its context, scores the handoff, and returns
the next node, or `"__end__"` after quarantining the sender. Pass it to
`graph.add_conditional_edges("researcher", edge)`; it can also be called
directly:

```python
from director_ai.integrations.langgraph_swarm import guardian_edge

edge_guardian = SwarmGuardian()
edge_guardian.register_agent(
    AgentProfile(agent_id="researcher", coherence_threshold=0.65)
)
edge_guardian.register_agent(AgentProfile(agent_id="writer", coherence_threshold=0.55))
edge = guardian_edge(
    edge_guardian, "researcher", "writer", scorer=HandoffScorer(threshold=0.4)
)

state = {
    "context": context,
    "messages": [{"role": "assistant", "content": research_output}],
}
print(edge(state))  # __end__
```

`SwarmGraphBuilder` in the same module collects guarded edges for a whole
graph.

Repository locations:

* `src/director_ai/agentic/{swarm_guardian,handoff_scorer,agent_profile,swarm_metrics}.py`
* `src/director_ai/integrations/langgraph_swarm.py`
* Tests: `tests/test_swarm_guardian.py`, `tests/test_handoff_scorer.py`,
  `tests/test_agent_profile.py`, `tests/test_swarm_metrics.py`

## Operating notes

* Run the swarm guard in-process with the scorer; cross-process RPC
  doubles tail latency on every handoff.
* Without a `scorer=`, `score_handoff` judges against the sender's own
  `AgentProfile.coherence_threshold`: a handoff halts when its divergence
  exceeds `1 - coherence_threshold`. With a `HandoffScorer`, the scorer's
  `threshold` decides. Use a stricter scorer on edges into high-stakes
  receivers, such as a legal writer.
* Quarantine is the halt signal. Poll `guardian.is_quarantined(agent_id)`
  before an agent acts, and page a human when `quarantine_agent` returns
  more than one agent.
* If the same agent trips halts every run, the fix is almost always
  to add missing facts to the knowledge base, not to lower the
  threshold.
