# Coverage exclusions — tracked branch-edge baseline

Status of the CI coverage gate and the documented remainder between the
measured figure and a literal 100 % line+branch score.

## Measurement source

- CI workflow run `29051155653` (commit `287d1a7d0346bc42d09025f6f1697be0e7010540`),
  job "Test (Python 3.12)": **99.80 %** total coverage — 44 117 statements,
  41 missed, 13 348 branches, 73 partial. Gate: `--cov-fail-under=97`.
- The CI `test` job installs the core + dev dependency set only. Optional
  extras (chromadb, crewai, z3, faiss, …) are exercised by the dedicated
  `Test extras (…)` matrix jobs, which do not contribute to this figure.

## Missed statements: resolved (2026-07-10)

All 41 missed statements from the measurement above were addressed in one
wave — dedicated tests in the owning per-module test surfaces for 15 modules
(Chroma embedding adapter, config validation bounds, licence signature
malformation, tuner-loader guards, FAISS `ivf_nlist` validation, LangGraph
node validation, guard z3 factory error path, closed audit-log contract,
Python sentence-splitter fallback, and others), plus removal of two
structurally unreachable `union == 0` guards in
`core/scoring/lexical_signals.py` (both sit behind emptiness checks that
already guarantee a non-empty union).

**CI-confirmed** (run `29218718368`, commit `9ce2c76d`, job "Test
(Python 3.12)"): 45 274 statements, **0 missed**, **48** partial branch
edges, total **99.91 %**. The per-file edge table below matches that run
exactly — the WCA-3 self-consistency signal
(`scoring/self_consistency.py` + the review-pipeline fusion seam,
commits `99dfaecc` + `11bb81bc`) landed at 100 % statements and
branches; its `_review_pipeline.py` insertion renumbered that file's
four long-standing edges (+74 lines, arcs otherwise identical) and
briefly introduced a 49th edge (untested supplied-scorer branch of
`enable_self_consistency`, run `29218014990`), closed the same night
by a dedicated test in `9ce2c76d` rather than by widening this ledger.
(Previous confirmations: run `29207146048` at commit `6810a0d8`,
45 165 statements — WCA-9 fusion strategies
(`retrieval/vector_store/fusion.py`) and tenant-isolation guard
(`retrieval/vector_store/tenant_guard.py`, +153 statements over
`5ff07422` + `6810a0d8`) at 100 %, edge table untouched;
run `29203567997` at commit `e189e68e`,
45 012 statements — the WCH-8 rails-as-config loader
(`integrations/rails_config.py` +162 statements) at 100 %, as were
WCF-1 (run `29196919122` at commit
`00f3d9a2`, 44 850 statements), the WCA-10 SSE endpoint (run
`29182000493` at commit `b21dc4ff`, 44 688 statements), and the WCH-3
proxy broadening (run `29180899194` at commit `3f59fcec`, 44 596
statements); run `29171385300` at commit
`2a2bdfbb`, 44 465 statements — the WCB-7 finetune decomposition
initially re-shaped the `finetune_api.py` entry, module-reload and
pre-split-failure tests then closed every split edge, the baseline fell
50 → 48, and the same commit removed the hash-seed-dependent
`has_cycle` coverage flake by iterating graph nodes in sorted order;
run `29169607735` at commit `256892b0`, 44 432 statements, 50 edges after
WCA-7 and runtime licence-tier enforcement; run `29151154365` at commit `21282dc7`, 44 389
statements after the WCA-4
conformal-review intervals; run `29149449959` at commit
`00e1b8f9`, 44 363 statements after the WCB-2 follow-up `_task_accel`
binding; run `29147266122` at commit `82236e4e`, 44 357 statements
after the WCB-6 safety-dashboard decomposition; run `29136571356` at
commit `92e38750`, 44 331 statements after the WCB-5 release-gate
decomposition; run `29127043353` at commit `b51601bd`, 44 309
statements after the WCB-4 vector-store decomposition; run
`29116702160` at commit `90d46433`, 44 287 statements after the WCB-3
guard decomposition; run `29104405247` at commit `e699b2ca`, 44 221
statements after the WCB-2 NLI decomposition; run `29070724970` at
commit `f57b8867`, 44 178 statements; run `29059290946` at 52 edges
before the WCB-1 scorer decomposition closed two `_heuristic_factual`
edges.)

## Remaining exclusions: partial branch edges

The remainder are partial branch edges (`x->y` arcs never taken) in files
whose statements are fully covered. They fall into three categories:

| Category | Meaning |
| --- | --- |
| loop-edge | Backward arc (`y < x`): a loop's final iteration never leaves via that arc (e.g. `for … if match: return` exhausting without the early exit in one direction). |
| skip-edge | Forward arc: a defensive condition whose false path is only reachable under object states no public API produces today. |
| extras-gated | Arc taken only when an optional extra is present/absent in a combination the core CI job does not produce; the behaviour itself is covered by the extras matrix jobs or the floor job. |

Baseline as of run `29218718368` (48 branch edges, per file):

| File | Edges | Category |
| --- | --- | --- |
| core/citation_grounding/citations.py | 112->117 | skip-edge |
| core/containment/detector.py | 230->227 | loop-edge |
| core/cyber_physical/hook.py | 138->140 | skip-edge |
| core/defense_genome/registry.py | 140->144 | skip-edge |
| core/federated_privacy/accountant.py | 200->208 | skip-edge |
| core/federated_privacy/rdp_accountant.py | 216->224 | skip-edge |
| core/financial_services/banking_policy.py | 319->317 | loop-edge |
| core/knowledge_graph/graph.py | 198->191 | loop-edge |
| core/license.py | 385->389 | skip-edge |
| core/meta_guard/adjuster.py | 160->166 | skip-edge |
| core/meta_guard/analyzer.py | 244->240 | loop-edge |
| core/multimodal_guard/encoders.py | 194->202 | extras-gated |
| core/multimodal_guard/verifier.py | 229->237 | extras-gated |
| core/runtime/correction.py | 276->278, 278->280, 280->282 | skip-edge |
| core/safety/injection.py | 519->524 | skip-edge |
| core/scoring/_nli_export.py | 139->147 | extras-gated |
| core/scoring/lexical_signals.py | 113->115, 119->121 | loop-edge |
| core/scoring/_divergence.py | 359->370, 365->370, 404->424 | skip-edge |
| core/scoring/_review_pipeline.py | 521->534, 529->534, 565->569, 747->752 | skip-edge |
| core/scoring/scorer.py | 498->501 | skip-edge |
| core/self_evolving/calibration.py | 63->61 | loop-edge |
| core/symbolic_chain/prover.py | 115->114 | loop-edge |
| core/tenant.py | 243->242 | loop-edge |
| core/trace_safe/oracle.py | 137->134 | loop-edge |
| core/verification/code_verifier.py | 102->104, 106->94 | loop-edge |
| core/verification/tool_call_verifier.py | 124->109, 171->185 | loop-edge |
| finetune_api.py | 157->163, 192->206 | skip-edge |
| integrations/crewai_swarm.py | 79->86 | extras-gated |
| integrations/inference_server_hooks.py | 203->206, 383->386 | extras-gated |
| integrations/langchain.py | 78->81 | extras-gated |
| integrations/langgraph.py | 104->107 | skip-edge |
| routers/process.py | 67->72, 173->182, 279->248 | skip-edge |
| routers/scoring.py | 65->70, 238->243 | skip-edge |

## Ratchet rule

This baseline may only shrink. A change that introduces a **new** partial
branch edge (or a new missed statement) must either add the covering test in
the same commit or add a justified row here. Burning down the edges above is
part of the `pragma: no cover` audit lane (WCD-1 in the internal backlog);
several loop-edges will require restructuring rather than tests and should be
evaluated for readability before chasing the metric.
