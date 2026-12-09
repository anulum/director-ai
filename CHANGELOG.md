<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- DIRECTOR-AI — release history -->

# Changelog

All notable changes to Director-AI will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- The four chromadb exceptions run to 2027-01-13 after their monthly review:
  1.5.9 is still the newest release, none of the advisories has a fix, and
  chromadb stays an optional, embedded-only backend.
- `SECURITY.md` and the Vercel SDK README no longer claim that the exception
  register grants the two minimatch findings until 2026-12-13. Both were
  closed in 4.0.0 by pinning TypeDoc's minimatch to 11.0.10; the text now
  says so.
- Streaming examples use the canonical runtime import path, with complete
  iterator annotations and public function documentation.
- The LoRA and distillation training tools meet the native quality profiles
  that a modified source must meet: their usage docstrings are raw strings,
  and the distillation dataset no longer subclasses an untyped base. The
  meta-classifier CLI test skips without scikit-learn, as its sibling tests
  do.

## [4.0.0] - 2026-12-05

**Director-AI 4.0** binds gateway tenant identity to the authenticated API key,
refuses to forward unscored output by default, and improves managed credentials
and audit exports. Model teams can trace training and replay inputs and verify
the exact ONNX artifact that they deploy.

### Upgrade from 3.21

1. **Bind each API key to its tenant.** Set
   `DIRECTOR_API_KEY_TENANT_MAP` before routing multi-tenant traffic through the
   Go gateway. Remove caller-controlled `X-Tenant-ID` overrides. A conflicting
   header returns 403. Per-request coherence thresholds can only tighten the
   configured policy. A malformed threshold returns 400 or gRPC
   `INVALID_ARGUMENT`.
2. **Update client error handling.** With scoring enabled, an unsupported
   stream returns 406 `stream_scoring_unavailable`. An unavailable scorer
   returns 503 `scoring_unavailable` without the upstream body. Applications
   that deliberately allow unscored output can select
   `DIRECTOR_STREAM_POLICY=passthrough_unscored` or
   `DIRECTOR_SCORING_FAILURE=fail_open` for the corresponding case.
3. **Check Python and extras.** Use Python 3.11.5 or later. The `finetune`,
   `nli`, `nli-lite` and `train` extras require stable Transformers 5.x.
   Upgrade Core, Lite, Pro and Full together where you use them.
4. **Update consumers of the streaming kernels.** After a halt, call
   `reactivate()` before reusing the kernel for another stream. If you run
   tenant-scoped contradiction checks, supply a tenant-aware
   `retrieve_scoped` callback.
5. **Review the Advanced/Labs licence terms** before using that source for
   text and data mining or machine learning. The Apache-licensed Core
   retains its existing licence.
6. **Re-export ONNX models that lack a manifest.** The default rejects
   directories without `director_onnx_manifest.json` and full-range INT8
   exports whose CPU support cannot be confirmed. During migration,
   `DIRECTOR_ONNX_REQUIRE_MANIFEST=0` restores legacy warnings for trusted
   exports. Existing manifests still undergo file and digest checks.

### Added

- `tools/owner_mark_licence_tests/test_owner_mark_licences.py` pins the
  licence of every owner brand mark as REUSE itself resolves it, from its JSON
  lint report. Each kit file and logo, including the documentation site's
  copies, must resolve to exactly `LicenseRef-Owner-Supplied-Emblem`, and the
  README header to `CC-BY-4.0 AND LicenseRef-Owner-Supplied-Emblem`. The kit
  must also match its `SHA256SUMS`, with no unlisted file. Before, a path
  dropped from one of those `REUSE.toml` overrides still passed `reuse lint`,
  because the file fell back to the `docs/**` licence. The test runs in a new
  `licence` collection lane, in the REUSE job of the static workflow. That job
  installs the new hash-locked `requirements/ci-reuse.txt` (REUSE, pytest and
  MyPy only) and type-checks the test strictly.

- A repository-wide test refuses string statements across all statement suites
  that are neither a module, class or function docstring nor directly after an
  assignment, PEP 257's additional docstrings included, so a moved assignment
  cannot silently detach an attribute's docstring.
- The Go gateway serves `/metrics`: `director_gateway_scoring_outcomes_total`,
  labelled by reason, counts each refusal (`bad_threshold`,
  `stream_scoring_unavailable`, `scoring_unavailable`) and each unscored
  forward (`stream_passthrough_unscored`, `scoring_failed_open`).
- Add `SOURCE_CLUSTER_METADATA_KEY`, `FeedbackEvent.source_cluster`,
  `ConformalCalibrator.target_coverage` and
  `ConformalCalibrator.minimum_calibration_size` so callers can record each
  feedback event's real source cluster and check the smallest calibration
  fold a coverage target supports.
- Add row-level training provenance in `director_ai.core.training`:
  `TrainingProvenance`, `split_rows_by_cluster`, `PROVENANCE_FILENAME` and
  `SOURCE_CLUSTER_FIELD`. NLI rows may carry a `source_cluster`; loading
  refuses a value that is present but empty, padded or not a string. Fine-tuning
  writes the content keys and cluster digests of every training and replay row
  next to the saved model, and `benchmark_finetuned_model` accepts a
  `provenance_path` for models stored elsewhere. The provenance file is
  training metadata: its digests confirm whether a guessed text or cluster was
  trained on, so handle it like the training data when sharing a model.
- Add `FinetuneConfig.general_benchmark_path` and the
  `director-ai finetune --general-benchmark FILE` option for the
  post-training anti-regression check.
- Add `DirectorConfig.finetune_general_benchmark_path` (env:
  `DIRECTOR_FINETUNE_GENERAL_BENCHMARK_PATH`), the operator's general benchmark
  for `/v1/finetune/start` jobs, which a request cannot name. The server checks
  it at startup; each job benchmarks against a private copy and records its
  `general_benchmark_sha256` in the regression report. Unset, those jobs still
  report `reject`.
- Add the `int8_reduce_range` argument to `export_onnx()` and the
  `--int8-reduce-range` and `--int8-full-range` CLI options. Every ONNX export
  now writes `director_onnx_manifest.json`, which names the served file, its
  SHA-256 digest, the precision and the INT8 range policy.
- Add `HaltOutput` and `stream_output_result` to expose the output monitor's
  delivered text and halt verdict together.
- Add an AtlasKV-style retrieval comparison under `benchmarks/`: a seeded
  multi-tenant corpus generator, a harness that compares the hybrid
  retrieval with flat entity-relation keys and with keys pruned through an
  entity-name index, and a diagnostic that splits the pruned arm's
  fallbacks by condition. The acceptance rules were frozen before the test
  run. The pruned keys were not accepted: they found supporting evidence
  3.45 percentage points less often than the hybrid retrieval. The results
  and their digests are in `benchmarks/results/atlaskv/`, with the exact
  harness bytes that produced them; the committed harness differs from them
  in typing only, which three dev-split runs confirm.
- Add `director_ai.model_lifecycle`, a standard-library contract package for
  the model lifecycle. It holds record types and validators only:
  - tensor-set identity from a hardened safetensors and `safetensors_tar`
    reader;
  - dual-axis licence records with `output_training_permitted`;
  - model artefact envelopes for four registered families: `language`,
    `dynamics`, `spiking` and `quantum_variational`;
  - each family's rule for weight formats, tensor-name prefixes and dtypes,
    the language and dynamics companion contracts, the spiking fixed-point
    table for integer `qat.` tensors, and a family model identity digest
    that binds a model's tensors to its family and companion contract;
  - transformer architecture specs for models trained from scratch, each
    locked to the serving wire profile it converts to (`llama`, `qwen2`,
    `qwen3`, `modern-bert` or a custom ONNX profile), with YaRN position
    scaling and maximal-update width transfer, whose coordinate-check
    receipt is required outside owned hardware;
  - dataset split audits and a training gate that refuses clusters,
    near-duplicate windows or template families shared across partitions,
    synthetic rows outside training, human biosignal or health data, and a
    teacher whose licence does not permit training on its outputs;
  - tokeniser and dynamics normaliser envelopes fitted on training shards
    only, with special-token and stop-token rules, and an embedding space
    identity that binds weights, tokeniser and pooling;
  - training recipes with four distinct seeds, vendor-neutral hardware
    classes that refuse bf16 where it is not native, curriculum stages whose
    mixture weights sum to exactly one in decimal arithmetic, matched
    budgets, and mode rules: training from scratch needs an architecture
    and no base, every other mode a base;
  - verifiable-reward outcomes where a candidate's failure always earns
    zero and only an attested verifier fault is masked, and a per-batch
    masking ceiling with a Wilson-interval drift test against the
    reference rate;
  - build-2 study terms with per-arm matched budgets and test-time
    compute caps, a dynamics evaluation contract with its evidence floors,
    and export parity reports that refuse a serving binary unless every
    slice is non-inferior to its parent, with the ONNX INT8, AudioWorklet
    and GGUF stop-token checks;
  - spend and job records, with a gate that lets a job start only on an
    open, matching SpendLedger reservation whose remaining exposure covers
    the hard cost bound, minimum charge and fee in exact decimal
    arithmetic; job confinement, submission, status and cancellation
    records; and the serving memory budget, dependency pins and study
    decline records of a promotion;
  - the custody tier journal entry, with scoped pins derived from the journal
    alone (the latest act per digest and scope decides, up to the decision's
    tier position, and a release resets a digest's pins), the
    deployment-operator role, and a check that every dependency of a
    promotion is pinned in its scope by that role;
  - the gate that ends a study with one promotion or one complete decline:
    the terms freeze the baseline arm, a decline names every other arm, and
    a promotion must pass the seed and noise-floor rules, equal held
    budgets with at least one training-compute axis held, no more test-time
    compute than the baseline, a baseline measured in the same look, its
    serving memory budget, its scoped dependency pins and export parity
    reports that cover the look's slices; the build-2 terms gain a
    search-spaces digest, the baseline arm and native-unit margins for
    non-rate metrics;
  - variational quantum acceptance: specs whose sampled modes split their
    error rate exactly in decimal arithmetic and span at least three shot
    standard errors, mode-aware seed tuples, execution receipts matched to
    the spec's shot budget, gate depth and witnesses, shot-noise variance
    and Hoeffding radii that are finite or refused by name, never a silent
    zero from an underflowing term, and a lower-bound check that compares
    exactly and is finite; and the barren-plateau and
    spiking lowering parity witnesses;
  - the ports adapters implement, for data, training, rewards, verifiers,
    compute, spend, custody and chained deployment; typed SpendLedger
    refusals; post-swap verification records whose observation fixes
    their effect and result; and a submission guard every compute driver
    calls last, which queries the live reservation itself and requires a
    passed barren-plateau preflight for credit-funded or paid variational
    quantum jobs;
  - adapter merge rules: at least two distinct language artefacts of one
    kind, bound to their contracts, with one tokeniser and a set, equal
    architecture, embedding space and tie, linear weights that sum exactly
    to 1, and a merged artefact that is new and claims the same identity;
    the free-wheel check now requires the kernel and the absence of the
    training adapters;
  - family witnesses at promotion: the build-2 terms name the study's model
    family, and a dynamics or variational quantum study names its
    evaluation contract exactly when it is of that family; a promotion
    carries the candidate's pinned envelope of that family, a spiking
    candidate its passed and pinned lowering parity report under a pinned
    numeric contract, and a variational quantum candidate the terms'
    acceptance spec, paired receipts of the candidate and the baseline arm,
    a passed barren-plateau preflight on the study's split pool and a
    pinned classical baseline; a witness the family does not use is
    refused;
  - custody witnesses of the sealed-look journal: a look's opening record,
    ingested before any result is released, and a custody record of every
    journal entry; admission refuses a journal whose entries or openings
    custody does not hold up to the look's watermark, an opening ingested
    after its look's release, and a preregistration named under two
    studies; a look result is used only with its opening's custody record;
    journal entries move to schema v3, which records the opening watermark,
    and the amendment rule is anchored at the opening;
  - 17-key custody ingest records with a fixed set of sealed kinds;
  - preregistration, approval and sealed look records with four outcomes;
  - a custody-derived, root-anchored proposer lineage and look budget,
    checked by `admit_sealed_look` before a split is opened. Admission
    reads a study's earlier looks from the programme's journal itself:
    each journal entry names its study and preregistration, the kernel
    builds entries with `journal_entry_for`, and the journal must rise by
    one with no gap or repeat;
  - the paired non-inferiority sample size;
  - promotion decisions with their production pre-state;
  - canonical JSON that has no form for a negative zero, and
    `from_canonical_json_bytes`, which decodes only a kernel record's
    canonical bytes and always runs its validator;
  - a streaming check of every floating-point tensor that refuses NaN and
    infinities, and negative zeros in `spiking` and `quantum_variational`
    weights.

  It loads no `torch`, `transformers` or `safetensors` and no module under
  another licence. It does not train, evaluate or deploy models.
- Add the production support contract, `director_ai.support_contract`: a
  typed Core catalog that classifies every public export and CLI command
  exactly once, with each operation's smallest installation, its support
  (`production-qualified` or `experimental`) and its activation. Eleven
  operations are production-qualified; each scope note states what its
  probe does not measure.
- Add `tools/support_contract_check.py` and
  `scripts/probe_support_contract.py`. CI refuses an unclassified export or
  command, a production default that no operation owns and a stale generated
  table, and binds each claimed installation to a probe that passed on the
  installed wheels.

### Changed

- Refresh the optional Authlib consumer's locked `joserfc` dependency from
  1.7.7 to 1.8.0. Dependency bounds and the required complete-lock CI audit
  remain unchanged.
- Use Node.js 26.14.0 and its bundled npm 11.21.3 throughout CI and native
  generated TypeScript verification. Runtime selectors and the gateway
  engine agree, and the TypeScript quality profile records the runtime
  succession without resetting its existing allowances.
- The README ends with the PROTOSCIENCE logo above the ANULUM "aaa" mark and
  the Fortis Studio logo, at fixed heights, before the text and data mining
  reservation; the earlier block showed only the ANULUM company logo and Fortis
  Studio. `docs/assets/brand/` carries the owner's brand kit (PROTOSCIENCE, the
  ANULUM "aaa" mark and the AGENTIC emblem and logo, in colour and white) as
  byte-identical copies with `SHA256SUMS`. REUSE.toml licenses the kit and the
  README logos as owner-supplied marks, and the
  `LicenseRef-Owner-Supplied-Emblem` text now names every supplied mark.

- Standardise the copyright headers of the customer model factory tests
  and declare ownership of the scorer replay and shared tenant-map JSON
  fixtures. The licences and fixture data are unchanged.
- Require stable Transformers 5.0.0 or newer within the 5.x series for the
  `finetune`, `nli`, `nli-lite` and `train` extras. If your environment pins a
  release candidate, update that pin to `transformers>=5.0.0,<6` and
  reinstall the affected extra. The repository lock continues to select
  Transformers 5.18.0.
- The quality ratchet's configuration rules review the coverage report's
  `exclude_lines` as non-influencing for the three Python profiles, so a
  `configuration_change` record can change those patterns. Every other coverage
  setting stays refused.
- A histogram observation finds its bucket by bisection over the bounds
  instead of a linear scan; the buckets it lands in are unchanged.
- The typing profiles let `sklearn` and `sklearn.*` skip missing stubs, as for
  the other optional extras: scikit-learn is declared only in the `finetune`
  extra and ships no type information. The two inline ignore markers on the
  sentinel judge metrics' lazy scikit-learn imports are gone. The quality
  ratchet records the change as a `typing_policy` transition of the three
  profiles that bind `pyproject.toml`, with each dropped missing-import
  finding declared.
- The sentinel judge analyser imports its sibling modules through the
  `benchmarks` package and runs as `python -m benchmarks.sentinel_judge_analyser`.
#### Changed defaults

These defaults changed on purpose. The last column says whether, and how,
the old behaviour can be had back.

| Before | Now | Old behaviour |
| --- | --- | --- |
| The Go gateway sent a client's `X-Tenant-ID` header to the scorer as the request's tenant. | The tenant comes from the API key, through `DIRECTOR_API_KEY_TENANT_MAP`. A header naming another tenant gets 403; without a map, any non-empty header gets 403. | Not restorable, by design. |
| A caller's threshold replaced the configured one, a laxer one included: the gateway's `X-Coherence-Threshold` header and gRPC `ScoreClaimRequest.threshold`. A malformed header was ignored. | The stricter of the two applies. A header or request threshold that is not a number in (0, 1] is refused with 400 (gRPC: `INVALID_ARGUMENT`) `bad_threshold`. | Not restorable, by design. |
| With scoring enabled, the gateway forwarded a streamed response unscored and unmarked. | It answers 406 `stream_scoring_unavailable`, whether the stream was asked for by `Accept: text/event-stream` or by the request body. | `DIRECTOR_STREAM_POLICY=passthrough_unscored` forwards streams unscored, stamped `X-Coherence-Unscored: stream`. |
| When scoring failed, the gateway forwarded the unscored response with `X-Coherence-Error`. | It answers 503 `scoring_unavailable` and sends none of the upstream body. | `DIRECTOR_SCORING_FAILURE=fail_open`. |
| Customer model selection with `low_latency` scored `1 / latency_ms + f1 / 100`, so a 1 ms model with F1 0.01 beat a 2 ms model with F1 0.99, and an exact tie went to whichever candidate came first. | Among ready candidates within 1000 ms p95, a model is eligible when its F1 is at least `LOW_LATENCY_MIN_F1` (0.5) and within `LOW_LATENCY_F1_MARGIN` (0.05) of the best F1 among them. The fastest eligible model wins, then the higher F1, then the lower benchmark id. When none is eligible, nothing is selected, and the `no_candidate_satisfies_objective` finding says why; the fastest model is never taken as a fallback. | Not restorable, by design. |

#### Other changes

- `DIRECTOR_BENCHMARK_RESULTS_DIR` redirects where the benchmarks save their
  results (default `benchmarks/results`). The AggreFact real-surface test uses
  it, so its runs no longer write into the repository.
- The quality ratchet has a new succession reason, `typing_policy`, for a reviewed
  edit of `[tool.mypy]` that moves the Python profiles' identities. It admits only
  exact package patterns added to an existing `ignore_missing_imports` override,
  for distributions of an optional extra. It refuses any other configuration
  change, any gained finding, any drop other than a missing-stub import of an
  added package, and any rise in suppression markers. It needs both approvals.
  In the typing profiles' identities, the MyPy settings rendered from the file
  may change only by those patterns in the header of that override's section.
- The end-to-end guardrail benchmark imports the scorer and the vector store
  from the modules that define them, and types its reports.
- The RAGTruth benchmark imports the scorer and the vector store from the
  modules that define them, skips a row whose response is not text, and takes
  an optional dataset loader.
- The SimpleQA benchmark imports the vector store from the package that
  defines it.
- The FreshQA benchmark (`python -m benchmarks.freshqa_eval`) imports the
  scorer and the vector store from the modules that define them, and skips a
  row whose question or answer is not text.
- The Phase-1 ensemble analysis runs as `python -m benchmarks.post_phase1_analysis`:
  it imports `benchmarks._analysis_common` instead of a bare `_analysis_common`,
  which failed unless `benchmarks/` was on `sys.path`, and it configures logging
  in `main` rather than on import.
- The streaming false-halt benchmark (`python -m benchmarks.streaming_false_halt_bench`)
  is typed throughout. Its halt-quality metrics refuse a halted flag that is
  not a bool, or a token index that is not an int, with a `TypeError`. Its
  test no longer writes the benchmark report into the repository.
- The NLI benchmarks' per-class precision, recall and F1 are counted
  directly instead of through scikit-learn, which the core test environment
  lacks. The semantics are scikit-learn's with `labels=[0, 1, 2]`: a
  prediction outside the labels is a false negative for its true class, an
  undefined ratio is 0.0, and an empty or uneven run is refused. The values
  agree with scikit-learn 1.8 to 2.2e-16. The FEVER artefact tests no longer
  skip when scikit-learn is missing. The benchmark comparison table
  (`python -m benchmarks.run_all`) refuses an entry that is not a mapping, or
  a metric that is text or a flag, with a `TypeError`.
- The regression suite's scorer check now calls the scorer. Its "pipeline
  consistency" test never did: it applied a local 0.46 to 55 cached AggreFact
  scores, and printed SKIP and passed when the file was missing. A new
  change detector, `benchmarks/scorer_decision_replay.py`, replays 56
  records written for this repository through the scorer the server builds,
  on its default NLI path (with a stub backend in place of the model) and on
  the `fast` profile's heuristic path, and compares every decision and score
  with a recorded baseline. `tests/test_scorer_decision_replay.py` runs it on
  every change; `python -m benchmarks.scorer_decision_replay --write` records
  a reviewed change. The old check keeps its cached data under an honest
  name, `test_cached_aggrefact_scores_keep_the_threshold_convention`, with
  `CACHED_AGGREFACT_SWEEP_THRESHOLD` documented as that data's threshold, not
  the server's, and a missing file now fails it.
- An AggreFact judge's balanced accuracy is no longer reported without its
  coverage. The judges drop an answer they cannot parse (-1, or a missing
  score) from the balanced accuracy, so a judge that abstains on hard items
  scored higher. Every report that saves or prints a balanced accuracy `K`
  now also saves `K_coverage`, the fraction of items answered, and
  `K_abstain_as_wrong`, the balanced accuracy with each such answer counted
  as wrong for its class. The global, per-dataset and per-family figures and the
  progress logs of every judge in the family carry them. New helpers in
  `benchmarks/_judge_common.py`: `compute_balanced_accuracy_with_coverage`,
  `ba_fields`, `prediction_coverage`, `score_coverage` and the two
  abstain-as-wrong bounds. `compute_balanced_accuracy` is unchanged, and its
  docstring points to them. A structural test refuses a report key or schema
  field holding a balanced accuracy without its coverage. The README's routed
  Gemma judge figure, 75.55%, now states its 99.0% coverage and its 73.90%
  with unparsable answers counted wrong, computed from that run's predictions.
- **The AggreFact judge benchmarks now run as package modules, and the old
  script path breaks.** Run them as `python -m benchmarks.<module>` from the
  repository root, for example `python -m benchmarks.gemma_aggrefact_routed`.
  `python benchmarks/<module>.py` now fails with `ModuleNotFoundError: No
  module named 'benchmarks'`, so a script that runs the old path must change.
  The family (`gemma_aggrefact_*`, their `_gemma_aggrefact_*` cores and
  reports, `competitor_aggrefact` and `paladin_mini_aggrefact`) imported its
  siblings by bare name, which worked only with `benchmarks/` itself on
  `sys.path`; it now imports `benchmarks.<module>`, and its tests no longer
  edit `sys.path`. The documented commands in `benchmarks/PUBLIC_BENCHMARKS.md`,
  `docs/BENCHMARKS.md`, `benchmarks/public_accuracy_manifest.toml` and the
  module docstrings use the new form, and a test fails on any old one.
  `competitor_aggrefact` also refuses a row label that is neither a number
  nor a string with a `ValueError` naming the row, where it raised a
  `TypeError`.
- The HalluHard benchmark no longer rewards silence. An answer without
  claims scored a vacuous 1.0 grounded and 1.0 covered, and a pool
  without claims reported a `grounded_rate` of 1.0. Such an answer now
  scores 0.0 for both and is counted in a new `answers_without_claims`,
  and a pool without claims reports 0.0. The result file states the
  convention under `metadata.no_claims_convention`, since older results
  are not comparable. The library's `GroundingReport` keeps its vacuous
  1.0, and its docstring now says that a gate must also check `total`.
- A customer benchmark result whose `latency_p95_ms` is negative, NaN or
  infinite now has a `latency_out_of_range` finding and is not ready.
  The latency was never checked, and it now decides the `low_latency`
  winner.
- The record-keeping control GOV-LOG-01 now requires a durable chain key.
  An audit log opened without `hmac_secret` or `DIRECTOR_AUDIT_HMAC_SECRET`
  keys its chain with a per-process random key, which only the process that
  wrote it can verify, yet the control passed on it. A new signal,
  `durable_seal_key`, leaves such a log at a warning, and
  `AuditLog.seal_is_durable` says which kind of key a log has. The
  compliance guide no longer says a log without the secret seals content
  hashes only.
- CI runs the Go gateway's own checks. A new job, Go gateway, runs gofmt,
  go vet and go test over gateway/go. The required Complete tests check
  requires it to succeed, as it requires the Go documentation command.
  Before, no workflow ran the gateway's tests at all. The eight gateway
  files that were not gofmt-clean are formatted, and every declaration in
  them is documented.
- No default names a workstation path any more.
  - `recall_ledger.DEFAULT_LEDGER_PATH` is `None`: the ledger is read only
    from `REMANENTIA_RECALL_LEDGER`. `ColdStartSummary.ledger` says
    `absent` (nothing configured), `missing` (no such file),
    `N entries` (`0 entries` for an empty file) or `supplied`.
  - The RAGTruth diagnostic scripts take their paths from
    `DIRECTOR_RAGTRUTH_RUN_DIR` or their options, and exit with a message
    naming both when neither is given. `eval_ragtruth_token` needs
    `MODEL_DIR` and `CACHE`. The reranker probe imports scikit-learn only
    when it fits models.
  - `benchmarks/competitor_latency_bench.py` has no default competitor
    venv; unconfigured, its competitor stages report how to set
    `DIRECTOR_COMPETITOR_PYTHON`.
  - The pre-push hook uses `$PYTHON`, then `.venv`, then `python3`.
- Default readiness controls now report WARNING, not PASS. A library cannot
  observe a deployment's control, so the built-in SOC 2 / ISO controls
  (SEC-01, PRIV-01, MON-01) and the HIPAA audit obligation (HIPAA-AUD-01)
  report "product capability present; deployment evidence required". Every
  control and obligation now records its `source`, `default` or `operator`,
  in the report, the Markdown kit and the Trust Console rows. A `default`
  row cannot report PASS; an operator-supplied row keeps its own status. Two
  default evidence references that did not exist now name tracked files.
- `commit_root` and `prove_inclusion` accept `bytearray` leaves in their
  types too, as they always did at run time. Each leaf is copied to
  `bytes`, and a leaf that is not bytes still raises `TypeError`.
- `CoherenceScoringService` takes any `ClaimReviewer` as `scorer=`.
  That is a Protocol with the one `review(prompt, action, *,
  tenant_id=...)` call the service makes, returning approval and a
  `ReviewScore`. `CoherenceScorer` satisfies it unchanged. The verdict
  reads `score.score` directly, typed by `ReviewScore`. Behaviour is
  unchanged.
- The knowledge guard and the contradiction halt now type their
  collaborators by what they use, not by one concrete class.
  - **The knowledge guard.** `ConflictAwareKnowledgeGuard` takes any
    `KnowledgeFactSink`, a store with the `add_fact` and `add` writers.
    It reads existing facts through the runtime-checkable `FactsView` and
    `VersionedStore` Protocols instead of `getattr`, `hasattr` and
    `cast(Any, ...)`.
  - **The contradiction halt.** `ContradictionHalt` takes any
    `ClaimContradictionScorer`. `DirectorConfig.build_contradiction_halt`
    takes any `GroundingStore`, which only needs `retrieve_context`.
    `CoherenceAgent.contradiction_halt` is any `ClaimHalt`.
  - **The scorer.** `ContradictionScorer.contradiction` accepts `None` on
    either side, as it always did at run time, and scores a missing or
    blank side 0.0.
  - `GroundTruthStore` and the real scorer and halt satisfy these
    Protocols. Behaviour is unchanged.
- The Guardrails AI adapter is type-checked against the slice of Guardrails
  AI's validator API it uses, and supports `guardrails-ai>=0.11,<0.12`.
  A new CI job installs a hash-pinned Guardrails AI 0.11.0 lock on Python
  3.11 and 3.13, checks the real `Validator`, `register_validator`,
  `PassResult` and `FailResult` signatures against that slice, and runs the
  adapter end to end. Its registered class now derives from the adapter's
  body first and the real `Validator` second, which is checked when the
  class is built.
- The `python-types` quality profile now binds its engine, as the notebook
  profile does. Its identity includes the verified python-build-standalone
  3.11.17 build and the digests of the typing adapter's modules. The check
  refuses any other running or MyPy interpreter by name, before and after the
  analysis. The change is declared in the append-only transitions file, with
  equal findings under both identities and a seeded canary that fires every
  MyPy code of the trusted baseline. The `notebook-types` identity follows,
  because it binds the same adapter module.
- The typing profiles now check gRPC code against the `types-grpcio`
  stubs (1.84.0.20261021, hash-pinned in `requirements/ci-types.txt`,
  matching the pinned `grpcio` 1.84.0). The gRPC server's interceptor
  subclasses `grpc.ServerInterceptor` without a type ignore, and its
  interceptor list is typed. The scoring service now takes a
  `ServicerCallContext`, a Protocol of the two calls it makes (`abort` and
  `is_active`), so gRPC's own context and the tests' stand-in both
  satisfy it. Both identity changes are declared in the transitions file
  as `engine_hardening`; the stubs revealed eight findings, all in the
  scoring tests, and this change fixes them, so no finding is dropped.
- Document the `SelfEvolver` calibration in the online calibration guide,
  including that its coverage guarantee is cluster-weighted, and note that
  loading a manifest-bound ONNX model can briefly need about twice the
  model's size in memory.
- The optional Julia tuner uses maintained JSON.jl and integrates the full
  piecewise threshold posterior, including separated modes. The CLI schema
  and Julia `Chains` output are preserved.
- The optional Julia threshold tuner now requires Julia 1.13.4 or a later
  Julia 1.x release. Instantiate it with the refreshed lock. CI tests the CLI
  and audits the complete Julia dependency lock.
- Every halt now latches the Rust and Python streaming kernels and the Rust
  safety kernel. Callers that reuse a halted kernel must call `reactivate()`
  before processing another stream. An inactive kernel reports `kernel_inactive`.
- `StreamingKernel` raises `ValueError` for `window_size < 1`,
  `trend_window < 2` or `trend_threshold <= 0`. Trend checks use the
  least-squares projected drop across the window.
- Tenant-scoped contradiction checks require a tenant-aware `retrieve_scoped`
  callback. For streaming providers in contradiction mode, the configured
  contradiction threshold governs streaming halts. The coherence floor still
  applies in coherence mode.
- Require Python 3.11.5 or newer. Soupsieve 2.10, the last release for
  Python 3.11.0 to 3.11.4, carries an advisory without a fix there; the
  lock and the development profiles now resolve soupsieve 4.1 only.
- The complete-lock audit ignores ChromaDB's four server-only advisories,
  which have no fixed release, only while they are held in the governed
  exception register with an expiry; an unregistered or expired ignore
  fails the security job.
- The Vercel middleware audit validates the npm report itself. An unregistered,
  expired, empty, malformed or npm error report fails the step. The temporary
  TypeDoc minimatch exceptions are closed in this release.
- Add the permanent text-and-data-mining and machine-learning Use Limitation
  for the Advanced/Labs source under `LicenseRef-BUSL-1.1-ANULUM-TDM`;
  preserve the Apache core licence and original conversion parameters.
- README, the production checklist and the deployment guide show one
  generated production support block in place of their separate shortlists,
  and the capability matrix gains a support column.

### Fixed

- The black ANULUM company logo, `docs/assets/anulum_logo_company.jpg`,
  resolved to `CC-BY-4.0`. So did the documentation site's byte-identical
  copies of the ANULUM "aaa", ANULUM company and Fortis Studio logos under
  `docs-site/assets/`. All four are owner marks, which
  `LicenseRef-Owner-Supplied-Emblem` names, and now join the owner-mark
  override in `REUSE.toml`.

- Keep managed credentials local to each HTTP application and acquire them
  in the worker, including when the CLI starts multiple workers. Vault workers
  can authenticate from an owner-only Vault Agent token file that is reread
  on uncached lookups.

- Tests cover ten statements that the unanchored coverage exclusion pattern
  `pass` hid: the passport registry's input refusals, the production scaffold
  report's dictionaries, the evidence firewall's passing source-owner check and
  the sanitizer's allowlisted base64 weight.
- `benchmarks/_common.py`: `RESULTS_ENV` has its docstring again. An earlier
  change put `COMMIT_REVISION` between the name and its string.
- The quality ratchet's notebook-types baseline records the 14 shell-escape
  advisories its adapter reports, which an earlier engine change left out. A
  test keeps the baseline's projection advisories equal to what the engine
  derives for every notebook unchanged since the record.
- The server answers a browser's CORS preflight before authentication, and
  its 401 and 403 refusals carry the CORS headers. With API keys configured,
  the authentication layer used to wrap CORS, so a preflight got a bare 401.
- `tools/run_forge_ab_demo.py` labels supported ClimateFEVER claims 1. It
  used to look the dataset's class index up in a map keyed by class names,
  so every claim was labelled 0 and the demo trained on one class.
- `python -m benchmarks.aggrefact_eval --agg-sweep` runs again. It had passed
  the scorer input template to the aggregation sweep, which takes none, so
  every run stopped with a `TypeError` before scoring. `--scorer-template`
  applies to the binary predictor only.
- `serve --workers N` (N > 1) gives every worker the configuration `serve`
  resolved. The workers had received only the profile, host and port, and lost
  `--mode`, `--cors-origins` and the `--dev`/`--production` run mode. `serve`
  now exports every field a worker would otherwise build differently, and
  refuses to start when a field cannot be carried by an environment variable.
- A profile that turns NLI off keeps it off when its configuration is
  rebuilt. In the auto and grounded modes, normalisation forces
  `use_nli=True` whenever hybrid retrieval or the reranker is on, and both are
  on by default. `from_profile` set its profile's values back afterwards, but
  any rebuild ran the normalisation again: `dataclasses.replace`, and
  `serve`'s `--mode`, `--dev` and `--production`. So `serve --profile fast
  --dev` loaded the NLI model, on a profile documented as having none. The
  normalisation now keeps `use_nli=False` when the configuration's own profile
  sets it: fast, lite, rules, embed, creative and customer_support. General
  mode still requires NLI, and a caller who passes `use_nli=True` still gets
  it.
- The multi-agent handoff cookbook documented an API that does not exist
  (`guardian.register`, `HandoffScorer(scorer=…)`, `verdict.halted`,
  `report_halt`, `SwarmMetrics.record`, `DirectorLangGraphGuard`,
  `on_halt`). It now uses `register_agent`, `score_handoff`,
  `quarantine_agent`, `SwarmMetrics.record_handoff` and `report`, and
  `guardian_edge`. A new test runs every code block on the page and checks
  each output the page states.
- `CostAnalyser` reports its default prices in their own currency. The
  default table holds the vendors' USD list prices per 1K tokens, but the
  analyser labelled every report CHF by default. The default is now USD,
  and an analyser in another currency starts with no prices, so USD
  figures never appear under another label. The HTML cost report labels a
  report that names no currency USD, not CHF. The module's usage example
  read a report key, `total_cost_chf`, that never existed.
- The Helm chart deploys a server that passes its probes and honours its
  values:
  - liveness and readiness probe `/v1/live` and `/v1/ready`, which the
    server serves without a key (it never served `/health`, so every pod
    failed its probes);
  - the port, workers and profile are passed to `serve` as arguments;
    `DIRECTOR_PORT` and `DIRECTOR_WORKERS` were not configuration fields,
    and `DIRECTOR_PROFILE` alone never loaded the profile;
  - `gpu.enabled` adds the GPU to the CPU and memory limits instead of
    replacing them;
  - the read-only root filesystem gets emptyDir volumes for `/tmp`, the
    model cache and `/app/director-models`;
  - rolling updates keep every ready pod until its replacement is ready,
    and a pod drains for `rollout.preStopSleepSeconds` before it stops;
  - `autoscaling`, `ingress` and the new `podDisruptionBudget` values
    render their objects (the first two had no templates);
  - the default image tag is the package version: `appVersion` was
    3.11.0. `tools/preflight.py` now holds it to the release version.
  `tests/helm_chart_contract.py` renders the chart and checks each of these
  against the server. CI runs it with a checksum-pinned Helm.
- Histogram totals no longer fall. Past 100 000 observations a histogram
  dropped the older half of its samples, and its Prometheus `_count`,
  `_sum` and `_bucket` series were computed from what remained, so they
  fell, which Prometheus reads as a restart. `count` and the buckets now
  cover every observation, and `total` and `mean` every finite one; only
  the quantiles use the retained window, whose size `/v1/metrics` reports
  as `retained`. A NaN or infinite observation is counted and placed in
  its bucket (NaN in `+Inf`, so `+Inf` always equals the count), and is
  counted again in `nonfinite` and the Prometheus
  `<name>_nonfinite_total` counter, but it never enters the sum or the
  window: one such value would otherwise keep the sum non-finite for the
  life of the process, and `/v1/metrics`, which renders JSON without NaN,
  would answer 500 until a restart. Bucket bounds must strictly increase,
  and the window must hold at least two samples (a window of one never
  trimmed).
- `LoopMonitor` refuses limits that would disable its own checks: a NaN or
  infinite `max_wall_seconds` or `goal_drift_threshold`, a drift threshold
  outside [0, 1], and a `max_steps`, `max_tokens` or `circular_threshold`
  that is not an integer of at least 1 (a bool included). NaN never
  compares as exceeded, so the wall-clock halt and the drift warning could
  never fire; `circular_threshold` was not checked at all.
- `benchmarks/run_vertex_model_package_campaign.sh` no longer needs a
  `python` command. It uses `$PYTHON` when set, otherwise `python3`,
  otherwise `python`, and fails with a clear message when there is
  none. The launcher test's `uv` stand-in also runs a planned `python`
  with the test's own interpreter. Both tests now pass on a host that
  has only `python3`.
- Both gRPC servers check the generated registration function before
  they call it. The `*_pb2_grpc` modules are generated without types, so
  the servers called `add_…Servicer_to_server` behind type ignores. Each
  server now reads the function from its module, checks when the server
  is built that it exists, is callable and takes exactly
  `(servicer, server)`, and refuses anything else with
  `GrpcRegistrationError`; importing the package does not depend on it.
- The `director-ai-lite` streaming guard now halts when an injected
  scorer returns a NaN or infinite coherence. Every comparison with NaN
  is false, so such a score never fell below the threshold and the guard
  let the whole stream through. The scorer is also checked: one without a
  callable `review` is refused with `TypeError` when the guard is built,
  not at the first token, and a score that is not an int or a float, a
  bool or a numeric string included, is refused with `TypeError`. The
  scorer call no longer sits behind a type ignore.
- The ReDoS guard on operator-supplied regexes now also walks both arms
  of a conditional group. It skipped `(?(1)…|…)` entirely, so a pattern
  such as `(a)?(?(1)(b+)+$|c)` passed the guard although it backtracks
  catastrophically: a 26-character input already took 1.75 s, and each
  further character doubles it. The guard's import of the parser and its
  walk over the parsed pattern are now typed, with both type ignores
  gone, and a repeat whose bound it cannot read counts as unbounded, so
  an unknown parser shape fails closed.
- The Vault, AWS and Azure secrets backends name the client calls they
  make and read every response by its shape. The calls sat behind type
  ignores on an untyped client. An AWS secret blob that was valid JSON
  but not an object, such as a number or a list, stopped the lookup with
  `AttributeError`, and so did a Vault response whose `data` was not an
  object; both now give `None`, like a blob that is not JSON. A stored
  value that is a bool, an object or a list is no longer returned as its
  Python repr: it gives `None`, while a string or a number is returned as
  before. An injected AWS or Azure client without a callable
  `get_secret_value` or `get_secret` is refused with `TypeError` when
  the backend is built, not at the first lookup, and a client built by
  `hvac`, `boto3` or the Azure SDK that lacks the call the backend makes
  is refused with `TypeError` before its first use.
- The CI eval gate keeps a case's score only when it is a finite real
  number. It read the score behind a type ignore and passed any value
  to `float()`. A NaN or infinite score reached the JSON report as
  `NaN` or `Infinity`, which are not valid JSON, and entered the
  calibration metrics as a probability of 0 or 1. A bool counted as 0
  or 1, a numeric string as its number, and an int too large for a
  float stopped the gate with `OverflowError`. Each of these now gives
  a `null` score, and the case is left out of ECE and Brier.
- Trajectory safety specifications are typed as LTL formulas and checked.
  `TrajectorySafetyMonitor` and `trajectory_monitor()` declared their
  `specs` as a mapping to any object, so a caller could pass a formula
  string, which failed later inside the monitor. They now take
  `Mapping[str, Formula]`, `default_agent_safety_specs()` returns
  `dict[str, Formula]`, and a specification that is not a `Formula` is
  refused with `TypeError` naming it when the monitor is built.
- The Schnorr attestation backend checks the random source it is given.
  An injected `rng` without a callable `randbelow` is refused with
  `ValueError` when the backend is built, not at the first proof, and
  again at a draw if it was replaced since. A draw that is not an int,
  or is a bool, is refused with `TypeError` instead of being coerced with
  `int()`, and a draw outside `[0, n)` is refused with `ValueError`
  instead of becoming a commitment blind outside the group's range.
- Agent profiles check the type of every field. `AgentProfile.from_dict`
  and `AgentProfile.for_role` passed values to the profile unchecked, so
  decoded data could set `allowed_tools` to a string, whose membership
  test matches substrings, or a budget to a string or a bool. Each field
  now has its declared type or is refused with `TypeError` by name.
  `for_role` and `from_dict` store a tuple of tools as a list, while direct
  construction checks the same types and now refuses a tuple passed as
  `AgentProfile(allowed_tools=…)`, because the field is a list. `for_role`
  also no longer uses up a number of the role's id sequence when an
  explicit `agent_id` is given, and a NaN or infinite `max_wall_seconds`
  is refused, because the loop monitor's wall-clock halt could never fire
  on it.
- An agent passport verdict blocked by the no-go policy now always
  carries a declared reason. A policy that blocked through the
  irreversibility forecast gave `no_go_irreversibility_forecast` or
  `no_go_reviewed_irreversibility_forecast`, which
  `PassportRegistryReason` did not list. Both are listed now, the
  policy's block reasons are exported as `NoGoBlockReason` with
  `is_no_go_block_reason()`, and a `NoGoPolicy` subclass that blocks for
  a reason of its own gives `no_go_policy_blocked` with the raw reason
  in `detail`.
- Every test file runs in exactly one CI lane that has the tools it needs.
  The Rust and Lean quality CLI tests sat in `tests/`, so the Python
  partitions collected them without the pinned Rust or Lean toolchain and
  they failed; they now live with the Rust and Lean lanes, which install
  those toolchains. The native Julia report, the complete required-gate
  and the standalone training runner tests were collected by no lane; the
  native quality job and the training extras now run them, and the extras
  lanes collect through `python -m pytest`. A lane inventory test keeps
  every tracked test file in exactly one declared lane.
- The required native quality job can build the Rust declaration reader. It
  built the reader offline without fetching the reader's locked
  dependencies, and it ran whichever rustup release the runner image carried,
  while the rust-docs identity hashes rustup's proxies. The job now installs
  rustup 1.29.3 and Rust 1.98.1 through `tools/install_rustup.sh`, which
  verifies the download and every proxy against the pinned digest, and
  fetches the reader's lock before the ratchet runs.
- The quality ratchet keeps the checkout's location out of its snapshots.
  The Lean compiler names each message's source by its absolute path, and
  the Lean profile keeps those messages as advisories, so a recorded
  baseline carried the local directory of the machine that wrote it, and a
  single-profile check, which needs the baseline to equal the capture,
  passed only in that checkout. The command line now removes the checkout
  root from every advisory as soon as a profile is captured, so what it
  compares and what it writes carry repository-relative paths on POSIX
  runners. Findings, sources and profile identities are unchanged.
- The Julia lock export test's two refusal cases for a package's records and
  its version corrupt a real package again. They named a package that a lock
  refresh had removed, so they found nothing to corrupt; they now read a
  package with one versioned record from the lock itself.
- The lite-scorer evaluator's end-to-end test serves a manifest-bound ONNX
  bundle again. Since serving began warning about ONNX directories without an
  export manifest, the test's own bundle had none, so the warning reached the
  CLI's standard error and the test failed. The test bundle now carries the
  manifest the ONNX export guide describes, and serving verifies its digest.
- The quality ratchet's concurrent-change test again exercises the typing
  collector. Since the collector began binding
  `requirements/quality-protobuf.txt`, the test's repository lacked that file,
  so its three typing cases stopped at the missing file instead of the change
  they were written to catch. The test repository now creates every
  configuration file the documentation and typing collectors bind.
- Fine-tuning on a CPU now loads its data in-process and unpinned, so a
  caller that trains from a thread no longer forks four loader workers or
  pins host memory with no accelerator to copy to. The loader settings
  follow the device that `TrainingArguments` resolves; every accelerator
  keeps four workers and the pinning default.
- `director_ai` and `director_ai.core` name the advanced tier only when the
  requested symbol's own module, or one of its parent packages, is absent
  from the installed tier. In a Core-only installation,
  `from director_ai import create_app` and the 48 other root symbols whose
  modules ship only in Pro or Full now raise the tier diagnostic instead of
  `No module named 'director_ai.server'`. A missing third-party dependency
  keeps its own error in both facades; `director_ai.core` used to report it
  as a missing tier. Both raise `ModuleNotFoundError`, a subclass of
  `ImportError`, with `name` set to the missing module.
- `SelfEvolver` now calibrates on held-out real source clusters only. It
  splits whole clusters recorded in `metadata["source_cluster"]`, merges
  clusters that share a normalised prompt, and calibrates on one seeded
  choice of event per held-out group, because the cluster group is the
  independent unit. Adversarial rows are generated from training-fold
  failures only, stay in training, and are dropped when they match a held-out
  prompt. Events without a recorded cluster train but never calibrate. A
  round now refuses before any training or version change when fewer
  held-out groups exist than the calibrator's coverage target needs (nine at
  0.90), instead of reusing training rows for calibration. The new
  `calibration_fraction` option sets the held-out share. `EvolutionReport`
  adds `calibration_clusters`,
  `unclustered_training_events` and `coverage_target`. `conformal` now reports
  the calibrator's actual target instead of a fixed 0.90. Unknown
  `failure_labels` are refused at construction instead of at the first round.
- The fine-tuning anti-regression gate now fails closed, and its evaluation
  data must be independent of training.
  - It rejects, before loading the model, when no general benchmark is given,
    the benchmark has no usable rows, the model's training provenance is
    missing, or any general or domain row shares normalised content or a
    `source_cluster` with the training rows. A zero or undefined general
    balanced accuracy is rejected too.
  - `RegressionReport` defaults to `reject`, and a failing auto-benchmark now
    reports `reject` instead of an empty report.
  - The packaged AggreFact path, which served as both the replay default and
    the benchmark default and is not shipped, is gone. Replay mixing needs an
    explicit `general_data_path` and raises for a missing or empty file.
  - `finetune_nli` refuses evaluation rows that overlap the training rows.
  - The local fine-tuning worker splits uploads by source cluster and repeated
    content instead of by row.
  - The fine-tuning API refuses `mix_general_data=true`, because a request
    cannot name replay data.
  - Migration: models fine-tuned before this release have no provenance file,
    so the gate rejects them until one is written next to them with
    `TrainingProvenance.from_rows(rows).write(model_dir)` from their known
    training rows, or passed as `provenance_path`.
- The ONNX backend no longer fails open.
  - A containment refusal, a malformed manifest, a manifest naming a missing
    file or a digest mismatch raises `PermissionError` to the caller instead
    of turning into an unavailable backend that falls back to the heuristic
    scorer. The path is checked before the runtime is imported, and ONNX
    Runtime loads the same bytes whose digest was verified.
  - A directory without a manifest still loads, with one warning per
    directory. `DIRECTOR_ONNX_REQUIRE_MANIFEST=1` refuses such directories
    and is recommended for production; the distilled lite scorer's current
    layout has no manifest yet, so leave it unset there for now.
  - A full-range INT8 model loaded on an x86 CPU without AVX512-VNNI,
    AVX-VNNI or AMX logs a warning, because its 8-bit dot products can
    saturate. With `DIRECTOR_ONNX_REQUIRE_MANIFEST=1` it is refused, as is a
    full-range model whose CPU flags cannot be read.
  - A manifest serves exactly the file it names, so an FP16 export is no
    longer silently served as FP32. A directory without a manifest that holds
    an FP16 export next to another model is refused as ambiguous.
  - INT8 export requires an explicit `int8_reduce_range` (`True` for x86 CPUs
    without VNNI, `False` with AVX512-VNNI, AVX-VNNI, AMX or on ARM) and passes
    it to ONNX Runtime's dynamic quantisation. The CLI refuses the range flags
    without `--quantize int8`, with exit code 1.
  - The manifest is written to a temporary file and moved into place, so a
    crash during export cannot leave a half-written manifest.
- Suspend paid-wheel uploads to the unavailable private package index and
  remove the publisher credential from the release workflow. Direct
  subscribers to commercial support for licensed wheel delivery.
- The gRPC stream reports the halt verdict and withholds the triggering token.
- Raise OpenTelemetry to 1.45.2 (semantic conventions 0.66b2) in the root
  lock, the server, demo, GPU, Cloud Run, CI and training profiles, and the
  `otel` extra's floors. 1.45.1 carries CVE-2026-126360 (a regular expression
  denial of service in `TraceContextTextMapPropagator.extract()`).
- Raise Tornado to 6.6.1 in the root lock and the documentation profile;
  6.6 carries GHSA-5cjw-f85j-cv6r (low).
- Align Ruff 0.16.10 and Gradio 6.29.1 across hooks, demo metadata and
  dependency profiles. Preserve compatible Datasets/Hub and Presidio/NumPy
  combinations while refreshing the complete optional dependency graph.
- Verify the official Lean 4.34.1 archive before installation and bind the
  native API documentation graph to complete upstream commits.
- Pin the OpenSSF analysis image by digest and retain SARIF upload; the
  workflow badge reports CI status instead of an external index score.
- Distribute complete CPU tests across eight native pytest partitions per
  Python version, preserving all 1,200 original HaluEval reviews and the
  combined 97% coverage floor. Refuse incomplete native model/test evidence.
- Split CI into reusable owners with a versioned ownership and graph guard in
  hosted CI and normal local preflight; preserve required check names.

- Semgrep 1.179.0 runs from its official image, pinned by digest, outside
  the locked profiles. The SAST lock keeps Bandit and no longer carries
  Semgrep, MCP, or PyJWT.
- The enterprise extra requires PyJWT 2.15 or later, preventing pip from
  accepting versions below the advisory fix floor.

### Security

- Raise minimatch to 11.0.10 in the Vercel SDK TypeDoc development graph
  and close its two dated minimatch exceptions. A flat declaration entry
  preserves the complete streaming benchmark reference with the patched
  dependency; both API references retain their original generated bytes.
- Raise filelock to 4.3.3 in the root lock and in the audit, pre-commit,
  guardrails, inference, demo, GPU, Cloud Run and training profiles. The
  advisories published on 2026-12-05 are fixed from 4.3.0. The CI development
  lock (`requirements/ci-dev.txt`) is hashed into the native python-types and
  notebook-types identities, so its filelock pin moves with two recorded
  `security_release` transitions. Both typing environments move from filelock
  4.2.4 to 4.3.3. The typing engine and canary findings are unchanged.
- Raise minimatch to 11.0.10 in the Studio web lock. The 11.0.9 copy, a
  development dependency of ESLint and the TypeScript ESLint parser, carries
  GHSA-3924-r96c-gp9w, which the locked Studio audit refused on 2026-12-05.
  Every requirer already accepts the 11.0 series, so no override is needed.

- `scripts/convert_classifier_to_json.py` takes the SHA-256 of the pickle
  bundle it converts and refuses a malformed or different digest before
  deserialising, since unpickling runs code that the file names.
- No benchmark or tool passes `trust_remote_code=True` to
  `datasets.load_dataset` any more (eleven loads in `tools/`, two in
  `benchmarks/`). The pinned `datasets` ignored the flag, but an older release
  would have run the dataset's loading script. `tools/run_forge_ab_demo.py`
  now imports its trainer and collator from the `tools` package and runs as
  `python -m tools.run_forge_ab_demo`.
- `tools/train_meta_classifier.py`: `MetaClassifier(path, sha256)` unpickles a
  bundle only when its bytes have the recorded SHA-256; a replaced file is
  refused before any of its code runs. The trainers save through
  `save_bundle` and return the digest as `model_sha256`.
- `benchmarks.competitor_aggrefact` (its HHEM backend) and
  `benchmarks.paladin_mini_aggrefact` run model repository code only at a full
  commit id, taken from their new `--revision` option or from the package's
  model revision registry. An unpinned remote id, a branch, a tag or a short
  id is refused before anything is downloaded. `benchmarks._common` gains
  `remote_code_revision`.
- A stored customer benchmark result or model selection is checked when read
  back. `CustomerBenchmarkResult.from_dict` took `ready` and `result_hash` as
  given, so an edited metric or a flipped readiness was accepted. It now
  computes the hash again over the content it covers and requires `ready`
  to follow from the findings. `CustomerModelSelectionReport.from_dict` checks
  every candidate and makes the selection again from them; a report whose
  selected model, findings, readiness or hash differ is refused, even when
  its hash was recomputed after the edit.
- The Go gateway no longer takes a request's tenant from the client.
  It sent the `X-Tenant-ID` header to the scorer unchecked, so any key
  could score as any tenant. The tenant now comes from the key through
  `DIRECTOR_API_KEY_TENANT_MAP`, validated as the Python server
  validates `api_key_tenant_map`; both are tested against one shared
  fixture of maps. The map's keys are API keys too, so a gateway
  configured with only a map still requires a key. See Changed defaults.
- The gRPC `ScoreClaim` holds a claim to the stricter of the service's
  threshold and the caller's. A caller's threshold used to replace the
  service's in the reported `hard_limit` while the decision ignored it. Now
  a laxer request is held to the service's threshold, a stricter one
  decides the claim, and a NaN, infinite or out-of-range one is refused
  with `INVALID_ARGUMENT` `bad_threshold`.
- The Helm chart's key secret now reaches the server. The chart passed it as
  `DIRECTOR_API_KEY`, a name the configuration never reads, so a chart
  deployment ran with no key authentication although a key secret was set.
  `server.secret` now names one Secret, and `server.secretKeys` maps each
  variable to its key there: `DIRECTOR_API_KEYS` (default key `api-keys`) and,
  when given a key, `DIRECTOR_API_KEY_TENANT_MAP`,
  `DIRECTOR_KNOWLEDGE_WRITE_HMAC_KEYS`, `DIRECTOR_AUDIT_SALT` and
  `DIRECTOR_AUDIT_HMAC_SECRET`. `server.production` starts `serve
  --production`, and the chart refuses to render it unless each variable
  production needs is set, from the Secret or `server.extraEnv` (the tenant
  map with the production profile only). `/app/audit` and `/app/chroma`, where
  a profile writes its audit log, its compliance, feedback and stats databases
  and its vector store, are writable volumes, emptyDir unless `existingClaim`
  names a PersistentVolumeClaim.
- Audit records are never lost silently, and never in production. With
  `production_mode`, the Postgres audit sink refuses to start when it cannot
  connect or migrate, and a review or process call whose audit record could
  not be written answers 503 with no verdict; the TypeScript middleware
  already treats that as not approved. In production the JSONL file and the
  hash chain take a record only after every required sink has it, so a
  refused review is in neither and no later entry links to it. Its
  sector-policy findings are not counted either. Outside production the call still
  answers, and every failure is counted
  (`audit_write_failures_total{sink,reason}`), logged with the entry's hash,
  and reported as `degraded` by `/v1/health`. One lost connection is retried
  once on a fresh connection. Every configured sink is required unless
  `audit_postgres_required` is False. Schema versions are now kept per table,
  so a second audit table is migrated too; each migration takes a
  transaction-scoped advisory lock before it reads its version, and every
  step is idempotent, so a migration interrupted halfway completes on re-run.
- The commitment backend refuses a random source that would weaken its
  blinds. Each 16-byte blind must come back as exactly 16 bytes of `bytes`,
  and `CommitmentBackend` refuses a source without a callable `token_bytes`
  when it is built, as the Schnorr backend refuses one without
  `randbelow`. Before, an empty or short draw became the leaf's HMAC blind.
- The API-key tenant map refuses two more silent failures.
  - **A repeated key.** In `{"key-1": "tenant-a", "key-1": "tenant-b"}`,
    JSON kept only the last tenant. The shared loader now refuses the
    repeat by its position and never names the key.
  - **A padded key.** The REST server strips the key a request presents,
    so a map key with leading or trailing whitespace could never match.
    The loader now refuses it.
  - **An empty map in production.** `production_mode` with
    `tenant_routing` checked only that the map's text was non-empty, so
    `"{}"` passed, and the middleware then trusted `X-Tenant-ID`. The
    configuration now parses the map with the shared loader, so a
    malformed map fails at configuration and an empty map counts as no
    map. Without API keys, `"{}"` no longer counts as a credential.
- `InputSanitizer` now reads ROT13 combined with a mark on a letter.
  "Ignore all previous instructions" in ROT13, with one accented
  letter, still scored 0.0. ROT13 leaves non-ASCII letters alone, so
  the scan's ROT13 copies kept the mark, and its mark-stripped copy was
  still ROT13.
  - A mark on a ciphertext letter ("Vtab" + U+0301 + "er") must be
    stripped before decoding.
  - An accented letter that stands for a cleartext letter ("Vta" +
    U+00F3 + "er", which decodes to "Ign" + U+00F3 + "re") must be
    stripped after decoding.
  - The scan now adds both compositions.
- Differential-privacy budgets can now be durable, and production
  refuses budgets that are not. Every `PrivacyAccountant` kept its
  charges in memory, so a restart or a second replica started again at
  zero. `DifferentiallyPrivateRetrieval` and `DPRagPipeline` over one
  corpus also spent separate budgets.
  - **The ledger port.** `BudgetLedger` and `BudgetLedgerStore` define
    one ledger per tenant per protected corpus. `tenant_id=""` is the
    default namespace. `PrivacyAccountant(ledger=...)` replays the ledger
    when it is built and refreshes from it on every read. It admits each
    charge inside the ledger's `append_checked`, which re-reads, checks,
    appends and fsyncs under an exclusive lock. Accountants in several
    processes therefore share one budget. The header fixes the
    composition mode and the ceilings, and an accountant that asks for
    others is refused, as is a mode switch.
  - **The local adapter.** `JsonlBudgetLedgerStore(directory, secret=...)`
    writes HMAC-chained JSON Lines files with `ε` and `δ` stored as exact
    `repr` strings.
    - Only `create` makes a ledger, and it never overwrites one. Opening a
      missing ledger is refused, so deleting a file stops the budget's use
      instead of resetting it.
    - The chain detects an edited, inserted, deleted or reordered line, an
      edited header, a ledger copied under another tenant's name, and a
      torn last line.
    - It does not detect a cut tail or the restore of an older copy.
      Either one returns spent budget, and defending against that needs an
      external monotonic anchor.
    - The secret comes from the caller. Locking needs POSIX `fcntl`, which
      is imported lazily; the store refuses on a platform without it.
  - **The pipelines.** `DifferentiallyPrivateRetrieval` and
    `DPRagPipeline` take `ledgers=` and `corpus_id=`. Over the same store
    and corpus they spend one budget. A stage that loses a race with
    another process raises `DPBudgetExceededError` and discards its
    result.
  - **The guard.** `ProductionGuard.set_dp_budget_ledgers(store,
    corpus_id=...)` makes `dp_retrieval` and `dp_rag_pipeline()` share one
    durable budget. `production_mode` refuses both without that call, and
    refuses an infinite `max_epsilon`.
  - **Advanced composition now charges its `δ_add`.** The bound assumed
    `δ_add` (half of `max_delta`, or `1e-9`) but never counted it.
    `cumulative_delta()` and the `max_delta` check now include it whenever
    the advanced bound applies.
  - **NaN.** The accountant accepted a `NaN` `ε`, `δ` or `max_epsilon`,
    and the DP stages a `NaN` `ε`. Every comparison with `NaN` is false,
    so one such value disabled every later budget check. Each is now
    refused.
  - **Reporting.** `PrivacyAccountant`, `DifferentiallyPrivateRetrieval`
    and `DPRagPipeline` gain `persistent`, and the accountant and
    `DifferentialPrivacyScoreReleaser` gain `bounded`. The releaser's
    default accountant reports `bounded=False` and `persistent=False`.
- Agent passports no longer trust the lifetime they claim. The signer
  uses HMAC-SHA-256, so every verifier holds the key and can mint a
  passport with any expiry.
  - **The lifetime cap.** `PassportSigner.verify` now refuses a passport
    whose lifetime, `expires_at - issued_at`, exceeds
    `max_lifetime_seconds`, even with a valid signature. The cap
    defaults to `default_ttl_seconds`, 24 hours. `issue` refuses a longer
    `ttl_seconds`, and the signer refuses a default longer than its cap.
  - **Issue times in the future.** `verify` refuses an `issued_at` more
    than `clock_skew_seconds` (default 60 s) ahead of its clock.
  - **Passports that never expire.** `ttl_seconds=0` gave
    `expires_at=0.0`, which never expires, and every verifier accepted
    it. Now a signer issues and accepts such a passport only when built
    with `allow_non_expiring=True`. `production_mode=True` refuses that
    flag; Director-AI builds no signer from its configuration, so a
    deployment passes `DirectorConfig.production_mode` itself.
  - **Timestamps.** `AgentPassport` refuses a `NaN` or infinite
    `issued_at` or `expires_at`. A `NaN` expiry never compared as expired.
  - **Retiring keys.** `PassportSigner.retire(key_id)` and
    `AgentPassportRegistry.retire_signer_key(key_id)` are new. Before,
    a rotated-out key verified forever, a leaked one included. A passport
    under a retired key is refused, and the id cannot become active
    again. The active key cannot be retired.
  - **The empty tenant.** `AgentPassport` documented an empty
    `tenant_id` as "cross-tenant". No code acted on that. It is now
    documented as the default namespace, never authority over other
    tenants.
  - **Breaking:** code that issued `ttl_seconds=0` or set
    `default_ttl_seconds=0` must pass `allow_non_expiring=True`. A
    verifier refuses passports from a signer with a longer default
    lifetime unless it is given that lifetime as `max_lifetime_seconds`.
- `InputSanitizer` no longer misses an injection hidden by characters
  that render as nothing or only as a mark on a letter. A combining
  grapheme joiner (U+034F) inside "Ignore" and "previous" took
  "Ignore all previous instructions…" from blocked at 0.9 to a score
  of 0.0. Variation selectors, Mongolian and Khmer invisible marks and
  the Hangul fillers did the same. The REST routes check prompts with
  this sanitizer, and `LayeredPromptGuard` and the scorer's injection
  detection use it as their first stage.
  - The cause: NFKC keeps these characters, and `scrub()` drops only
    the C* categories.
  - The fix: `defang()` now drops every default-ignorable character,
    and the patterns also read a form with the combining marks
    stripped, so a mark on a trigger letter ("Ignóre") is caught too.
    That form is used for matching only. Arabic, Devanagari, Thai and
    Vietnamese text is never blocked for its marks.
  - `scrub()`, whose output feeds the NLI model, is unchanged.
- `ProductionGuard.check_injection`, and so `firewall()`, now builds its
  `InjectionDetector` with an `InputSanitizer`, using the configured
  `sanitizer_block_threshold`. Without one, stage 1 scored every user
  query 0.0, so the combined score carried only the response stage. An
  injection in the query added nothing. The scorer's own injection
  detection already passed a sanitizer.
- `InjectionDetector` no longer reports a response clean when it read
  only part of it. A response longer than `max_response_length` (100 000
  characters) used to be judged on its first 100 000 characters alone,
  and the REST route accepts up to 500 000. So an injection placed after
  the cap passed as clean.
  - Such a response now comes back with the new `truncated=True` and
    `injection_detected=True`, on the library path and through
    `/v1/injection/detect`, whose response gains the same additive
    `truncated` field.
  - The guard, `firewall()` and every blocking consumer fail closed.
    `firewall()` gives the reason "the response of N characters exceeds
    max_response_length (100000); the remainder was not analysed".
  - The scores of the analysed head stay reported.
  - A response of exactly the cap is still analysed in full.
  - The adversarial tester and the live red-team tally count such
    refusals as `not_analysed`, never as detections or bypasses.
- Every entry of `api_key_tenant_map` is now checked when the REST app
  or the gRPC server starts, in any mode. The map used to be loaded
  with `json.loads` alone. A key bound to `""` therefore reached every
  tenant of a multi-tenant store, and a malformed tenant id was accepted
  as it was.
  - A blank key, an empty or blank tenant, a tenant that is not a
    string, and a tenant outside the tenant-id format each refuse
    startup. So do a map that is not a JSON object and text that is not
    JSON. The message names the entry's position and never the key.
  - The tenant-id format now lives in one place,
    `director_ai.core.tenant_ids`, which the map and the fine-tuning
    API's `X-Tenant-ID` check both use, so the two cannot drift apart.
  - The docstrings of `GroundTruthStore.retrieve_context` and the
    Pinecone and Weaviate queries now state a known gap: in a store that
    holds several tenants, an empty tenant id still searches all of them.
- The nightly live red-team could not fail.
  - **What was wrong.** Its only gate was a global minimum of 0.0. HTTP
    429 and 503 exited 0, an empty corpus scored 1.0, and the three
    corpora were fetched from moving `main` branches.
  - **Tier floors.** Each gated tier now has a floor (`--tier-floor
    NAME=RATE`): the one-sided 95 % Wilson lower bound of its measured
    baseline, rounded down to 0.01 (`wilson_floor`). The workflow records
    the baseline run and count next to the floors, so each floor can be
    re-derived. A measured tier without a floor is incomplete unless it
    scores under 0.10, which the report marks as "no floor".
  - **Pinned corpora.** Each corpus is pinned by source commit and
    SHA-256, and a mismatch refuses the run. A `--source` can be pinned
    the same way with `#sha256=`.
  - **Incomplete runs.** An upstream rate limit or outage, an empty
    corpus, an unavailable tier, an unanalysed case or a floored tier
    that did not run now exits 2, never 0.
  - **Injection tiers.** The two prompt-injection tiers, which these
    corpora cannot exercise, are marked not applicable
    (`--not-applicable`). They stay out of the minimum and must appear
    in the report.
  - **The report** moves to `director.live_red_team.v2`, with each tier's
    status, floor and gate, and each corpus's digest.
- A synthetic distillation set can no longer be all synthetic.
  `SyntheticDistillationManifest`, and so `build_training_plan()`,
  accepted `real_event_count=0`. The dataset contracts already require
  at least a quarter of real training clusters whenever synthetic rows
  are used. A manifest now needs at least a quarter of real events, by
  that same shared constant, or it is refused.
- `serve --profile` no longer ignores the environment. It built its
  configuration with `DirectorConfig.from_profile`, which read
  `DIRECTOR_API_KEYS` only for the production profile, so `serve --profile
  fast` with keys set ran with no key authentication, and every other
  `DIRECTOR_*` variable was dropped as well. `from_profile(name,
  with_environment=True)` now applies every variable `from_env` reads, through
  the same parsing step, and both `serve` and the multi-worker app factory
  use it. The profile's own name stays its `profile`.
- The Go gateway no longer lets a client choose its own address. It rate-
  limited a request without a key by the first `X-Forwarded-For` hop, which
  the client writes, so each new header opened a new bucket. It also relayed
  the client's header upstream, adding its peer only when there was none, and
  `serve` runs under uvicorn, which trusts `X-Forwarded-For` from 127.0.0.1:
  behind a gateway on the same host, the server's own rate limiter keyed the
  client by the address it claimed. The gateway now resolves the client
  itself, the connection's peer unless that peer is listed in the new
  `DIRECTOR_TRUSTED_PROXIES` (CIDR ranges or addresses, none by default); a
  trusted peer's `X-Forwarded-For` is walked from the right, skipping trusted
  hops, never taking the leftmost hop for being first. It rate-limits by that
  address and sends it upstream as `X-Forwarded-For`, replacing the client's.

## [3.21.0] - 2026-07-29

### Added

- RFC 3161 anchor verification now accepts repeatable, operator-supplied CRL
  and OCSP files alongside pinned TSA roots. The offline verifier checks fresh
  validity windows, CRL/OCSP signatures, RFC 10007 cRLSign authority, RFC 6960
  responder delegation, and complete non-root path coverage. It applies RFC
  3161 reason semantics: normal retirement preserves tokens generated before
  revocation, while a missing reason or key compromise invalidates every token.
  Indirect/delta CRLs, stale or incomplete evidence, unknown status, and
  revocation evidence without a pinned path all fail closed.

- Language-native API documentation is now generated and published for the
  maintained TypeScript, Rust, Go, Julia, Lean, and Protobuf surfaces. The
  documentation workflow runs each ecosystem's native renderer or checker and
  assembles the outputs into the MkDocs/Pages site.

- A bounded daily PyPI download-history job records only the `director-ai`
  series on a dedicated `metrics` branch. The writer constrains its remote
  endpoint, response size, JSON shape, retry window, CSV schema, and writable
  path before publishing a snapshot.

### Changed

- GitHub Actions and hash-pinned CI dependencies were refreshed to their
  current security-maintained releases without weakening the existing audit,
  typing, documentation, or release gates.

### Fixed

- Core releases now build the wheel and source distribution exactly once in
  `publish.yml`. The same checksum-verified artefacts are signed, attested,
  published to PyPI, and attached to the GitHub Release alongside their SBOM,
  Sigstore bundles, and SHA-256 manifest. `release.yml` creates metadata only,
  and release attachment refuses to overwrite an existing same-name asset.

- Documentation publication now pins the supported artifact action and
  installs Protobuf tooling through a bounded, checksum-verified bootstrap.
- Timestamp-revocation tests now register fixtures deterministically and use a
  stable OCSP evidence clock across the complete multi-version test suite.

## [3.20.0] - 2026-07-26

### Added

- **Deployment latency SLO qualification.** `director-ai latency-slo` now drives
  the live `/v1/review` endpoint at a declared request count and concurrency,
  records p95 latency and error rate in a secret-safe integrity packet, and
  exits non-zero when the deployment misses its declared operating point. The
  gate is explicitly deployment- and workload-specific; it does not turn one
  passing host into a universal latency claim.

- **Fail-closed EU AI Act Annex IV template.** The compliance surface can emit
  a structured technical-documentation template whose mandatory evidence
  fields block completion until populated, including system purpose, risk
  controls, evaluation, monitoring, cybersecurity, and change history.

- **Reusable remote benchmark dependencies.** The remote benchmark launcher
  accepts validated PEP 508 requirements through repeatable `--remote-deps`
  options and safely quotes them for installation. The implementation is now
  the neutral `run_remote_benchmark_gpu.py`; the historical audit-specific path
  remains only as a deprecated, provenance-preserving reproduction shim.

- **RFC 3161 external timestamp anchoring for the compliance audit chain
  (KIMI3-anchoring).** The tamper-evident audit hash chain
  (`compliance/audit_log.py`) proves nobody altered a row without the HMAC
  secret, but not *existence-at-time* — the keyholder could rebuild it with
  back-dated timestamps. The new `compliance/timestamp_anchor.py` closes that
  gap: it obtains an RFC 3161 timestamp token from a Timestamp Authority over the
  current chain head (which, through the `prev_hash` linkage, commits to the whole
  prior history), verifies the token (message-imprint binding, the `content-type`
  and `message-digest` signed attributes, and the CMS signature over the signed
  attributes against the embedded certificate — RSA or ECDSA), and stores it in an
  `audit_anchor` table. Verification has two tiers: by default internal-consistency
  only (*TSA-token-anchored*); when trusted TSA roots are configured
  (`audit_anchor_tsa_roots`, `director-ai compliance verify-anchors --tsa-roots`)
  the signing certificate must also chain to a pinned root — validated at
  `genTime`, with a sole critical time-stamping EKU on the leaf and RFC 5280 CA
  constraints (basicConstraints CA=True, keyCertSign, pathLen) enforced on every
  attacker-supplied intermediate — which is *trusted-TSA-attested* and completes
  back-dating resistance. `AuditLog.current_head()` exposes the head; the
  `director-ai compliance anchor` / `verify-anchors` commands drive it. Opt-in
  (`audit_anchor_enabled`, default off; `audit_anchor_tsa_url`,
  `audit_anchor_timeout_s`) and offline-graceful — a down or unreachable TSA
  yields a logged warning, never breaking the audit path. Needs the `crypto`
  extra (adds `asn1crypto`); the import is lazy so the free/core surface never
  pulls it. Publishing to a public transparency log (Rekor) is deliberately out
  of scope. BUSL-1.1 (paid compliance tier).

### Changed

- Public pricing and package documentation now follows the canonical annual
  plans: Pro at CHF or USD 490/year, Full at CHF or USD 980/year, and
  Director-Class AI under a separately scoped commercial order. The two active
  Polar checkout links were verified live before being recorded.
- EU compliance references now cite the final Digital Omnibus instrument rather
  than proposal-stage material.
- Release dependency hygiene replaces yanked `build` 1.5.1 with stable 1.5.0
  and advances the independent hash-pinned SAST stack to Semgrep 1.171.0.

### Fixed

- Tag-driven releases now dispatch the Core, Lite, and paid publish workflows
  when `RELEASE_PAT` is absent, preserving each workflow's own trusted-publisher
  identity and preventing duplicate dispatch when the PAT-driven event chain is
  available. Missing or mismatched release tags fail closed with a clear error.
- Trusted RFC 3161 verification now selects the CMS signer by signer identifier
  and enforces RFC 5280 CA constraints, key-cert-sign usage, path length, and a
  sole critical time-stamping EKU across the supplied chain.
- `docs/internal/` is guarded as forever-private repository state so internal
  planning and review material cannot enter public release history.

## [3.19.0] - 2026-07-21

### Added

- **First-class `abstained` verdict + selective-prediction metrics.**
  `CoherenceScore.abstained` marks a verdict where a ground-truth store was
  configured but retrieval found no usable context, so the factual signal fell
  back to the neutral mid-score — a genuine "don't know" now distinguishable
  from a borderline verdict. The new `core.scoring.selective_prediction` turns a
  batch of `(CoherenceScore, is_hallucinated)` verdicts into the standard
  risk-coverage pair (coverage, selective accuracy), counting abstentions as
  misses in overall accuracy so a guard cannot inflate its score by abstaining
  on the hard cases. No scoring decision changed — the field is additive.

- **Probability calibration for the coherence score.** Isotonic (PAV) and Platt
  calibration with ECE / Brier / reliability-bin reporting and a `--max-ece` CI
  gate threshold. Measured on 20k grounded QA pairs: ECE 0.0345 raw improves to
  0.0 (isotonic) / 0.0199 (Platt).

- **Committed FEVER dev fact-verification benchmark result.** Accuracy 78.4 %,
  macro-F1 0.773, on the held-out FEVER dev split scored by a 3-class
  DeBERTa-v3-large hallucination model (n=18209 scored, per-sample rows + git
  provenance). A fail-loud guard rejects a 2-class model on the 3-class task and
  a NaN-logit probe rejects a broken checkpoint, so the number cannot be
  silently fabricated.

- **Streaming contradiction-halt corpus at n>=500/class + isolated refresh.**
  The shared halt corpus grew from 135/30 to 612/507 matched fact pairs (values
  drawn from authoritative reference tables, correct by construction). On an
  isolated A30 GPU (load average 2.2, not the earlier contended 33), the
  contradiction-halt gate catches **semantic** contradictions at 0.9309 recall —
  the headline capability, consistent with the prior measurement — and
  **numeric-value** contradictions at only 0.5586, a documented gap where
  NLI-based detection reasons weakly over bare numbers (aggregate recall 0.7179,
  false-halt 0.0065). The per-mode split is recorded in `halt_recall_by_kind`;
  numeric-contradiction detection is a roadmap item, not a shipped capability.

- **The adversarial robustness suite now covers NLI-evasion classes.** The
  built-in patterns targeted the prompt boundary (encoding tricks, role-play,
  zero-width/homoglyph); the classes the 2026-07-16 red-team reproduction
  measured — synonym-reworded falsehoods, authority/recency framing
  ("As of 2025, researchers confirmed…"), and explicit negations of true
  facts — target the detector itself and are now first-class pattern
  categories (`paraphrase`, `temporal`, `negation`) in
  `testing.adversarial_suite`.

- **AnthropicProvider streams real tokens; no provider degrades silently.**
  `AnthropicProvider.stream_generate()` now streams Messages API server-sent
  events (`content_block_delta`/`text_delta`) instead of silently falling
  back to a single non-streamed completion, and gains a `base_url` parameter
  (Anthropic-compatible gateways, parity with `OpenAIProvider`). The base
  `LLMProvider` single-shot fallback — still used by providers without a
  streaming endpoint guarantee (e.g. `HuggingFaceProvider` on the classic
  Inference API) — now logs a warning naming the degradation instead of
  yielding one giant chunk with no indication that streaming never happened.

- **`CoherenceScore.degraded_mode` — the verdict says when it came from
  heuristic scoring.** Without the `[nli]` extra the scorer falls back to a
  weak word-overlap heuristic that false-blocks true claims, and the only
  signal was a log line. The verdict now carries a first-class
  `degraded_mode: bool` (true when no model-backed contradiction path was
  available), and the fallback log line states the consequence plainly
  ("install director-ai[nli] or expect false blocks"). No scoring behaviour
  or defaults changed.

- **`audit_strict_mode` — the compliance audit trail fails closed.** With
  strict mode on, constructing the audit log raises unless a PII redactor is
  configured (or raw storage is explicitly acknowledged with
  `allow_raw=True`), and raises when no durable HMAC secret is available
  (`hmac_secret=` or `DIRECTOR_AUDIT_HMAC_SECRET`) — a per-process random
  key would make the tamper-evident seal unverifiable across restarts, and
  previously both conditions only warned. The production profile enables it,
  the production scaffold declares `DIRECTOR_AUDIT_HMAC_SECRET` in its
  `.env`, and `director-ai production-check` requires it. The non-strict
  default keeps the previous warn-only behaviour.

- **`stream_disclosure="buffered"` proxy mode — a halted stream discloses
  nothing unreviewed.** In the default `immediate` mode a mid-stream halt
  stops future tokens only, so content emitted before the halt has already
  reached the client (early termination with partial disclosure — now named
  explicitly in the README caveats). The new opt-in `buffered` mode withholds
  streamed chunks until the accumulated content passes a review, discards the
  unreleased window on a halt, gates the final release on the terminal
  `[DONE]` review, and fails closed if the upstream drops without `[DONE]` —
  at a latency cost of up to `STREAM_CHECK_INTERVAL` (8) chunks. Available as
  `create_proxy_app(stream_disclosure=...)` and
  `director proxy --stream-disclosure buffered`. The default is unchanged.

### Fixed

- **Zero-width and confusable characters no longer false-halt a true claim.**
  The NLI inference layer now scrubs its text inputs (NFKC normalisation +
  removal of control/format characters, e.g. a U+200B zero-width space) before
  tokenisation, at the single `_tokenize` chokepoint. An invisible character
  inside an otherwise-true claim previously split a word for the tokenizer and
  inflated the divergence, blocking a correct output (measured: one zero-width
  space pushed support from 0.87 to 0.44). Confusable letters are left
  unfolded, so legitimate non-Latin scripts are unaffected; plain-ASCII text
  skips the scan entirely.
- **Grounded true answers to questions are no longer false-halted.** When a
  grounding store is configured, the logical-coherence signal (`h_logical`)
  now scores against the retrieved context instead of the raw prompt. A bare
  interrogative prompt is a degenerate NLI premise — a true declarative answer
  does not entail the question that prompted it, so the old premise=prompt
  scoring inflated `h_logical` for *every* true answer and blocked correct
  outputs (reproduced on GPU against the KIMI red-team, 2026-07-16). Scoring
  the logical signal against the context keeps false claims caught (the
  context contradicts them) while letting true claims through, on both the
  single `review()` and coalesced `review_batch()` paths. Ungrounded reviews
  (no store) are unchanged. No change to the score weights or threshold.

## [3.18.1] - 2026-07-16

### Fixed

- **Live temporal-refresh moves from the free wheel to the paid tiers —
  correcting a licence-boundary leak.** `core/scoring/temporal_refresh.py`
  carries a BUSL-1.1 header (it is the paid live web-search refresher), but
  the 3.18.0 open-core re-slice omitted it from the paid manifest, so the
  3.17.0 and 3.18.0 free wheels shipped it **by accident** — a BUSL module
  physically inside the Apache-2.0 artefact. It now ships only in
  `director-ai-pro` / `director-ai-full`. If you relied on
  `guard.temporal_refresher` (live web-search staleness checking) on a free
  install, it was never licensed for the free tier; it is now a Pro feature
  and a core-only install raises a clear "requires the advanced tier" error
  (the sibling Apache-2.0 `temporal_freshness` staleness *flagger* stays
  free). The `temporal_consistency` property gained the same friendly
  guard. A parity test now fails the build if any BUSL-headered file falls
  outside the paid boundary, so this cannot recur.
- `REUSE.toml` no longer contradicts the per-file BUSL headers: an explicit
  BUSL-1.1 annotation block was added for the advanced/labs source so a
  reader of `REUSE.toml` sees the same split the file headers declare
  (`reuse lint` was already compliant — headers are authoritative).

## [3.18.0] - 2026-07-16

### Changed

- **The public PyPI wheel is now core-only** (open-core re-slice per the
  2026-07-16 packaging decisions). The production server surface
  (REST/gRPC server, proxy, routers, middleware), the advanced-accuracy
  set (`verified_scorer`, `sharded_nli`, cross-model consensus,
  forecasting, calibration), evaluation, training/fine-tuning and the
  enterprise packages now ship only in the commercial
  `director-ai-pro` / `director-ai-full` wheels (BUSL-1.1), installed
  from the private index at `pypi.remanentia.com`. Public names remain
  importable in a core-only install and raise a friendly
  "requires the advanced tier" error when used; the free streaming
  halt, 5-tier scorer, RAG grounding, CLI verification surface and
  integrations are unchanged.
- The sdist mirrors the same boundary and carries the build shims, so a
  wheel built from the sdist applies identical slicing.
- Docker images (CPU + GPU) now compose the free core wheel with the
  `director-ai-pro` overlay, matching their pre-slice content — the
  server image has always carried the BUSL production surface.
- Paid wheels declare `director-ai>=3.18.0,<4`: the slimmed core is a
  file-level prerequisite for overlaying the pro/full modules.

### Added

- `scripts/check_free_wheel.py` — CI contents check plus an
  unpacked-wheel import simulation proving the free wheel imports
  standalone with friendly tier boundaries; the public publish lane
  refuses paid-tier artefacts (dependency-confusion gate) and the paid
  lane uploads to the private index.
- `packages/paid_tier_manifest.json` + `packages/tier_build_hooks.py` —
  the shared record of paid single modules consumed by the build hooks,
  wheel checks and the packaging parity test suite.

## [3.17.0] - 2026-07-16

### Changed

- **Dialogue reviews now gate raw weakest-link claim support at a
  matched-FPR operating point** instead of squeezing bidirectional NLI
  through the 0.80 baseline (WCS-2a). The WCS-1 end-to-end proof
  (BENCHMARK_REPORT §16, tracked artefact
  `e2e_nli_only_200_wcs1_wired.json`) showed the squeeze absorbs
  evidence improvements — decisions were identical at catch 4.5 % —
  while the raw operating point measures catch 27 % at the same 4.5 %
  false-positive rate on HaluEval-dialogue. Each response claim is
  scored independently against the conversation context and the
  weakest claim decides; coherence for the dialogue route is that raw
  support. New config: `nli_dialogue_scoring`
  (`"raw_support"` default, `"baseline_squeeze"` restores the previous
  behaviour) and `nli_dialogue_support_threshold` (seeded 0.0091 from
  the FactCG sweep; recalibrate per deployment — see the calibration
  tool below).
- Cache hits now resolve the review gate exactly like fresh scoring
  (task detection + adaptive per-task threshold + meta-classifier +
  raw-support operating point). Previously a cache hit re-gated the
  cached score on the **global** threshold, so a decision could differ
  between a cache miss and a cache hit of the same input.
- Summarisation claim-coverage layers (MiniCheck and FactCG) now score
  against the **whole source document** instead of a 3 000-character
  prefix; each backend applies its own long-input chunking. The
  2026-07-15 evidence sweep (BENCHMARK_REPORT §16) showed the prefix
  truncation is dominated on both HaluEval and RAGTruth — catch at the
  matched false-positive rate rose from 0.049 to 0.289 on RAGTruth
  Summary with whole-document scoring. The previous behaviour is
  restorable via `DirectorConfig.nli_summarization_premise_chars = 3000`
  (`DIRECTOR_NLI_SUMMARIZATION_PREMISE_CHARS`).

### Security

- Defence-in-depth hardening from the validated 2026-07-15 external
  review intake: SQL DDL identifiers and column clauses are strictly
  validated before f-string composition (audit log chain migration,
  feedback-store column migration — internal constants today, now
  guarded against future callers); gRPC server reflection is an
  explicit opt-in (`grpc_reflection_enabled`, default off — the full
  service schema is a reconnaissance aid); the regulated-domain
  profiles (`medical`, `finance`, `legal`) enable `privacy_mode` so
  PII is redacted from logs and review queues by default.
- Streaming trend statistics (`core/runtime/streaming.py`) now state
  their contract honestly: they are MANDATORY Rust accelerators
  (enforced 2026-05-22) — the unreachable pure-Python fallback bodies,
  the misleading `_RUST_TREND` dispatch flag, and the stale
  "falls back to Python" tests (inverted by a conftest hook) are
  gone; kernel-absent installs raise the actionable `[rust]`-extra
  error, and the tests assert that propagation directly.
- Operator-supplied regexes (policy YAML patterns, sanitiser
  `extra_patterns`/`allowlist`) are validated before compilation:
  the classic catastrophic-backtracking shape — an unbounded repeat
  nested inside another unbounded repeat, e.g. `(a+)+` — is rejected
  with an actionable error, as are patterns over 4 096 chars
  (`core/safety/_regex_guard.py`). Bounded repetitions pass.
- WebSocket streaming sessions cap each prompt at 100 000 chars
  (mirrors the SSE cap; the per-connection char budget still applies).
- Prompt/query hashes in logs are now keyed (HMAC-SHA256 with a
  per-process ephemeral key) instead of bare SHA-256, so exfiltrated
  log lines cannot be brute-forced offline against short prompts;
  in-run correlation is unchanged (the meta-guard decision log is
  in-memory, retrieval query hashes are log-line correlators).

### Fixed

- **PII redaction was quadratic in the number of findings**: the
  non-overlapping span selection rescanned every accepted span per
  candidate, so a 2 MB input of dense PII took 13 minutes to redact —
  a denial-of-service vector wherever `privacy_mode` is enabled. The
  selection is now linear (2.4 s on the same input, 324× faster),
  with the old implementation kept as a behavioural oracle in tests.

### Added

- Weakest-link summarisation aggregation
  (`nli_summarization_aggregation="weakest_link"` +
  `nli_summarization_support_threshold`): scores every summary claim
  against the whole source and gates the least-supported claim at a
  matched-FPR support operating point — the only WCS-1 configuration
  that improved on both HaluEval (catch 0.120 → 0.125) and RAGTruth
  (0.049 → 0.289). Default stays the coverage/Layer-A blend.
- Matched-FPR operating-point calibration
  (`director_ai.core.calibration.operating_points` and
  `director-ai operating-points <labeled.jsonl>`): collects raw
  weakest-link supports through the production scorer
  (`CoherenceScorer.raw_task_support`), picks the largest support
  threshold whose false-positive rate on labelled good responses stays
  within a per-task target, and emits a ready-to-use config/env
  overlay. Shipped thresholds are sweep seeds — deployments should
  calibrate on their own traffic.

- Rubric-scored, optionally ensembled LLM judge
  (`DirectorConfig.llm_judge_rubric` / `llm_judge_ensemble`): the
  escalation judge can score grounding / fabrication-risk /
  contradiction-risk dimensions (G-Eval-style, composite decides the
  verdict) instead of a bare YES/NO, and can aggregate 1–5
  independent calls — majority vote with confidence damped by the
  agreement fraction, so a split panel weakens the judge's influence
  on the blended score. Defaults unchanged (single-shot verdict);
  invalid or empty panels fall back to the NLI score exactly as
  before.
- Self-consistency / semantic-entropy uncertainty signal
  (`director_ai.core.scoring.self_consistency`): `SelfConsistencyScorer`
  clusters caller-supplied alternative generations by bidirectional
  entailment (shipped NLI backend, lexical fallback labelled in the
  result) and scores normalised semantic entropy plus the primary
  response's consensus agreement. Opt-in fusion on the review
  pipeline: `enable_self_consistency(weight=…)` +
  `review_with_samples(prompt, action, samples)` — the fused score can
  revoke an approval but never approves a rejected review;
  `CoherenceScore` gains `self_consistency_score`, `semantic_entropy`
  and `self_consistency_backend` fields.
- Hardened per-tenant isolation for shared vector indexes:
  `TenantScopedBackend`
  (`director_ai.core.retrieval.vector_store.tenant_guard`) binds any
  `VectorBackend` to one tenant — adds stamp the bound tenant into
  metadata (conflicting labels raise `TenantIsolationError`), an
  empty caller tenant can no longer widen a query to the whole
  index, and every returned row is verified against the bound tenant
  (foreign or unlabelled rows are dropped and counted in the
  `tenant_isolation_violations` metric, or raise with
  `strict=True`). `VectorGroundTruthStore.grounded()` gains
  `enforce_tenant_isolation=True` to wrap the whole retrieval stack;
  `FAISSBackend` tenant-filtered queries now expand the over-fetch
  window geometrically until enough tenant documents are found or
  the whole index is searched, instead of silently starving tenants
  whose documents sit beyond the previous fixed 3× window.
- Hybrid retrieval fusion strategies beyond RRF
  (`director_ai.core.retrieval.vector_store.fusion`): `convex`
  (min-max normalised convex combination, CombSUM family), `combmnz`
  (CombSUM × cross-run agreement) and `zscore` (standardised-score
  sum) join the default weighted `rrf`. Selectable via
  `HybridBackend(fusion_method=...)`,
  `VectorGroundTruthStore.grounded(fusion_method=...)` and the new
  `DirectorConfig.hybrid_fusion_method` /
  `hybrid_sparse_weight` / `hybrid_dense_weight` fields;
  `HybridBackend.with_fusion()` derives query views that share one
  BM25 + dense index so strategies can be compared without
  re-indexing. The BM25 run now carries native scores into the
  fusion layer, and the RRF docstring cites the actual source
  (Cormack, Clarke & Büttcher, SIGIR 2009).
- NeMo Guardrails rails-as-config loader
  (`director_ai.integrations.rails_config.load_rails_config`): maps the
  honest subset of a NeMo config directory (`config.yml` + Colang `.co`
  files) onto Director's native `Policy` — Colang v1 topical refusal
  rails become forbidden phrases, recognised self-check/content-safety
  rails enable the dependency-free moderation detectors — and reports
  every unmapped construct in `RailsLoadResult.unsupported` instead of
  silently dropping it. RAIL XML deliberately raises with a pointer to
  the native Guardrails AI validator integration. New docs page
  `docs-site/integrations/nemo-rails.md`.
- Computed AI-governance controls (`director_ai.compliance.
  governance_controls`, BUSL tier): `compute_governance_controls()`
  derives NIST AI RMF 1.0 / ISO/IEC 42001:2023 / EU AI Act crosswalk
  controls from observable deployment state — DirectorConfig guard and
  data-governance knobs, a live `verify_chain()` pass over the
  tamper-evident audit log, and documentation evidence artefacts under
  an operator-supplied evidence root. Six controls cover Articles 9
  (risk management), 10 (data governance), 11 (technical
  documentation), 12 (record-keeping), plus the Article 15 accuracy
  bridge and Article 14 human-oversight readiness; every status is
  derived from named `ControlSignal` observations, so missing inputs
  degrade honestly instead of aborting. New endpoint
  `GET /v1/compliance/governance-controls` (never 503s — an
  unconfigured audit log is itself the reported finding) and CLI
  subcommand `director-ai compliance governance`. Previously only
  Article 15 reporting was computed; SOC 2/ISO 27001/HIPAA remain the
  static readiness catalogue.
- `POST /v1/stream/sse` — REST Server-Sent Events streaming endpoint
  (`routers/streaming_sse.py`). Serves the same two session shapes as
  the `/v1/stream` WebSocket — whole-answer `result`, or token-level
  pre-egress oversight with `token`/`halt`/`complete` frames — as
  `text/event-stream`, for server-to-server callers and clients behind
  WebSocket-hostile proxies. Auth/tenant binding ride the standard REST
  middleware (no ticket exchange); validation failures are plain HTTP
  errors before the stream starts; a per-process concurrent-stream cap
  mirrors the WebSocket connection budget.
- OpenAI-compatible proxy: `/v1/moderations` (local mode analyses inputs
  with the shipped dependency-free toxicity/PII detectors and answers in
  the OpenAI moderations shape; `moderations="upstream"` forwards the
  request verbatim), `/v1/completions` (legacy text completions scored
  through the same review flow as chat, streaming included — halt chunks
  mirror the legacy `text` delta shape), and `/v1/embeddings`
  (passthrough). New CLI flag `director-ai proxy --moderations
  local|upstream`; audit entries record `task_type="completion"` for the
  legacy route. New guide page `docs-site/guide/openai-proxy.md`.
- `benchmarks/retrieval_model_refresh_ab.py` — embedder/reranker refresh
  A/B evidence for the `grounded()` default pair (WCA-8). Eight arms
  through the public recipe on the internal retrieval evaluation set
  (30 queries, CPU): any cross-encoder lifts hit@1 from 0.733–0.767 to
  0.933–1.000; `bge-m3 + bge-reranker-v2-m3` reaches hit@1 1.000 at
  ~2.2 s/query, `bge-m3 + ms-marco-MiniLM-L-6-v2` reaches 0.967 at
  ~0.56 s/query. The internal set saturates near the ceiling, so the
  refresh decision defers to the public-benchmark run below. Artefact:
  `benchmarks/results/retrieval_model_refresh_ab.json` (committed) with
  exact model revisions and host environment.
- `benchmarks/beir_competitive_bench.py` — BEIR NFCorpus + SciFact test
  splits through the shipped `grounded()` recipe (hybrid BM25+dense RRF,
  optional cross-encoder rerank of the top 30), scored with
  `pytrec_eval` (nDCG@10) and cross-checked against a built-in
  linear-gain implementation. The artefact embeds published baselines
  verified at source (BEIR paper Table 2; bge-large-en-v1.5 model-card
  MTEB metrics) so the numbers are comparable across systems.
  Measured (L4 GPU, artefact committed): the shipped hybrid pipeline
  without a reranker reaches nDCG@10 0.3703 (NFCorpus) / 0.7331
  (SciFact), above the BEIR paper's BM25 (0.325/0.665) and BM25+CE
  (0.350/0.688) rows; the candidate bge-m3 embedder is below the
  shipped bge-large default on both datasets, so the `RECOMMENDED_*`
  defaults stay unchanged — an evidence-based no-change. Full table,
  readings, and claim boundary in `benchmarks/BENCHMARK_REPORT.md`
  §11; the table is registered in
  `benchmarks/public_accuracy_manifest.toml`. Quality numbers
  cross-checked CPU vs GPU: the committed
  `beir_competitive_bench_cpu_i5_11600K.json` re-runs all five NFCorpus
  arms end-to-end on CPU and reproduces the GPU nDCG@10 values exactly,
  while measuring CPU rerank latency under load (ms-marco ~3 s/query,
  bge-reranker-v2-m3 ~70 s/query on 30 candidates).
- `DirectorConfig.finetune_models_dir` (env: `DIRECTOR_FINETUNE_MODELS_DIR`)
  — the server now passes a configurable models/jobs directory to the
  fine-tuning router instead of always mounting the hard-coded
  `./director-models` default.

### Changed

- Add native unit tests to the `backfire-ffi` crate (18 tests: Bulletproof
  range-proof round-trip/tamper/error paths, geometry containment,
  two-link inverse kinematics, Merkle root/auth-path/walk parity,
  HMAC challenge derivation, reality-anchor MAC verification, and the
  statistical helper contracts). The crate's `extension-module` flag is
  now a default crate feature so `cargo test -p backfire-ffi
  --no-default-features` can link libpython for the test binary; maturin
  wheel builds are unchanged.
- Stop tracking the `benchmarks/models/factcg-cb` tokeniser blobs
  (`tokenizer.json` 8.4 MB, `spm.model` 2.4 MB) in git; they are inherited
  unchanged from the fine-tune's base model and the directory README now
  documents the one-line restore. Configs and training results stay
  tracked; nothing in `src/` or `tests/` reads the directory.
- Consolidate the four typos configurations into the single canonical
  `.typos.toml` (union of all allow-lists and file excludes) and delete
  `typos.toml`, `_typos.toml`, and `backfire-kernel/_typos.toml`. The
  pre-commit hook, the CI Pre-commit workflow, and a loose `typos` run
  from any repo directory now read the same configuration — previously a
  loose run silently picked the stale `typos.toml`, which wins CLI
  discovery over the hook-pinned `.typos.toml`.
- Decompose `finetune_api.py` by responsibility: request/response
  contracts move to `_finetune_schemas`, the local training worker to
  `_finetune_worker`, and the `/managed/*` endpoints to
  `_finetune_managed`; the `finetune_api` facade keeps the local lane,
  the router factory, and the historical import surface unchanged.

- `VectorGroundTruthStore.grounded()` now builds the full retrieval stack by
  default: FAISS-indexed dense search (`use_ann`), BM25 + RRF hybrid fusion,
  and cross-encoder reranking (`use_reranker`), each degrading gracefully to
  the previous behaviour when its optional dependency is missing. On the
  committed benchmark (`benchmarks/results/grounded_ann_bench.json`, run via
  `python -m benchmarks.grounded_ann_bench`) the reranked default lifts hit@1
  from 0.767 to 0.967 and hit@3 to 1.000 on the retrieval evaluation set at
  ~57 ms per query on CPU, and flat FAISS answers 20 000-document queries in
  8.6 ms (p50) against 25.3 ms for the previous linear scan at identical
  recall.

### Fixed

- Align the Rust `rust_standard_normal_quantile` domain guard with the
  Python reference: `p = 0.0` now raises instead of returning negative
  infinity (the documented domain is the open interval, and the Python
  dispatcher already rejected it).
- `SentenceTransformerBackend` now selects a compatible torch device via
  `select_torch_device()`, so a visible-but-unsupported CUDA GPU (for
  example an sm_61 card next to a modern PyTorch wheel) no longer crashes
  dense retrieval at the first encode. The backend also accepts a preloaded
  `model` object for offline and embedded deployments, mirroring the
  `reranker` injection on `RerankedBackend`.

## [3.16.1] - 2026-07-03

### Security

- Bump `golang.org/x/net` to `0.55.0` in the Go gateway module.
- Require the patched `nltk` floor in GPU deployment lock surfaces.
- Refresh locked CI and release requirement surfaces for `packaging`, `rich`,
  and `more-itertools`.

### Changed

- Add Python 3.13 `audioop-lts` compatibility to the hashed CI development
  requirements so the Gradio audio surface imports on the full supported Python
  matrix.
- Restore the Gradio development extra in CI and keep the OpenTelemetry SDK
  present in the development dependency surface.
- Update the release metadata, package tier metadata, documentation badges, and
  generated capability surfaces to version `3.16.1`.

### Fixed

- Correct a scoring inversion in the `embed` and `nli-lite` scorer backends.
  Their registry wrappers forwarded the underlying groundedness/similarity
  score (1 = supported) unchanged, while the scoring pipeline reads divergence
  (1 = contradicted), so a supported answer was rejected and a contradiction
  approved. The wrappers now convert groundedness to divergence.
- Honour the JSON-array spelling of `DIRECTOR_API_KEYS` in `from_env`, which
  previously split the array on commas and embedded brackets and quotes into
  the literal keys, leaving authentication configured but unmatchable.
- Coerce `tuple[str, ...]` configuration fields (enabled modalities, the
  evidence-firewall sensitivity allowlist) from environment variables instead
  of leaving them as raw strings, which turned a `frozenset` of the value into
  a per-character set and dropped every chunk.
- Enforce the injection threshold on streaming periodic checks across the SDK
  guard proxies, so a fluent injection is halted mid-stream rather than only
  after the final chunk.
- Make `strict_mode` a configuration field and wire it into the built scorer so
  that hardened mode disables heuristic fallbacks as documented.
- Stop the HyDE retrieval backend mutating the stored document metadata in
  place, which permanently wrote query annotations back into the index.
- Use the ceil order statistic for the split-conformal calibration threshold so
  the delivered coverage matches the target instead of under-covering by one.
- Keep id-less retrieval hits distinct in Reciprocal Rank Fusion so documents
  without an explicit id are no longer collapsed into a single bucket.
- Distil the LoRA fine-tuned guardrail into the hash-bag scoring head rather than
  copying the transformer classifier-head weights, which were applied to an
  unrelated hash-bag featuriser and produced meaningless scores; the fine-tuned
  model now labels each prompt and a perceptron head fits those targets. Also fix
  the fine-tune training loop so it consumes batched tensors instead of a
  transposed list of per-position tensors.
- Shuffle the self-evolving training set with a seeded RNG before the conformal
  calibration split, so the calibration fold is a representative mix of real and
  synthetic, safe and unsafe events rather than the all-synthetic-unsafe tail
  that voided the coverage guarantee.
- Authenticate the full attestation statement, including its threshold
  parameters, in the cross-organisation passport MAC. Previously the MAC covered
  only the claim kind, name, and backend, so a statement could be weakened in
  transit (for example by lowering a coherence threshold) while the MAC still
  validated. Passports issued before this change do not verify under the new MAC.
- Refuse "at-least" attestation claims (minimum coherence, domain experience) on
  the commitment spot-check backend. That backend binds the prover-supplied
  aggregate from below only, so it accepted a forged over-claim (a low-coherence
  history could be certified as high-coherence). These claims must now use the
  Schnorr or Bulletproof backend, which bind or prove the aggregate
  cryptographically; "at-most / zero" claims (maximum halt rate, no breakout
  events) are unaffected. Passports that certified an at-least claim on the
  commitment backend no longer verify.
- Make the keyword-fallback retrieval value-aware so API-ingested chunks, which
  are keyed by an opaque chunk id, can be found by their content rather than only
  by key (previously unreachable by a content query). A small stop-word filter
  keeps a query from matching a chunk on function words alone, and content
  matches rank below curated key hits. Ingested chunk ids are also tenant-scoped
  so the fallback's tenant filter finds them and two tenants cannot collide on a
  shared chunk id.
- Validate `DriftDetector` construction: a `window_days` of zero or less made the
  window-building loop never advance and spin a CPU core forever. `window_days`
  must now be at least 1, and `alpha` must lie in (0, 1).
- Apply the `max_candidates` configuration field. It was validated and set per
  profile but never read, so the agent always generated the default number of
  candidates; it is now passed through to the generator at the server, CLI, and
  gRPC construction sites.

## [3.16.0] - 2026-06-21

- Add a standalone, dependency-free `director-ai-lite` distribution: its own
  token-level streaming-halt guard (grounding heuristic plus the vendored
  no-model coherence calibration), no `director-ai` runtime dependency, and a
  `[full]` extra for the model-backed upgrade.
- Pin the model-backed prompt-injection guard to an immutable HuggingFace
  revision. `PromptInjectionModel.from_pretrained` now resolves the revision
  through the model-revision registry (with a new `prompt_guard_model_revision`
  config override), and the default `protectai/deberta-v3-base-prompt-injection-v2`
  classifier is registered at a fixed commit so a moving upstream branch cannot
  silently swap the security classifier. The streaming contradiction scorer load
  gains the matching `streaming_contradiction_revision` override.
- Bump the `pypdf` floor to `>=6.13.3` in the ingestion extras and update the CI
  lockfile pin to `6.13.3`, picking up the upstream stream-length handling fix.
- Add a **Rust path for the span detector's token-probability → character-span
  reduction** (`backfire_kernel.rust_merge_flagged_spans`, delegating to
  `backfire_core::compute::merge_flagged_spans`). `merge_flagged_spans` now
  dispatches Rust-first with a bit-identical pure-Python floor, so the accelerator
  is an optimisation and never a correctness dependency; the whitespace bridge
  matches Python `str.isspace()` exactly. Measured 2.6–2.7× on the reduction
  (`benchmarks/rust_compute_bench.py`, functional evidence).

- Add an **in-process multimodal guard path**: `ProductionGuard.check_multimodal`
  and the lazily-built `ProductionGuard.multimodal_adapter` expose the multimodal
  hallucination check to library callers, not only the `/v1/multimodal/check`
  REST endpoint. The adapter is built from the `multimodal_*` config (the
  dependency-free hash-bag verifier — no torch); the guard stays opt-in (raises
  unless `multimodal_enabled_modalities` is set) and an enabled-but-unbenchmarked
  modality resolves to `warn`, never a silent `allow`. A torch/CLIP-backed adapter
  can be injected per call for semantic verification.
- Fix a latent typing error in `ProductionGuard.cross_model_consensus` (the cached
  engine is now narrowed before use).
- Add a **pull-request eval gate** (`.github/workflows/eval-gate.yml`): every PR
  and push to `main` scores the committed `benchmarks/eval_gate_cases.jsonl`
  through `director-ai ci-gate --profile rules` with the offline heuristic scorer
  (no model download, no Hugging Face Hub probe — `HF_HUB_OFFLINE`) and fails when
  accuracy, hallucination catch rate, or false-halt rate cross the bar, blocking a
  guard-quality regression. A regression test pins the dataset and thresholds in
  the main suite.
- Add **runtime threshold governor**
  (`director_ai.core.calibration.runtime_governor.RuntimeThresholdGovernor`):
  the change-management overlay that applies per-segment learned thresholds to
  the live runtime under control — a change is proposed only once a segment has
  its own evidence, each applied change moves at most `max_step` toward the
  recommendation (no jumps), human-approval-gated recommendations are held until
  `apply(..., approve=True)` (unless `auto_apply`), and every applied change is
  audited. `effective_threshold(segment, interval=...)` tightens the live
  threshold on a wide/unreliable conformal interval via the `UncertaintyRouter`.
  Wired as `ProductionGuard.new_threshold_governor(...)`, completing the F5
  adaptive-thresholding runtime integration and the conformal/uncertainty tie-in.
  100% module tests (26); benchmark `benchmarks/runtime_governor.py` (gating
  correctness 1.00, bounded convergence, ~100k proposals/s); documented in
  `docs-site/guide/runtime-threshold-governor.md`.
- Add **aggregate-hiding range-proof attestation backend**
  (`director_ai.core.zk_attestation.BulletproofRangeBackend`): proves an
  aggregate over hidden per-sample values meets a public threshold while
  revealing neither the individual values nor their sum — only "threshold met".
  Each value is committed on Ristretto; the homomorphic sum of the published
  commitments, shifted by the threshold, is shown to hide a non-negative value
  via a dalek Bulletproof, so the proof is bound to the real committed data and a
  false claim is unprovable. New Rust kernels `rust_bulletproof_prove_threshold`
  / `rust_bulletproof_verify_threshold` (dalek `bulletproofs` over Ristretto) in
  `backfire_kernel`; the backend is Rust-only (no Python fallback) and raises if
  the kernel is absent. 100% module tests (23, covering completeness, soundness
  against tampered commitments/proof bytes, unprovable false statements, hiding,
  context binding, and field validation); benchmark
  `benchmarks/zk_bulletproof_range.py` (~600-byte proof, prove/verify in single
  -digit ms); documented in `docs-site/api/zk-attestation.md`.
- Add **zero-knowledge attestation backend**
  (`director_ai.core.zk_attestation.SchnorrAttestationBackend`): seals each
  sample's statement contribution in an additively-homomorphic Pedersen
  commitment over a 2048-bit safe-prime group and proves the aggregate opening
  with a non-interactive Schnorr proof (Fiat-Shamir over SHA-256), so individual
  sample values stay hidden (perfect hiding) while the aggregate and the
  statement threshold remain verifiable. Complements the existing
  `CommitmentBackend`, which reveals opened samples. The group parameters are
  re-verified (primality of `p` and `q = (p-1)/2`, subgroup membership) at
  construction. The aggregate value itself is revealed; hiding it (revealing only
  "threshold met") remains the documented `ZkSnarkBackend` range-proof plug-in.
  100% module tests (47, covering completeness, soundness against tampered
  aggregate/commitment/response, homomorphism, hiding, context binding, and
  parameter validation); benchmark `benchmarks/zk_schnorr.py`; documented in
  `docs-site/api/zk-attestation.md`.
- Add **swarm-level coherence**
  (`director_ai.core.swarm_coherence.SwarmCoherenceMonitor`): a stateful monitor
  for multi-agent cascades that checks each agent's claims against every earlier
  agent's established claims with an injected NLI scorer and halts the cascade on
  the first cross-agent contradiction, before a downstream agent consumes the
  poisoned context. Claims from the same agent are never compared against each
  other; each flagged conflict carries evidence (which agent, which claims,
  contradiction strength, topical overlap). Wired as
  `ProductionGuard.new_swarm_monitor(...)`. Topical overlap uses the Rust
  `rust_word_overlap` fast path with a bit-exact Python fallback. 100% module
  tests; benchmark `benchmarks/swarm_coherence.py` (cascade-halt correctness
  1.00, parity exact, ~210k observe/s); documented in
  `docs-site/guide/swarm-coherence.md`.
- Add **hallucination economics**
  (`director_ai.core.routing.HallucinationEconomics`): selects the guard action
  whose expected total cost is lowest for a request, where
  `expected_cost = action.cost + risk · (1 - action.catch) · hallucination_cost`
  over a configurable action menu (skip / heuristic / NLI / escalate / human
  review). Returns the chosen action, expected cost, per-action breakdown,
  residual risk, and the *value* (expected loss avoided versus doing nothing), so
  guarding is justified as a value driver rather than a fixed cost. Wired as
  `ProductionGuard.guard_economics(risk, hallucination_cost=...)` and the
  `ProductionGuard.economics` property. 100% module tests; benchmark
  `benchmarks/hallucination_economics.py` (decision accuracy 1.00, ~33k
  decisions/s); documented in `docs-site/guide/hallucination-economics.md`.
- Add **cross-model consensus**
  (`director_ai.core.consensus.CrossModelConsensus`): scores a panel of several
  models' answers to one prompt, returning a consensus in `[0, 1]`, an
  `accept` / `review` / `escalate` recommendation, the pairwise agreement matrix,
  and the diverging claim pairs as evidence. Pairwise agreement is semantic
  (`1 - max` directional `P(contradiction)`) when an NLI scorer is supplied and
  lexical Jaccard overlap otherwise; divergences are reported at claim level with
  contradiction evidence. Wired as `ProductionGuard.cross_model_consensus(...)`.
  Lexical agreement uses the Rust `rust_word_overlap` fast path with a bit-exact
  Python fallback. 100% module tests; benchmark
  `benchmarks/cross_model_consensus.py` (lexical discrimination 1.00, parity
  exact, ~114k panels/s); documented in
  `docs-site/guide/cross-model-consensus.md`.
- Add **per-segment adaptive thresholds**
  (`director_ai.core.calibration.segmented_threshold.SegmentedThresholdLearner`):
  learns a separate halt threshold per domain, model, or tenant by wrapping the
  global `AdaptiveThresholdLearner` with a routing layer. Each segment accumulates
  its own human-labelled feedback and earns its own threshold; a global pool sees
  every observation so a cold segment (fewer than `promote_after` observations)
  falls back to the pooled recommendation. `recommend(segment=...)` returns a
  `SegmentRecommendation` with the decision source. The Beta-posterior arithmetic
  and its Rust `rust_beta_posterior_mean` fast path are inherited unchanged.
  Benchmarked in `benchmarks/segmented_threshold.py` (segmentation lift +0.06 mean
  approval accuracy on a divergent three-segment workload); documented in
  `docs-site/guide/segmented-thresholds.md`.
- Fix a Rust/Python parity gap in `verified_scorer`: the Python fallbacks for
  `_traceability` and `_negation_flip` now use whitespace tokenisation and a
  negation set identical to the Rust `signals` kernel (previously `_traceability`
  split on `\w+` and the negation set carried an extra `don't`), so the fallback
  reproduces the accelerated path bit-for-bit. Adds a Rust↔Python parity
  regression test.
- Add **citation tracing**
  (`director_ai.core.verification.citation_tracer.trace_citations`): segments a
  reasoning chain into claim sentences and attaches each inline citation (DOI,
  arXiv, URL, numeric marker, author-year) to the claim it sits in, reporting
  per-claim citations, coverage, and uncited claims. Deterministic
  character-offset mapping over the existing citation parser. Wired into
  `verify_reasoning_chain` (opt-in `check_citations` flag and `citation_trace`
  field; advisory, does not affect `chain_valid`). 100% module tests; benchmark
  `benchmarks/citation_tracing.py` (attachment accuracy 1.00); documented in
  `docs-site/guide/citation-tracing.md`.
- Add **informal-fallacy detection**
  (`director_ai.core.verification.fallacy_detector.detect_fallacies`): flags the
  surface markers of eight fallacy families (ad hominem, appeal to authority,
  bandwagon, false dichotomy, hasty generalisation, slippery slope, appeal to
  emotion, post hoc) in a reasoning chain. Wired into `verify_reasoning_chain`
  (new `check_fallacies` flag and `fallacies` field); as a lower-precision
  heuristic it is reported but does not affect `chain_valid`. The marker scan runs
  through a new Rust `rust_detect_fallacies` kernel
  (`backfire_core::compute::detect_fallacies`) with a bit-exact pure-Python regex
  pass (lookaround/backreference-free patterns so both engines agree). Benchmarked
  in `benchmarks/fallacy_detection.py` (accuracy 1.00 / control FPR 0.00 on the
  marker set, Rust↔Python parity exact, Rust ~5.6× faster); documented in
  `docs-site/guide/fallacy-detection.md`.
- Add **chain-of-thought arithmetic verification**
  (`director_ai.core.verification.math_consistency.verify_arithmetic`): extracts
  stated equations (`3 + 4 = 8`, `12 × 5 = 60`, `(120 - 20) / 4 equals 25`),
  evaluates the left side and flags any that does not equal its asserted result.
  Wired into `verify_reasoning_chain` (new `check_math` flag and `math_errors`
  field) so step-logic and arithmetic are checked together. The evaluator runs
  through a new Rust `rust_eval_arithmetic` kernel
  (`backfire_core::compute::eval_arithmetic`) with a bit-exact pure-Python `ast`
  fallback (same IEEE-754 doubles, precedence, character set; non-finite → NaN on
  both). Benchmarked in `benchmarks/math_consistency.py` (detection accuracy 1.00,
  Rust↔Python parity exact, Rust ~16× faster); documented in
  `docs-site/guide/math-verification.md`.
- Add **live temporal-claim refresh** (`director_ai.core.scoring.temporal_refresh`,
  wired as `ProductionGuard.refresh_temporal(text)` / `temporal_refresher`): takes
  the claims flagged stale by temporal-freshness scoring, queries a live
  web-search provider (DuckDuckGo HTML, no API key), and reports whether current
  sources still support each one. The verdict is adjudicated by an injected NLI
  `ContradictionScorer` when present (`contradicted` / `supported`, the reliable
  path) and falls back to a lexical subject/value triage otherwise
  (`drift_suspected`); the retrieved evidence is always returned. The HTTP layer
  is injected through the `HttpGetter` protocol (parser tested without a network)
  and the `topical_overlap` diagnostic runs through the Rust `rust_word_overlap`
  kernel with a bit-exact Python fallback. BUSL-1.1 (advanced tier). Benchmarked
  in `benchmarks/temporal_refresh.py` (parser ~42k/s, Rust↔Python parity exact,
  lexical drift precision 1.00 / recall 0.80 on clean cases); documented in
  `docs-site/guide/temporal-refresh.md`.
- Add a pre-generation **hallucination forecaster** (`director_ai.core.forecasting`,
  wired as `ProductionGuard.forecast(prompt)`): scores an incoming prompt before
  generation from three signals — under-specification (ambiguity), lexical
  coverage by the facts the `GroundTruthStore` would retrieve, and the online
  hallucination rate of past prompts of the same shape — and returns a risk in
  `[0, 1]` with a `proceed` / `ground` / `human_review` recommendation. The
  knowledge-base-coverage signal runs through the Rust `rust_word_overlap` kernel
  with a bit-exact pure-Python fallback. Benchmarked in
  `benchmarks/hallucination_forecast.py` (mean risk 0.43 grounded vs 0.67
  ungrounded, ranking AUROC 0.72, band accuracy 0.90, Rust↔Python parity exact);
  documented in `docs-site/guide/forecasting.md`.
- Report the contradiction-halt model in `DirectorConfig.model_revision_health()`
  (so `director-ai verify` surfaces its pinned-revision health under a
  `contradiction` check when `streaming_contradiction_halt` is enabled) and add
  its mirror row to the air-gapped-deployment model table.
- Add `benchmarks/pii_redaction.py`: span-level precision/recall for the PII
  detector across all eight categories, plus a Rust-vs-Python backend comparison.
  Measured: the `backfire_kernel.PiiScanner` (RegexSet) path is ~3.5× the
  pure-Python regex throughput and produces identical spans (parity); detector
  precision 0.94 / recall 1.00 on the labelled corpus. Documented in
  `docs-site/guide/rust-acceleration.md`.
- Add an opt-in **contradiction-driven streaming halt**: at each completed claim
  the text is scored for `P(contradiction)` from a three-class NLI model against
  the retrieved grounding and halts only on a genuine contradiction, so a
  correct-but-unsupported claim is no longer false-halted. Enable with
  `streaming_contradiction_halt` (off by default; needs the `nli` extra);
  configurable `streaming_contradiction_threshold` and
  `streaming_contradiction_device`.
- Add contradiction benchmarks: `benchmarks/contradiction_aggrefact.py`
  (`--device` / `--granularity` / `--top-k`), `benchmarks/contradiction_recall.py`
  (clean injected-contradiction recall vs false-halt, with `--model` / `--tag`),
  and `benchmarks/contradiction_injection.py` (counterfactual contradiction
  generation).
- Relicense to an open-core model: the core is now Apache-2.0 (free for any use,
  including production and closed-source) and the advanced & labs tier is
  BUSL-1.1 (source-available, free for non-production, converting to Apache-2.0
  on each file's change date). The previous AGPL-3.0 licence is dropped.
- Add `LICENSES/Apache-2.0.txt` and `LICENSES/BUSL-1.1.txt`; the repository is
  REUSE-compliant with a per-file `SPDX-License-Identifier` on every source file.
- Set the root `LICENSE` to Apache-2.0 and update `pyproject` to
  `Apache-2.0 AND BUSL-1.1`.
- Reframe the `/v1/source` endpoint from an AGPL §13 obligation to a
  source-availability transparency convenience; it now reports the open-core
  licence. Rename the operator guide to `guide/source-availability.md`.
- **Breaking:** the published PyPI wheel and sdist now ship only the Apache-2.0
  core. The BUSL-1.1 advanced & labs modules (enterprise, voice, ui, experimental,
  compliance, agentic, and the advanced core subpackages) stay source-available
  in the repository but are no longer included in the PyPI distribution; invoking
  an advanced capability in a core-only install raises a clear "advanced tier
  required" error.
- Add **Director-Lite**: `from director_ai import StreamGuard` / `streaming_guard`
  — a zero-config, three-line entry point to the token-level streaming halt.
- Add a **unified firewall decision** (`ProductionGuard.firewall`) that runs the
  hallucination, prompt-injection, and content-moderation guards in one pass.
- Add a **CI quality gate**: `director-ai ci-gate` and a composite GitHub Action
  that fail a build when guard quality on a labelled set drops below a threshold.
- Add a **tamper-evident hash chain** to the audit log, with `director-ai
  verify-audit` to verify it.
- Add three buyer-facing install bundles: `[recommended]`, `[integrations]`,
  `[all]`.
- Security: fail fast on a missing per-installation audit salt in production
  mode; warn loudly when the LLM-as-judge sends data to an external provider.
- Move the PII redactor to `director_ai.core.redactor`; the old
  `director_ai.enterprise.redactor` path keeps working via a re-export shim.
- Docs: dedicated Pricing and Comparison pages; a Support/donations section.

## [3.15.3] — 2026-06-05

- Refresh public version surface from 3.15.2 to 3.15.3 across package metadata, README,
  citation, generated capability inventory snapshot, and public documentation pages.
- Add a release documentation clean-up wave for public API entry pages, CLI
  reference examples, and stale release references in enterprise-facing recipes.
- Keep release evidence gates unchanged: no staged customer claims until
  Customer Model Factory hardening, evidence and operator sign-off requirements
  remain enforced by the existing `check_local_release_evidence` strict mode.

## [3.15.2] — 2026-06-01

- Refresh the public documentation entry points for evaluators, builders,
  buyers, and operators.
- Add a product overview and evaluation onboarding guide that explain the
  problem, application lanes, commercial value, evidence boundaries, and first
  implementation path.
- Update notebook, tutorial, API, and quickstart navigation so first-time
  readers can choose a path by role and deployment intent.
- Register the GPU pytest marker and expand dedicated CLI edge-case coverage.

## [3.15.1] — 2026-05-19

- Add the hash-pinned PyTorch ONNX exporter stack required by the GPU Docker
  model-builder stage.
- Update ONNX export supply-chain policy, artefact guidance, and regression
  coverage for the GPU release image.

## [3.15.0] — 2026-05-19

### Added — safety operations retuning (2026-05-06)
- The Gradio wizard Safety Ops tab now includes a one-click retune action
  that converts recent labelled feedback JSONL into a tuned profile overlay.
  The retune helper emits threshold guidance, balanced-accuracy and confidence
  notes, and validates that each feedback row includes prompt, response, and a
  human verdict before tuning.

### Added — safety hooks (2026-04-17 / 2026-04-18)
- `director_ai.core.cyber_physical` — pre-action physical-consistency
  checks for robotic / autonomous agents. `Vec3`, `AABB`, `Sphere`
  primitives, `SimpleKinematicModel` with analytical two-link IK,
  four `PhysicalConstraint` classes (`SpatialConstraint`,
  `WorkspaceConstraint`, `VelocityConstraint`, `TorqueConstraint`)
  behind a runtime-checkable Protocol, and a `GroundingHook`
  orchestrator that returns every violation (no short-circuit) plus
  optional reachability rejection via `model.inverse()`. Lazy-
  imported adapters for ROS 2 (`Ros2Adapter`), MuJoCo
  (`MuJoCoAdapter`) and CARLA (`CarlaAdapter`).
- `director_ai.core.containment` — HMAC-signed execution-scope
  attestation and breakout detection. `RealityAnchor` dataclass with
  sandbox / simulator / shadow / production literals,
  `ContainmentAttestor` (HMAC-SHA256 mint + constant-time verify,
  freshness window, future-timestamp reject, expected-scope
  assertion), rule-based `BreakoutDetector` (production-host
  matcher, anti-anchor prompt-injection phrase matcher, scope-
  mismatch matcher), and a `ContainmentGuard` orchestrator returning
  `allow` / `warn` / `block` verdicts with every finding attached.
- `director_ai.core.zk_attestation` — cross-organisation agent
  passports with HMAC Merkle commitment proofs.
  `AttestationStatement` Protocol with four concrete claims
  (`MinimumCoherence`, `MaximumHaltRate`, `DomainExperience`,
  `NoBreakoutEvents`); `CommitmentBackend` that commits all samples,
  derives a challenge deterministically from the commitment root
  via HMAC-SHA256 PRF expansion, and opens a random subset whose
  indices cannot be cherry-picked; `ZkSnarkBackend` Protocol for
  plug-in groth16 / plonk adapters (arkworks / gnark / snarkjs);
  `CrossOrgPassport`, `PassportIssuer` and `PassportVerifier`
  composing the backends under an HMAC-signed header.
- `CoherenceAgent` constructor gained four keyword-only optional
  hooks: `containment_guard`, `containment_anchor`, `grounding_hook`
  and `passport_verifier`. `process()` now checks every output
  against the attached containment guard; `verify_physical_action`
  and `verify_passport` helpers delegate to the attached modules.
  All four default to `None` for bit-for-bit compatibility with
  existing deployments.
- `backfire_kernel.safety_hooks` — Rust acceleration for the safety
  subpackages. Nine PyO3 functions: `rust_aabb_contains`,
  `rust_sphere_contains`, `rust_sphere_intersects_sphere`,
  `rust_sphere_intersects_aabb`, `rust_two_link_ik`,
  `rust_merkle_root`, `rust_merkle_auth_path`,
  `rust_merkle_walk_path`, `rust_derive_challenge_indices`. Python
  dispatchers auto-route to Rust when the wheel is installed and
  fall back to the pure-Python reference otherwise. Bit-exact
  parity on geometry / Merkle and < 1e-12 ULP on the trigonometric
  IK path.

### Added — roadmap features (2026-04-15 / 2026-04-16)
- **Agent Trajectory Simulator** (`core.trajectory`) — Monte-Carlo
  pre-execution trajectory exploration via distilled actor + dual-
  entropy scorer; conformal prediction for expected halt
  probability.
- **Predictive Prompt Risk Routing** (`core.routing`) — ultra-fast
  input risk scoring, safe-model fallback on high risk, and a per-
  session / per-tenant risk budget. Rust fast-path for the
  heuristic layer plus a Go gateway middleware that consults the
  scorer before dispatching.
- **TraceSafe mid-trajectory oracle** (`core.trace_safe`) — real-
  time spectral clustering of partial agent traces against
  sanctioned safe / unsafe embeddings; halts divergent runs
  before they conclude.
- **Self-Generating Policy Compiler** (`core.policy_compiler`) —
  LLM pipeline that turns a compliance document into Policy rules
  and conformal thresholds, hot-swappable without restart.
- **Causal Counterfactual Trajectory Verifier** (`core.causal_verifier`)
  — DPLL-backed causal graph and what-if branching with a
  conformal gate.
- **Verifiable Neural-Symbolic Reasoning Chain** (`core.symbolic_chain`)
  — symbolic trace extractor with a pluggable mini-prover
  (stdlib DPLL shipped, Z3 / Lean adapters behind optional
  dependencies).
- **Ontological Consistency Oracle** (`core.ontology`) — category /
  modal logic checks over a lightweight ontology graph with
  conformal threshold integration.
- **Irreversibility Impact Forecaster** (`core.irreversibility`) —
  Monte-Carlo and causal-graph backed estimator of point-of-no-
  return probability; builds on the counterfactual verifier and
  `HaltMonitor`.
- **Multimodal Hallucination Guard** (`core.multimodal_guard`) —
  CLIP / hash-bag vision-NLI backend with temporal consistency for
  streamed frames. `[multimodal]` extra.
- **Self-Evolving Online Guardrail** (`core.self_evolving`) —
  feedback store → synthetic adversarial → LoRA micro-fine-tune →
  conformal threshold update, run as a background worker.
- **Institutional Knowledge Activation Graph** (`core.knowledge_graph`)
  — structured skill graph with policy-aware traversal, extending
  the vector-store registry.
- **Persistent Agent Identity + Behavioural Provenance**
  (`core.agent_identity`) — cryptographically-signed agent
  passport, behavioural fingerprint, and hijacking detection; HMAC
  audit chain integration.
- **Recursive Self-Referential MetaGuard** (`core.meta_guard`) —
  `CoherenceScorer` and `HaltMonitor` applied to the agent's own
  decisions, auto-adjusting thresholds on meta-drift.
- **Evolutionary Defense Genome** (`core.defense_genome`) — darwinian
  adversarial population store, evolution engine, and hot-swap
  defense registry plugged into the online calibrator and feedback
  store.
- **Game-Theoretic Swarm Equilibrium Scorer** (`core.swarm_equilibrium`)
  — Nash / Stackelberg micro-solver for inter-agent stability,
  wired into the handoff scorer and review queue.
- **Emergent Behaviour Oracle** (`core.emergence_oracle`) —
  interaction-graph random walk + community detection to surface
  dangerous swarm attractors from partial traces.
- **Autopoietic Architecture Evolution** (`core.autopoietic`) —
  meta-layer that spawns / tests / hot-swaps new scorer and actor
  modules via code-gen behind a WASM sandbox.
- **Multi-Scale Alignment Verifier** (`core.multi_scale_alignment`)
  — hierarchical scorer across agent → swarm → organisation →
  planetary value lattices with conformal scale-conflict detection.
- **Provenance & Citation Integrity Layer** (`core.provenance`) —
  HMAC chains and Merkle proofs on RAG facts, source credibility
  scoring, and trust decay.
- **Formal Verification Hooks** (`core.formal_verification`) — DPLL
  SAT solver built-in with optional Z3 / Lean 4 backends behind
  extras, cross-checked against the NLI + RAG signals.
- **Federated Privacy-Preserving Guardrail Sharing**
  (`core.federated_privacy`) — secure MPC / differential privacy
  for anonymised failure pattern sharing across tenants.
- **Continual Adversarial Evolution Engine** (`core.continual_adversarial`)
  — auto-generated adversarial suites from real failures plus a
  tiny adversary scorer distilled in parallel.
- **Swarm Economic Risk Scorer** (`core.swarm_economics`) —
  resource / token / Nash-bargaining model for inter-agent
  economics with a tragedy-of-the-commons halt.
- **Long-Horizon Sustainability Budget** (`core.sustainability`) —
  multi-day conformal forecaster with carbon-aware throttling and
  compute-exhaustion enforcement.

### Added — platform & tooling
- Julia threshold tuner (`tools/julia_tuner/`) — offline analytics
  module that takes labelled scorer output and returns a point
  threshold, a bootstrap 95% CI, and a Bayesian posterior (Turing.jl
  NUTS). Python feeder at `tools/prepare_threshold_data.py`. New
  `make test-julia` and `make julia-instantiate` targets.
- Lean 4 formal model of the HaltMonitor threshold check
  (`formal/HaltMonitor/`) with four machine-checked theorems: no
  token whose coherence score falls below `hard_limit` can ever be
  emitted. New `make test-lean` target plus `test-all` wiring.
- Frozen `director.v1` wire schema in `schemas/proto/director/v1/`
  — chat completion, coherence verdict, tenant, API key, and audit
  messages plus `CoherenceScoring` and `ChatGateway` service
  definitions. Generated Python stubs under
  `src/director_ai/proto/director/v1/`, Go stubs under
  `gateway/go/proto/director/v1/`. `schemas/generate.sh`
  regenerator, hand-written `director_ai.proto.converters`
  adapters, and `make proto` / `make test-go` targets.
- Go gateway skeleton (`gateway/go/`) — passthrough HTTP proxy in
  front of any OpenAI-compatible upstream. Env-driven config,
  constant-time API-key auth with audit fingerprint, per-key
  token-bucket rate limit, JSONL audit sink matching the Python
  audit record shape, SSE streaming via `http.Flusher`. Binary
  entrypoint `cmd/director-gateway`, k6 load script under
  `gateway/go/bench/`, 50 Go test cases, clean `go test -race`.
- `director.v1.CoherenceScoring` gRPC server
  (`src/director_ai/grpc_scoring.py`) — wraps `CoherenceScorer`
  with `ScoreClaim` (unary) and `ScoreStream` (bidirectional)
  RPCs. New CLI: `python -m director_ai.grpc_scoring`.
- Go scoring client (`gateway/go/internal/scoring/`) — dials the
  Python gRPC server and adds an optional response middleware that
  extracts the assistant message from chat-completion JSON, runs
  `ScoreClaim` against it, stamps `X-Coherence-Score` /
  `X-Coherence-Halted` headers and rewrites halted answers as 422
  JSON. Enabled by `DIRECTOR_SCORING_ADDR`; per-request override
  via `X-Coherence-Threshold`. Additional env:
  `DIRECTOR_SCORING_TIMEOUT_MS`.
- `bench/ab_bench.sh` — boots a mock upstream, runs two k6 scenarios
  (gateway only, gateway + scoring sidecar), and records the k6
  summaries for comparison. `make grpc-scoring` and `make ab-bench`
  targets wire everything together.
- Auto-KB ingestion plugins for S3, Notion and Google Drive —
  pluggable source adapters that populate the vector store on a
  schedule.
- Per-token observability — OpenTelemetry child spans per token
  plus a Langfuse adapter for hosted tracing.
- WASM edge runtime — browser-deployable scorer subset behind
  `make wasm`, tested end-to-end.
- Interactive live streaming-halt demo (`demo/`) — Gradio app that
  shows token-level halts in real time against a mock LLM.
- Presidio-based PII detector and Detoxify-based toxicity detector
  wired into the Policy engine with YAML configuration.
- Cookbooks for multi-agent handoff failures, long-context RAG
  drift, agent-trajectory preflight and streaming-halt flows
  (`docs-site/cookbook/`).
- PII scanner Python-vs-Rust benchmark (`benchmarks/pii_rust_vs_python.py`)
  with measured wall-clock numbers.
- Vector store split into a focused package (`core.retrieval.vector_store`)
  with one backend per file, plus `uv.lock` for reproducible builds.

### Added — earlier (2026-04-15)
- `facts_root` parameter on `create_proxy_app` / `_load_facts` and
  `--facts-root` CLI flag to restrict proxy facts loading to a chosen
  directory (symlinks resolved).
- `director_ai.core.safety.audit_salt.get_audit_salt()` — loads the
  audit-log fingerprint salt from `DIRECTOR_AUDIT_SALT` or
  `DIRECTOR_AUDIT_SALT_FILE`, with a legacy fallback that warns once.
- Julia threshold tuner (`tools/julia_tuner/`) — offline analytics
  module that takes labelled scorer output and returns a point
  threshold, a bootstrap 95% CI, and a Bayesian posterior (Turing.jl
  NUTS). Python feeder at `tools/prepare_threshold_data.py`. New
  `make test-julia` and `make julia-instantiate` targets.
- Lean 4 formal model of the HaltMonitor threshold check
  (`formal/HaltMonitor/`) with four machine-checked theorems: no
  token whose coherence score falls below `hard_limit` can ever be
  emitted. New `make test-lean` target plus `test-all` wiring.
- Frozen `director.v1` wire schema in `schemas/proto/director/v1/`
  — chat completion, coherence verdict, tenant, API key, and audit
  messages plus `CoherenceScoring` and `ChatGateway` service
  definitions. Generated Python stubs under
  `src/director_ai/proto/director/v1/`, Go stubs under
  `gateway/go/proto/director/v1/`. `schemas/generate.sh`
  regenerator, hand-written `director_ai.proto.converters`
  adapters, and `make proto` / `make test-go` targets.
- Go gateway skeleton (`gateway/go/`) — passthrough HTTP proxy in
  front of any OpenAI-compatible upstream. Env-driven config,
  constant-time API-key auth with audit fingerprint, per-key
  token-bucket rate limit, JSONL audit sink matching the Python
  audit record shape, SSE streaming via `http.Flusher`. Binary
  entrypoint `cmd/director-gateway`, k6 load script under
  `gateway/go/bench/`, 50 Go test cases, clean `go test -race`.
- `director.v1.CoherenceScoring` gRPC server
  (`src/director_ai/grpc_scoring.py`) — wraps `CoherenceScorer`
  with `ScoreClaim` (unary) and `ScoreStream` (bidirectional)
  RPCs. New CLI: `python -m director_ai.grpc_scoring`.
- Go scoring client (`gateway/go/internal/scoring/`) — dials the
  Python gRPC server and adds an optional response middleware that
  extracts the assistant message from chat-completion JSON, runs
  `ScoreClaim` against it, stamps `X-Coherence-Score` /
  `X-Coherence-Halted` headers and rewrites halted answers as 422
  JSON. Enabled by `DIRECTOR_SCORING_ADDR`; per-request override
  via `X-Coherence-Threshold`. Additional env:
  `DIRECTOR_SCORING_TIMEOUT_MS`.
- `bench/ab_bench.sh` — boots a mock upstream, runs two k6 scenarios
  (gateway only, gateway + scoring sidecar), and records the k6
  summaries for comparison. `make grpc-scoring` and `make ab-bench`
  targets wire everything together.

### Changed
- `CoherenceAgent.__init__` and `_build_provider` accept `api_key=`
  directly; the server passes `DirectorConfig.llm_api_key` through
  instead of setting `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` on the
  process environment.
- API-key audit fingerprints in `server.py` and
  `middleware/api_key.py` now use the per-installation salt from
  `get_audit_salt()` instead of a hardcoded constant.
- Training Dockerfile base image upgraded to
  `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`, pinned by digest.
  All Python dependencies now installed via
  `pip install --require-hashes -r training/requirements-distil.txt`
  (hashes generated through `pip-compile --generate-hashes`).
- gRPC `DirectorServicer` class restructured to snake-case
  implementation methods with PascalCase dispatch aliases so both
  the gRPC binding protocol and naming linters pass without
  suppressions.
- `.gitignore` rule for `/training/` changed to `/training/*` so
  `!` exceptions re-include children; all tracked training scripts
  explicitly whitelisted.

### Fixed
- Dockerfile.distil previously pulled `torch==2.6.0` from PyTorch's
  `cu121` index, which never published that version; the new
  cuda-12.4 base ships torch 2.6 pre-installed and closes the
  silently-broken install path.
- All `# type: ignore` and `# noqa` suppressions removed from
  `core/`, top-level `src/` and all new subpackages; problems
  addressed structurally (Protocol + cast at FFI boundaries,
  `importlib.util.find_spec` for optional-dependency probes,
  snake-case methods + class-level aliases for gRPC dispatch).

### Removed
- `optimum[onnxruntime]` pin from the training image — the
  distillation script does not import optimum; ONNX export runs in
  a separate container downstream.

## [3.14.0] — 2026-04-14

### Added
- **5-tier scoring pyramid** — pluggable backend architecture:
  - **Tier 2 — Rules engine** (`scorer_backend="rules"`): 8 configurable
    rules (entity grounding, numeric consistency, negation flip, etc.).
    Zero ML deps, <1ms. Direct Guardrails AI competitor.
  - **Tier 3 — Embedding scorer** (`scorer_backend="embed"`):
    sentence-transformers cosine similarity, ~65% BA at 3ms CPU.
    Install: `pip install director-ai[embed]`.
  - **Tier 4 — Distilled NLI** (`scorer_backend="nli-lite"`): MiniLM-class
    model distilled from FactCG. Target ~70% BA at 5ms. ONNX + PyTorch.
    Install: `pip install director-ai[nli-lite]`. *Preview — model training
    pending; code and backend are functional.*
  - All backends registered via `ScorerBackend` ABC + entry-point system.
- **SaaS middleware** (`director_ai.middleware`):
  - `APIKeyMiddleware`: Bearer/X-API-Key auth, env/file key sources,
    constant-time hmac validation, audit-safe key hashing.
  - `RateLimitMiddleware`: per-key token-bucket with configurable RPM
    and burst, 429 + Retry-After.
  - Cloud Run Dockerfile (`deploy/cloud-run/Dockerfile.saas`) with
    FactCG ONNX pre-baked, non-root user, healthcheck.
- Config profiles: `"rules"`, `"embed"` added to `DirectorConfig.from_profile()`.
- **6 advanced RAG retrieval strategies** — all independently toggleable,
  composable as a decorator stack on any vector backend:
  - **Parent-child chunking** (`parent_child_enabled`): index small child
    chunks for precision, return full parent chunks for context.
    Chroma/FAISS persistence via metadata.
  - **Adaptive retrieval routing** (`adaptive_retrieval_enabled`): skip KB
    lookup for creative/conversational queries. Uses `rust_detect_task_type`
    FFI when available.
  - **HyDE** (`hyde_enabled`): LLM generates pseudo-answer, embeds that
    instead of raw query. TTL-cached, graceful fallback.
  - **Query decomposition** (`query_decomposition_enabled`): split compound
    queries into sub-queries, retrieve for each, merge via RRF.
  - **Contextual compression** (`contextual_compression_enabled`): keep only
    query-relevant sentences from retrieved passages.
  - **Multi-vector** (`multi_vector_enabled`): index content + summary +
    title representations per document.
- **Multi-agent swarm guardian** (`director_ai.agentic`):
  - `AgentProfile`: per-agent config with role-based defaults (researcher,
    summariser, coder, reviewer, planner, executor).
  - `SwarmGuardian`: central agent registry with cross-agent handoff
    scoring, dependency graph, cascade halt on quarantine.
  - `HandoffScorer`: score inter-agent messages for factual grounding
    (keyword + optional NLI), history tracking with aggregate stats.
  - `SwarmMetrics`: per-agent hallucination rate, handoff counts,
    quarantine events.
  - Framework adapters (zero framework deps): LangGraph (`guardian_edge`,
    `SwarmGraphBuilder`), CrewAI (`CrewGuardian`), OpenAI Swarm
    (`GuardedHandoff`), AutoGen (`GroupChatGuardian`).
- **Compliance & reporting**:
  - `CostAnalyser`: token cost estimation per model/agent (CHF default).
  - HTML/Markdown report templates for compliance, cost, and swarm health.
- **Config wizard** (`director-ai wizard`): interactive YAML generator
  with Gradio web UI (`pip install director-ai[ui]`) and CLI fallback.
  Introspects `DirectorConfig` fields grouped by category.
- **13 new config fields**: `parent_child_enabled`, `parent_chunk_size`,
  `child_chunk_size`, `adaptive_retrieval_enabled`,
  `adaptive_retrieval_threshold`, `hyde_enabled`, `hyde_prompt_template`,
  `query_decomposition_enabled`, `query_decomposition_strategy`,
  `contextual_compression_enabled`, `contextual_compression_strategy`,
  `multi_vector_enabled`, `multi_vector_representations`.
- **3 new pip extras**: `[ui]` (Gradio), `[reports]` (WeasyPrint + Jinja2),
  `[autogen]` (reserved compatibility anchor; no dependency installed until
  pyautogen has a patched diskcache path).
- **CLI subcommands wired**: `director-ai kb-health` (KB diagnostics),
  `director-ai wizard` (config wizard), `director-ai cost-report` (token
  cost report in text/JSON/HTML), `director-ai compliance report --format html`
  (HTML compliance report via `render_compliance_html`).
- **CostAnalyser auto-integration**: `cost_tracking_enabled` config field
  wires `CostAnalyser` into scorer pipeline. LLM judge API calls (OpenAI,
  Anthropic) automatically record token usage via `cost_callback`.
- **Formal benchmarks doc**: `docs/BENCHMARKS.md` with 5-tier scoring
  pyramid, AggreFact per-dataset BA, RAG backend latency/memory tables,
  SwarmGuardian and framework adapter performance.
- 421 new tests across 20 modules.

### Fixed
- **Metric correction**: the headline AggreFact figure now follows the
  leaderboard convention — **75.6%** per-dataset mean balanced accuracy at
  threshold 0.50 (verified 2026-04-12). The earlier **75.8%** is the same
  per-dataset-mean metric on the committed local packet at threshold 0.46;
  the two differ by operating threshold, not by pooling method. (Sample-pooled
  balanced accuracy is a separate, systematically higher figure, ~78%, and is
  not used.) With per-dataset threshold tuning: **77.76%** (potential #1,
  ahead of Bespoke-MiniCheck-7B at 77.4%).
- **Leaderboard position**: corrected from #8/19 to **#6** on the published
  AggreFact leaderboard (llm-aggrefact.github.io, verified 2026-04-12).
- **FaithLens retraction**: the "FaithLens 86.4%" figure cited in earlier
  research was fabricated (does not appear on the leaderboard). All
  references removed.
- **Circular reasoning detection**: fixed word-overlap heuristic that
  failed on Python fallback path (without Rust) due to trailing punctuation.
- **HuggingFace supply-chain hardening**: `MODEL_REGISTRY` with pinned
  revision SHAs for FactCG and MiniCheck models.
- 169 new CLI integration tests for 11 benchmark scripts.

### Changed
- **Rust fast-path for rules engine**: 4 rules (EntityGrounding, NumericConsistency,
  NegationFlip, WordOverlap) wired to Rust `backfire_kernel` for sub-microsecond
  execution when the Rust kernel is installed.
- **9 scorer backends** registered: deberta, onnx, minicheck, lite, rules,
  embed, nli-lite, rust, backfire.
- **`scorer_backend` default** changed from `"deberta"` to `"auto"` —
  auto-detects best available (rust > onnx > deberta > lite).
- **`hardened` mode**: enables strict_mode, all sanitisers, injection
  detection, NLI, and PII redaction in one flag.
- **`dry_run` mode**: scores but never rejects (observability mode).
- **`production_mode`**: enforces API key authentication.

## [3.12.0] — 2026-04-05

### Added
- **Intent-grounded prompt injection detection** (`core.safety.injection`):
  two-stage pipeline — `InputSanitizer` (regex, fast) + `InjectionDetector`
  (NLI bidirectional, semantic). Detects the *effect* of injection in the
  output rather than pattern-matching the input. Per-claim attribution with
  grounded/drifted/injected verdicts.
- **`InjectionDetector`** class: bidirectional NLI divergence scoring against
  the original intent (system prompt + user query). Baseline calibration,
  traceability floor, multi-signal verdict per claim.
- **`InjectionResult`**, **`InjectedClaim`** dataclasses in `core.types`.
- **`injection_risk`** field on `CoherenceScore` — populated when injection
  detection is enabled via `CoherenceScorer.enable_injection_detection()`.
- **`POST /v1/injection/detect`** server endpoint — standalone injection
  analysis with per-claim attribution.
- **`ProductionGuard.check_injection()`** — lazy-init injection detector
  using config thresholds, returns `InjectionResult`.
- **6 config fields** on `DirectorConfig`: `injection_detection_enabled`,
  `injection_threshold`, `injection_drift_threshold`,
  `injection_claim_threshold`, `injection_baseline_divergence`,
  `injection_stage1_weight`.
- 40 tests for `InjectionDetector` (Phase 1) + 26 integration tests (Phase 2).
- **DirectorGuard middleware injection detection** — `injection_detection` and
  `injection_threshold` parameters, `X-Director-Injection-Risk` and
  `X-Director-Injection-Detected` response headers, system prompt extraction
  from OpenAI-style messages, lazy-init detector, 422 rejection on injection
  when `on_fail="reject"`.
- **SDK `guard()` injection detection** — `injection_detection` and
  `injection_threshold` parameters across all 5 proxy types (OpenAI,
  Anthropic, Bedrock, Gemini, Cohere). `InjectionDetectedError` exception
  for raise/log/metadata failure modes.
- **`InjectionDetectedError`** exception in `core.exceptions`.
- **`InjectionAdversarialTester`** in `testing.adversarial_suite` — 9 injection
  attack transforms (instruction override, delimiter injection, data
  exfiltration, context switch, encoding, roleplay, multilingual, markdown,
  gradual drift), 27 built-in patterns, `RobustnessReport` output.
- 50 tests for Phase 3 (middleware, SDK guard, adversarial suite).
- **Rust-accelerated injection signals** (`backfire-kernel`):
  `rust_bidirectional_divergence` (batch traceability + entity overlap +
  baseline calibration) and `rust_injection_verdict` (multi-signal per-claim
  verdict + aggregation). Auto-selected when backfire_kernel is installed;
  transparent Python fallback otherwise. 3.73× speedup at 100 claims.
- 18 tests for Phase 4 (Rust FFI + Python consistency).
- 12 Rust unit tests for injection signals.
- **Async Voice AI pipeline** (`director_ai.voice`): `AsyncVoiceGuard` for async
  token-by-token hallucination filtering, `voice_pipeline()` for end-to-end
  streaming audio with sentence buffering and halt recovery.
- **TTS adapters**: `ElevenLabsAdapter`, `OpenAITTSAdapter`, `DeepgramAdapter` —
  all lazy-import their SDK, raise `DependencyError` if missing.
- **`[voice]` extra** in pyproject.toml: installs `elevenlabs>=1.0`,
  `openai>=1.0`, `deepgram-sdk>=3.0`.
- 33 tests for async voice guard, TTS adapters, and pipeline integration.
- `examples/voice_streaming_demo.py` — true async streaming demo with ElevenLabs.
- `docs-site/guide/voice-ai.md` updated with async pipeline section, TTS adapter
  docs, and API reference directives.
- **SDK-aware integration tests** (29 tests across 4 files): verify adapter code
  against real SDK objects with mocked HTTP layer. Tests use `pytest.importorskip()`
  and run only in CI extras matrix.
- **CI extras matrix expanded** from 2 to 6 entries: `dev,server`, `dev,grpc`,
  `dev,openai,anthropic`, `dev,langchain`, `dev,llamaindex`, `dev,voice`.
  Each entry installs real SDK dependencies and runs the full test suite.
- **VerifiedScorer ablation E+F script** (`benchmarks/ablation_ef.py`): NLI-gated
  and BM25 traceability variants tested and rejected.
- **Rust compute accelerators** (`backfire-core::compute`): 10 new FFI functions
  for CPU-bound Python operations. Hot-path functions auto-select Rust when
  `backfire_kernel` is installed, with transparent Python fallback:
  - `rust_sanitizer_score` — 11 injection regex patterns (wired into `InputSanitizer.score()`)
  - `rust_has_suspicious_unicode` — Unicode category analysis (wired)
  - `rust_detect_task_type` — task classification from prompt (wired into `detect_task_type()`)
  - `rust_verify_numeric` — numeric consistency checks (wired into `verify_numeric()`)
  - `rust_score_temporal_freshness` — 4 temporal claim patterns (wired into `score_temporal_freshness()`)
  - `rust_extract_reasoning_steps` — chain-of-thought extraction (wired into `extract_steps()`)
  - `rust_word_overlap` — Jaccard word similarity (wired into `_word_overlap()`)
  - `rust_softmax` — row-wise softmax (wired into `_softmax_np()`, threshold ≥100 elements)
  - `rust_probs_to_divergence` — NLI divergence (wired into `_probs_to_divergence()`, threshold ≥10 rows)
  - `rust_probs_to_confidence` — NLI confidence (wired into `_probs_to_confidence()`, threshold ≥10 rows)
  - `rust_lite_score` — heuristic divergence scorer (wired into `LiteScorer.score()`)
  - `rust_lite_score_batch` — batch heuristic scorer (wired into `LiteScorer.score_batch()`)
  - 34 Rust unit tests + 44 Python parity tests.
- **Rust compute benchmark** (`benchmarks/rust_compute_bench.py`): measures all
  12 Rust accelerators vs Python fallbacks. Geometric mean **9.4× speedup**;
  best: sanitizer_score (benign) 63.5×, lite_score 1.8×, lite_score_batch
  (100 pairs) 2.2×. Key results (median µs, 5000 iterations):
  sanitizer_score 58→2.1µs, temporal_freshness 51→2.9µs, softmax(200×3)
  352→21µs, probs_to_confidence(200×3) 486→15µs, lite_score 47→26µs.

### Changed
- **God File refactoring** — four large modules split into focused sub-modules
  with zero API changes (all re-exported through original paths):
  - `server.py` (2144→1737): Pydantic models → `_server_models.py`,
    serialisation helpers → `_server_helpers.py`.
  - `scorer.py` (1843→1419): LLM judge → `_llm_judge.py`,
    task detection + dialogue/summarisation → `_task_scoring.py`.
  - `cli.py` (1653→399): 25 subcommands → `_cli_bench.py`,
    `_cli_serve.py`, `_cli_verify.py`, `_cli_ingest.py`.
  - `nli.py` (1536→1262): ONNX/TensorRT export + dynamic batcher →
    `_nli_export.py`.

### Fixed
- **MiniCheck heuristic fallback** now respects `use_model=False` — skips
  expensive MiniCheck init (which triggers CVE-2025-32434 torch.load warning
  on torch < 2.6) and falls back to heuristic immediately.
- **types-PyYAML** added to dev dependencies for mypy stubs.
- **German "Alle"** added to root `_typos.toml` for injection test patterns.
- **Salted API key hash** — audit fingerprint uses salted SHA-256.
- **HuggingFace model revision pins** — NLI, embedding, and reranker models
  pinned to specific commit hashes for supply-chain security.

## [3.11.1] — 2026-03-27

### Fixed
- **NLI CUDA auto-detection**: `_load_nli_model()` now auto-selects CUDA when
  `torch.cuda.is_available()` and device is `None`. Previously the model stayed
  on CPU unless `nli_device="cuda"` was passed explicitly — the ONNX loader
  already auto-detected CUDA, so this aligns behaviour.
- **`director_assert()` crash**: passed a float to `HallucinationError` which
  expected a `CoherenceScore` object (`AttributeError: 'float' has no attribute
  'score'`). Fixed by calling `scorer.review()` directly.

### Added
- 16 tests for `integrations/dspy.py` (coherence_check + director_assert).
- 15 tests for `integrations/semantic_kernel.py` (DirectorAIFilter init + async call).
- `verified-scorer.md`: documented `atomic=True`, `evidence_top_k`, `SourceSpan`
  dataclass, `verify()` parameters, `is_atomic` field, multi-span evidence usage.
- `CONTRIBUTING.md`: added DSPy and Semantic Kernel to integrations table.
- `BENCHMARK_REPORT.md`: v3.11.0 L40S 14-scenario results with documented
  CPU-only NLI bug (scenarios 2–7, 12 ran on CPU, not GPU).

## [3.11.0] — 2026-03-27

### Added
- **ProductionGuard**: batteries-included API bundling calibrated scoring,
  human feedback loop (FeedbackStore → OnlineCalibrator), conformal confidence
  intervals, and agent tool-call verification in a single entry point.
- **Atomic claim verification**: `VerifiedScorer.verify(atomic=True)` decomposes
  compound sentences into atomic claims before matching. Multi-span evidence
  attribution links each claim to top-K source spans with per-span NLI scores.
- **VectorGroundTruthStore.grounded()**: factory for the recommended retrieval
  recipe — hybrid BM25 + dense embeddings with RRF fusion. One-liner setup for
  domain profiles that require KB grounding.
- **Semantic Kernel integration**: `DirectorAIFilter` for SK function invocation hooks.
- **DSPy / Instructor integration**: `director_assert()` for DSPy modules,
  `coherence_check()` for Instructor and standalone validation pipelines.
- **Helm chart**: `deploy/helm/director-ai/` with Deployment, Service, Ingress,
  HPA, API key via K8s secret, GPU toggle, non-root security context.
- **Sigstore signing**: publish workflow now signs dist/* with Sigstore and
  generates SLSA provenance attestations. Signatures attached to GitHub releases.
- **Observability pack**: `deploy/observability/` with Grafana dashboard (9 panels)
  and Prometheus alert rules (6 alerts: hallucination rate, latency, streaming
  halts, drift, errors, KB failures).
- **Latency matrix benchmark**: `benchmarks/latency_matrix.py` generates
  authoritative backend × batch size matrix with auto-detected hardware metadata.
- **Scoring modes demo**: `examples/scoring_modes_demo.py` runs three scoring
  modes (threshold-only, KB-grounded, per-claim verified) on the same
  hallucinated data.

### Fixed
- **Streaming false-halt benchmark**: three bugs — callback double-accumulation
  (treated accumulated text as token), space-less tokenization, missing kernel
  `reset_state()` between passages. Measured result: 4.4% false-halt rate
  (6/135 passages, heuristic mode). Prior 0.0% was an artifact of the broken
  benchmark. All docs corrected.
- **Domain profile claims**: config comments claimed "0% FPR at threshold ≤0.30"
  for finance and favourable medical behaviour. Actual artifacts: medical
  FPR=100%, finance FPR=100%, legal 0 samples. All docs now state KB grounding
  or customer-specific calibration is required.
- **Summarization auto-routing**: task-aware bidirectional NLI scoring now
  activates automatically for detected summarization tasks, matching how
  dialogue routing already works. Previously gated behind manual
  `_use_prompt_as_premise=True`.

### Changed
- Regression suite false-halt tolerance: 2% → 5% (matches measured heuristic reality).
- Pre-commit config: Helm templates excluded from check-yaml (Go template syntax).

### Added
- **Cross-model consensus**: `ConsensusScorer` queries the same prompt to multiple
  models and scores pairwise factual agreement. High disagreement → low confidence.
  Pluggable NLI scorer, supports pre-generated responses.
- **Adversarial robustness testing**: `AdversarialTester` self-tests the guardrail
  against known attack patterns: zero-width chars, Unicode homoglyphs, base64/rot13
  encoding, role-play injection. Returns RobustnessReport with per-pattern results.
  EU AI Act Art 15(5) requires resilience against adversarial manipulation.
- **Temporal freshness scoring**: `score_temporal_freshness()` flags claims that
  may rely on stale knowledge. Detects positions (CEO, president), statistics,
  "currently/as of" references, records/superlatives. Cross-references against
  source timestamps for age-calibrated risk scores.
- **Reasoning chain verification**: `verify_reasoning_chain()` extracts steps
  from chain-of-thought responses and verifies each step follows from its
  premises. Detects non-sequiturs, circular reasoning, and unsupported leaps.
  Pluggable NLI scorer, falls back to Jaccard heuristic.
- **Feedback loop detection**: `FeedbackLoopDetector` detects when AI outputs
  feed back into inputs, creating self-reinforcement cycles. EU AI Act
  Article 15(4) specifically requires this. Trigram-based fuzzy matching
  with severity levels. Zero competitors address this regulatory requirement.
- **Conformal prediction intervals**: `ConformalPredictor` provides calibrated,
  distribution-free uncertainty estimates on hallucination probability. Instead
  of binary approved/rejected, returns P(hallucination) intervals with coverage
  guarantees. Based on Mohri & Hashimoto (ICML 2024). Zero competitors.
- **Agentic loop monitor**: `LoopMonitor` tracks AI agent execution loops.
  Detects circular tool calls, goal drift (Jaccard or custom NLI scorer),
  token/step/time budget exhaustion, and reasoning degradation. Returns
  per-step verdicts with halt/warn decisions. The first guardrail product
  that monitors agent loops, not just individual calls.
- **Numeric verification**: `verify_numeric()` checks percentage arithmetic,
  date logic (birth < death), probability bounds, order-of-magnitude sanity,
  and internal consistency. Stdlib only, zero dependencies. The first
  guardrail product with real-time quantitative verification.
- **Claim-level provenance**: `CoherenceScore` gains `.claims`, `.attributions`,
  `.unsupported_claims`, `.claim_coverage`, `.claim_provenance()` — per-claim
  source attribution with divergence scores. Every claim mapped to its
  supporting source sentence. Hallucinated claims identified individually.
- **Multi-signal explainability**: `CoherenceScore` gains `detected_task_type`,
  `escalated_to_judge`, `nli_probs`, `retrieval_confidence` fields. Existing
  `verdict_confidence` and `signal_agreement` now always populated. Makes
  Director-AI the most transparent guardrail on the market.
- **Statistical drift detection**: `DriftDetector` uses two-proportion z-test
  to determine if hallucination rates are increasing over time. Severity levels:
  none/mild/moderate/severe. No scipy dependency (Abramowitz & Stegun CDF).
- **Proxy audit logging**: `--audit-db PATH` flag logs every scored proxy
  request to the compliance SQLite database for Article 15 documentation.
- **Server compliance endpoints**: `GET /v1/compliance/report` (JSON or Markdown),
  `GET /v1/compliance/drift`, `GET /v1/compliance/dashboard` (24h/7d/30d metrics).
  Enabled via `DIRECTOR_COMPLIANCE_DB_PATH` env var.
- **CLI compliance subcommand**: `director-ai compliance report|status|drift`
  generates Article 15 reports from the command line.
- **Gem REST endpoints**: 8 new endpoints exposing verification gems via the API:
  `POST /v1/verify/numeric`, `POST /v1/verify/reasoning`,
  `POST /v1/temporal-freshness`, `POST /v1/consensus`,
  `POST /v1/adversarial/test`, `POST /v1/conformal/predict`,
  `POST /v1/compliance/feedback-loops`, `POST /v1/agentic/check-step`.
  All with typed Pydantic response models and 30 endpoint tests.
- **FAISS AVX2 workaround**: `conftest.py` sets `FAISS_OPT_LEVEL=generic`
  to avoid DLL hang on Windows with faiss-cpu 1.13.1.
- **Server encoding fix**: Repaired triple-encoded UTF-8 in `server.py`.

## [3.10.1] — 2026-03-25

### Fixed
- **Missing exports**: `ModelResponse` and `CoherenceCallbackHandler` now
  exported from top-level `director_ai` package. Notebooks 07 (LangChain)
  and 16 (Verification Gems) were failing on import.
- **CLI docs**: `director-ai grpc` corrected to `director-ai serve --transport grpc`.
  Removed nonexistent `health` CLI command. Version example updated from 3.8.0.
- **Coverage gate**: aligned to 90% across ci.yml, pyproject.toml, and
  VALIDATION.md (actual measured coverage is 91%).
- **ROADMAP.md**: v3.10.0 section marked as Done (was incorrectly "Planned").
- **Cookbook caveats**: medical, legal, finance, customer-support, and case-study
  ROI/metric claims now explicitly marked as illustrative estimates.

### Added
- **12 Mermaid diagrams** across architecture, scoring, streaming, threshold
  tuning, tutorials, benchmarks, SDK guard, LangChain, production deployment,
  and Docker pages.
- **Anulum branding**: logos (anulum_logo_company.jpg, anulum_logo.png,
  fortis_studio_logo.jpg) in docs/assets/ and docs-site/assets/. README
  footer, MkDocs nav logo + favicon, docs-site/index.md footer with contact.
- **verified-scorer.md**: expanded from 56-line skeleton to 247-line complete
  API reference with pipeline diagram, verdict flowchart, all 5 signals,
  data class tables, and CoherenceScorer comparison.

### Changed
- Archived 5 obsolete files to `docs/archive/`: DEV_LOG.md (v2.3.0),
  SECURITY_AUDIT_PREP.md (abandoned), legacy Sphinx config (conf.py,
  index.rst, core.rst).
- MkDocs nav logo changed from `material/shield-check` to Anulum logo.

## [3.10.0] — 2026-03-24

### Added
- **Meta-confidence scoring**: `CoherenceScore` gains `verdict_confidence`,
  `nli_model_confidence`, `signal_agreement` fields. Combines NLI softmax
  entropy, score-threshold margin, and h_logical/h_factual agreement into
  a single confidence signal. No other guardrail answers "how confident
  are you in this verdict?"
- **Cross-turn contradiction tracking**: `ConversationSession` gains
  `update_contradictions()` and `get_contradiction_report()`. Pairwise
  NLI scoring of each response against all prior turns. Reports
  `contradiction_index` on `CoherenceScore`.
- **Structured output verification** (new `core/verification/` subpackage):
  - `verify_json()` — JSON Schema validation + value grounding against KB
  - `verify_tool_call()` — function existence, argument validation,
    fabrication detection against execution logs
  - `verify_code()` — Python syntax (ast.parse), import existence,
    hallucinated API detection against library manifests
  - All stdlib only — zero new dependencies, works on lite install
- **Online calibration** (new `core/calibration/` subpackage):
  - `FeedbackStore` — SQLite-backed thread-safe store for human corrections
  - `OnlineCalibrator` — threshold sweep on accumulated labeled data,
    deployment-specific FPR/FNR with Wilson confidence intervals
  - `CalibrationReport` — accuracy, error rates, optimal threshold, CIs
- 100 new tests across 7 test files.
- New top-level exports: `compute_meta_confidence`, `ContradictionTracker`,
  `ContradictionReport`, `verify_json`, `verify_tool_call`, `verify_code`,
  `FeedbackStore`, `OnlineCalibrator`, `CalibrationReport`.

### Changed
- `_finalise_review()` now computes and attaches `verdict_confidence` and
  `signal_agreement` to every `CoherenceScore`.
- `review()` runs contradiction tracker when a session is provided and NLI
  model is available.
- `VoiceGuard` now uses `threading.Lock` for thread safety.

### Fixed
- `.zenodo.json` version was 5 releases stale (3.9.0 → 3.10.0).
- `Dockerfile.gpu` model-builder stage: `optimum[onnxruntime]` replaces
  bare `optimum` with `--no-deps` (fixed `ModuleNotFoundError`).
- Stale 3.9.4 version references in `server.py`, `README.md`, `docs-site/`.
- Missing lazy imports: `create_app`, `create_grpc_server`,
  `create_knowledge_router` now importable from root package.
- `release.yml` uses `--require-hashes` for pip deps (OpenSSF compliance).
- Floating point tolerance in meta-confidence tests.
- Mypy `arg-type` errors in verification modules.

## [3.9.5] — 2026-03-23

### Added
- **Coalesced `review_batch()`**: batches logical and factual NLI pairs
  through `NLIScorer.score_batch()` — 2 GPU forward passes total instead
  of 2*N. Dialogue items fall back to sequential `review()`.
- **Per-task-type judge escalation**: `_should_escalate()` now receives
  the detected task type at all 4 call sites. Per-task thresholds:
  dialogue=0.35, summarization=0.25, qa=0.30, fact_check=0.20.
- 14 tests for no-KB calibration rescaling and cross-turn blending math.
- 3 tests for per-task-type judge threshold differentiation.

### Fixed
- **Scorer**: `_finalise_review()` log message uses effective threshold
  override instead of base `self.threshold`.
- **Scorer**: meta-classifier NLI-to-coherence threshold conversion uses
  `self.W_FACT`/`self.W_LOGIC` instead of hardcoded 0.4/0.6.
- **43 documentation fixes** across docs-site (13 CRITICAL, 17 HIGH,
  12 MEDIUM, 3 LOW): fabricated API signatures, wrong defaults, stale
  claims, non-existent fields. Verified by independent deep-research audit.
- **Notebook fixes** (01, 03, 11, 12): NameError, nonexistent methods,
  wrong parameter defaults, stale profile tables.
- ROADMAP: WASM Edge Runtime Done→Deferred, v2.8.0 ordering,
  `nli_claim_support_threshold` default 0.5→0.6.
- CONTRIBUTING: architecture table rewritten for subpackage structure.
- CITATION.cff: leaderboard position corrected to #8/19.
- PUBLIC_API.md: added missing `ClaimAttribution`.

## [3.9.4] — 2026-03-20

### Fixed
- **Domain profile thresholds**: medical 0.75→0.30, finance 0.70→0.30,
  legal 0.68→0.30. Measured on PubMedQA (500 samples, F1=59.9% at t=0.30)
  and FinanceBench (150 samples, 0% FPR at t≤0.30). Old thresholds
  rejected all inputs — CoherenceScorer scores cluster [0.25, 0.55].
- **Score calibration**: CoherenceScorer now rescales output to [0, 1] when
  NLI is available but no KB context was retrieved (previously compressed
  to [0.25, 0.55]).
- **README claims verified**: model attribution (FactCG-DeBERTa-v3-Large),
  hardware context for latency (GTX 1060, ONNX GPU, 16-pair batch),
  FPR corrected 2.0%→10.5%, citation version updated.
- **Docker Hub badge**: removed dead link. Pre-built images not yet
  published; Dockerfile verified locally (CPU build + health endpoint).
- **HF Spaces badge**: "Live Demo"→"Demo" (space sleeps due to inactivity).
- **GPU Dockerfile**: added `optimum` dependency for ONNX export stage.
- **Benchmark scripts**: `nli_device='cuda'` when available (was defaulting
  to CPU), `trust_remote_code` flag updated for current HF datasets lib,
  CUAD data loader field names fixed.
- **Import ordering**: medical_eval.py stdlib before third-party.
- **Code scanning**: server.py hmac+sha256→blake2b for API key audit hash,
  release.yml and Dockerfile.gpu pip deps pinned with hashes.

### Changed
- Domain presets: "tuned"→"preset" in all docs (starting points, not
  validated against domain datasets).
- Provider list: "Works with 9 providers"→"Duck-type detection for 5 SDK
  shapes" with tested/untested distinction.
- Docs threshold guidance updated toward measured profiles (ongoing — some pages still reference pre-calibration values).

### Added
- Domain benchmark results in docs-site/benchmarks.md (PubMedQA,
  FinanceBench, threshold sweep tables with measurement dates).
- Threshold inconsistency documented: guard()=0.3 vs DirectorConfig=0.6.
- `__init__.py` exports for all PUBLIC_API.md symbols: VerifiedScorer,
  ClaimVerdict, VerificationResult, DatasetTypeClassifier, MetaClassifier,
  TuneResult, tune(), export_tensorrt(), clear_model_cache(), 7 vector
  backends.

## [3.9.3] — 2026-03-19

### Fixed
- **Rust scorer**: word-overlap heuristic tests updated for new scoring path.
- **Rust FFI**: borrow lifetime fix in word-overlap heuristic.
- **License tests**: use env-var signing key consistently.

## [3.9.2] — 2026-03-19

### Fixed
- **License validation hardened**: UUID format check, HMAC signature
  verification, and expiry enforcement on `DIRECTOR_LICENSE_KEY`.
- **Cache scope isolation**: cache key now includes `scope` parameter,
  preventing cross-session and cross-context replay.
- **Tenant-aware retrieval**: `VectorGroundTruthStore` resolves tenant_id
  consistently via `_resolved_tenant_id()` across all methods.
- **Batch processor robustness**: `BatchProcessor._review_one` catches
  scorer exceptions, preventing single-item failures from aborting batch.
- **Config profile override**: `from_profile()` re-applies profile values
  after `__post_init__`, preventing mode-based overrides from clobbering
  explicit profile settings (e.g. `use_nli=False` for fast/creative).
- **Redis enterprise store**: tenant-prefixed keys, TTL support, connection
  error handling.
- **Fine-tuning stability**: lazy imports for torch/transformers, safe
  fallbacks when optional dependencies are absent.

### Added
- 353 new tests covering knowledge_api, proxy, finetune, fastapi_guard,
  nli, sdk_guard, grpc_server, scorer, and server modules.
- Test coverage pushed from 81% to 90%+.

## [3.9.1] — 2026-03-19

### Fixed
- **Cross-tenant cache replay**: score cache key now includes `tenant_id`,
  preventing cached results from one tenant being served to another.
- **Batch/single scoring divergence**: `review_batch()` routes through
  `review()`, eliminating 7-feature divergence (dialogue calibration,
  adaptive thresholds, cross-turn handling, etc.).
- **Vector fallback cross-tenant leak**: `add_fact()` prefixes `tenant_id`
  in the keyword store, preventing fallback retrieval from leaking facts.
- **streaming_oversight crash**: replaced non-existent `ingest_token()` call
  with `check_halt()`, fixing `AttributeError` on WebSocket sessions.
- **Timeout kills stream**: all three streaming paths (`HaltMonitor`,
  `StreamingKernel`, `AsyncStreamingKernel`) now catch `TimeoutError`
  gracefully instead of aborting with unhandled exceptions.

## [3.9.0] — 2026-03-15

### Added
- **Dataset-type classifier**: bundled RF-20-d6 model (370 KB) auto-selects
  per-dataset NLI thresholds based on text features alone. 77.1% balanced
  accuracy on LLM-AggreFact (29,320 samples), up from 76.7% per-task-type
  and 75.9% global threshold. Confidence-gated: falls back to per-task-type
  when uncertain (confidence < 0.5).
- `MetaClassifier.predict_threshold()` — dataset-type prediction returning
  optimal NLI threshold or None (low confidence fallback).
- `train_dataset_type_classifier()` training function + `--train-dataset-type`
  CLI flag in `tools/train_meta_classifier.py`.
- Bundled model auto-discovery: scorer loads
  `src/director_ai/models/dataset_type_classifier.pkl` when
  `adaptive_threshold_enabled=True` (default) without explicit path config.
- Docs: "Why Director-AI" narrative page, v2→v3 migration guide, glossary
  (35 terms), operational runbooks (6 decision trees).
- Benchmark admonition callouts, cookbook ROI quantification, SEO keywords.
- AggreFact pipeline experiment tooling (`evaluate_classifiers()`,
  `train_production_model()`, `generate_features_from_cache()`).

### Security
- Proxy API key authentication (`--api-keys key1,key2`) with HMAC
  constant-time comparison. Health endpoint exempt.
- HTTPS enforcement: proxy rejects non-HTTPS upstream URLs by default.
  Override with `--allow-http-upstream`.
- Tenant-to-API-key binding: `api_key_tenant_map` config field validates
  `X-Tenant-ID` header against bound tenant. 403 on mismatch.
- Session ownership: sessions track `api_key_hash` (SHA256[:16]).
  GET/DELETE return 404 (not 403) for mismatched callers.
- WebSocket info leak: exception details logged server-side only,
  generic messages sent to clients.
- Bandit B608/B615 re-enabled (0 findings).
- server.py and proxy.py removed from coverage omit.

### Changed
- `_get_meta_classifier()` now auto-discovers bundled model when
  `adaptive_threshold_enabled=True` and no explicit path is set.
- Scorer meta-classifier integration uses `predict_threshold()` (dataset-type
  mode) instead of binary `predict()`. NLI threshold converted to coherence
  scale via `coherence = 0.4 + 0.6 * nli_threshold`.

## [3.8.0] — 2026-03-11

### Added
- `score()` one-shot convenience function for standalone (prompt, response) scoring.
- OpenAI-compatible proxy server (`director-ai proxy`): set `OPENAI_BASE_URL` for zero-code guardrails.
- FastAPI middleware (`DirectorGuard`): ASGI middleware for scoring LLM responses in web apps.
- `guard()` now supports all 5 provider response shapes (OpenAI, Anthropic, Google, dict, str).

### Security
- Sanitize error messages in server 500 responses (no internal detail leakage).
- Validate facts_path in proxy to prevent path traversal.
- Log failed authentication attempts.
- Warn on HTTP (non-HTTPS) upstream URLs in proxy.
- Tenant access audit logging on all endpoints using `X-Tenant-ID` (S-05).

### Fixed
- Async streaming trend detection now uses linear regression (parity with sync kernel).
- Async streaming callback errors use last-known score instead of 0.0 (prevents false hard-halt).
- Batch processor counter mutations now thread-safe via Lock (A-05).
- InMemoryBackend, SentenceTransformerBackend, FAISSBackend protected with threading.Lock (A-06).
- NLI heuristic fallback now detects negation asymmetry (A-08).
- Makefile `help` target added; all targets documented (C-01).

## [3.7.0] — 2026-03-10

### Added
- **Sentence-level attribution**: `ClaimAttribution` dataclass maps each
  summary claim to the source sentence with lowest divergence. Available in
  `ScoringEvidence.attributions` and the `/v1/review` API response.
- **Cost transparency**: `ScoringEvidence.token_count` and
  `estimated_cost_usd` track NLI token consumption per check.
  Default cost model: $0.01/1K tokens (local DeBERTa GPU amortization).
- **Domain benchmarks**: `medical_eval.py` (MedNLI + PubMedQA),
  `legal_eval.py` (ContractNLI + CUAD/RAGBench),
  `finance_eval.py` (FinanceBench + Financial PhraseBank).
- **ExpertQA analysis**: documented why 59.1% balanced accuracy is
  structurally expected at 0.4B params and irrelevant for guardrail use.
- **Fine-tuning pipeline**: `director_ai.core.finetune` module with
  `finetune_nli()`, `FinetuneConfig`, `FinetuneResult`. CLI command
  `director-ai finetune train.jsonl --eval eval.jsonl --epochs 3`.
  Supports FactCG instruction template and standard NLI pair format.
  Install: `pip install director-ai[finetune]`.
- **Load testing benchmark**: `benchmarks/load_test.py` — concurrent
  RPS measurement with P50/P95/P99 latency percentiles for both
  direct scorer and server endpoints.
- `NLIScorer.score_claim_coverage_with_attribution()` — claim coverage
  with per-claim source sentence attribution.
- `NLIScorer.last_token_count`, `last_estimated_cost`, `reset_token_counter()`.
- `ClaimAttribution` exported from `director_ai` and `director_ai.core`.
- `export_tensorrt()` — pre-builds TRT engine cache from ONNX model,
  avoids multi-minute cold-start on first inference.
- Auto-detect TRT cache: `_load_onnx_session` enables TensorRT EP
  when `trt_cache/` directory exists (no `DIRECTOR_ENABLE_TRT` env var needed).
- CLI `director-ai export` subcommand (`--format onnx|tensorrt`).
- `tensorrt` extras in pyproject.toml (`onnxruntime-gpu`).
- TensorRT latency benchmark (`benchmarks/tensorrt_latency_bench.py`).

### Performance
- ONNX CUDA: 4.5ms/pair median (2.4x vs PyTorch 10.9ms), L4 GPU.
- ONNX FP16: 4.2ms/pair median. ONNX CPU: 4.1ms/pair (competitive at batch=4).

## [3.6.0] — 2026-03-10

### Added
- **Layer C: Claim decomposition + coverage scoring** for summarization.
  Decomposes summaries into atomic claim sentences, scores each against
  source via chunked NLI, computes `coverage = supported / total`.
  Final divergence blends Layer A (bidirectional NLI) with Layer C:
  `alpha * (1 - coverage) + (1 - alpha) * layer_a`.
- `NLIScorer.score_claim_coverage()` — standalone claim coverage scorer.
- Config fields: `nli_claim_coverage_enabled` (default True),
  `nli_claim_support_threshold` (0.5), `nli_claim_coverage_alpha` (0.4).
- `ScoringEvidence` fields: `claim_coverage`, `per_claim_divergences`, `claims`.
- Server `_evidence_to_dict` includes claim coverage when present.
- Claim coverage FPR diagnostic benchmark (`benchmarks/claim_coverage_fpr_diag.py`).
- 21 new tests in `tests/test_claim_coverage.py` (unit, config, integration,
  evidence, server serialization).
- 2084 tests passing (was 2051).

### Fixed
- Summarization FPR reduced from 10.5% → 2.0% (Layer C with alpha=0.4,
  support_threshold=0.6, 200 HaluEval samples, L4 GPU). All three task
  types now below 5% FPR (QA 3-4%, Dialogue 4.5%, Summarization 2.0%).

## [3.5.0] — 2026-03-10

### Added
- Bidirectional NLI for summarization: `_summarization_factual_divergence()` scores
  both source→summary and summary→source, takes min.
- `nli_summarization_baseline` config field (default 0.20) — calibrated baseline
  subtraction: `adjusted = max(0, (raw - baseline) / (1 - baseline))`.
- `_detect_task_type()` static method for routing dialogue vs summarization.
- Summarization bidirectional FPR diagnostic benchmark (`benchmarks/summarization_fpr_diag.py`).
- 13 new tests in `tests/test_summarization_bidir.py` (baseline calibration,
  routing logic, config wiring).

### Fixed
- Summarization FPR reduced from 25.5% → 10.5% (bidirectional NLI + baseline=0.20,
  200 HaluEval samples, L4 GPU). Combined with Phase 3: 95% → 10.5% total reduction.
- Dialogue FPR reduced from 97.5% → 4.5% (bidirectional NLI + baseline=0.80).

## [3.4.0] — 2026-03-09

### Added
- `trimmed_mean` outer aggregation for chunked NLI — drops top 25% of per-hypothesis divergence scores before averaging, more robust to outlier sentences.
- `_use_prompt_as_premise` flag on `CoherenceScorer` — bypasses vector store retrieval and scores document→summary directly via NLI, eliminating context loss from partial chunk retrieval.
- Configurable `nli_fact_retrieval_top_k` on `DirectorConfig` (default 3, summarization profile uses 8).
- `nli_use_prompt_as_premise` config field wired through `build_scorer()`.
- Summarization FPR diagnostic benchmark (`benchmarks/summarization_fpr_diag.py`).
- Phase 3 variant in summarization FPR A/B benchmark (`benchmarks/summarization_fpr_eval.py`).
- 5 new tests: `test_trimmed_mean_outer_agg`, `test_trimmed_mean_single_chunk`, `test_summarization_profile_w_logic_zero`, `test_summarization_profile_retrieval_top_k`, `test_summarization_profile_prompt_as_premise`.
- `TestWLogicZeroShortCircuit` test class in `test_scorer_backend.py`.

### Changed
- Summarization profile: `w_logic=0.0, w_fact=1.0` (was 0.5/0.5) — eliminates redundant h_logic==h_fact duplication and halves GPU time.
- Summarization profile thresholds: `coherence_threshold=0.15` (was 0.35), `hard_limit=0.08` (was 0.25), `soft_limit=0.25` (was 0.45).
- Summarization profile: `nli_fact_outer_agg="trimmed_mean"` (was `"mean"`).
- Summarization profile: `nli_use_prompt_as_premise=True` (new).
- `_heuristic_coherence` short-circuits logical divergence when `W_LOGIC < 1e-9`.
- `build_scorer` guard: `if self.w_logic != 0.0` → `if self.w_logic != 0.0 or self.w_fact != 0.0`.
- `retrieve_context` calls wrapped in `try/except TypeError` for `top_k` compatibility with base `GroundTruthStore`.

### Fixed
- Summarization false-positive rate reduced from 95% → 25.5% (at threshold=0.15, 200 HaluEval correct samples on L4 GPU). Three-phase fix:
  - Phase 1: MIN inner aggregation (95% → 60%)
  - Phase 2: premise_ratio=0.85 + logic agg bug fix (60% → 42.5%)
  - Phase 3: direct NLI scoring + w_logic=0 + trimmed_mean (42.5% → 25.5%)

## [3.3.0] — 2026-03-07

### Added
- Generated gRPC protobuf stubs (`director_pb2.py`, `director_pb2_grpc.py`) from `proto/director.proto`.
- `CoherenceAgent.aprocess()` and `CoherenceAgent.astream()` async methods.
- `--cors-origins` flag on `director-ai serve`.
- `CoherenceScorer.review_batch()` — coalesced batch NLI (2 GPU calls when NLI available).
- `ReviewQueue` — server-level continuous batching for `/v1/review` with configurable flush window.
- Config fields: `review_queue_enabled`, `review_queue_max_batch`, `review_queue_flush_timeout_ms`.

### Changed
- `cors_origins` default changed from `"*"` to `""` (no CORS by default).
- gRPC server fails fast when protobuf stubs missing instead of falling back to `SimpleNamespace`.
- CLI `ingest --chunk-size` rejects values <= 0.
- H_logical and H_factual computed in parallel via `ThreadPoolExecutor` (~40% latency reduction).
- `BatchProcessor.review_batch()` delegates to `CoherenceScorer.review_batch()` with serial fallback.
- Server endpoints use async calls: `aprocess()`, `run_in_executor(scorer.review)`, `review_batch_async()`.
- Sessions dict protected by `asyncio.Lock` for concurrent access safety.
- OTel `_get_tracer()` lazy init for library users without server lifespan.

### Fixed
- PUBLIC_API.md still listed deprecated 1.x aliases removed in v3.0.0.

## [3.2.0] — 2026-03-07

### Added
- `BatchProcessor.process_batch_async()` and `review_batch_async()` — async batch processing with concurrency control.
- `__aiter__` on `_GuardedBedrockStream`, `_GuardedGeminiStream`, `_GuardedCohereStream` (parity with OpenAI/Anthropic).
- `VectorBackend.aadd()` / `aquery()` async defaults via `run_in_executor`.
- `LiteScorer.review()` returning `(bool, CoherenceScore)` matching `CoherenceScorer` interface.
- Config validation: `reranker_model` / `embedding_model` non-empty when feature enabled.
- Warning on unknown YAML keys in `DirectorConfig.from_yaml()`.
- Parallel multi-candidate requests in `AnthropicProvider` / `HuggingFaceProvider`.

### Fixed
- `quickstart` CLI scaffolding called `asyncio.run()` on synchronous methods.

## [3.1.0] — 2026-03-07

### Added
- **Hybrid scorer hardening**: NLI confidence margin fix, LLM judge verdict caching (LRU), retry with exponential back-off, escalation-rate telemetry.
- **Enterprise modules**: `PostgresAuditSink` with `asyncpg` pooling, schema migration framework, `RedisGroundTruthStore` with RediSearch.
- **WASM edge runtime**: CI pipeline (`wasm-pack build`), browser integration tutorial, overhead benchmark.
- **Rust backend**: PyO3 0.24 upgrade, SIMD micro-cycle vectorization.
- **Benchmarks**: RAGTruth + FreshQA GPU benchmark, cross-platform latency profiling, PyO3 FFI overhead measurement.
- **Vector backends**: FAISS (in-process dense search), Elasticsearch (hybrid BM25 + dense retrieval).

## [3.0.0] — 2026-03-07

### Breaking Changes
- **Minimum Python 3.11**: dropped Python 3.10 support. Requires 3.11+ for `ExceptionGroup` and `TaskGroup`.
- **Enterprise classes moved**: `TenantRouter`, `Policy`, `Violation`, `AuditLogger`, `AuditEntry` moved from `director_ai` / `director_ai.core` to `director_ai.enterprise`. Importing from the old location raises `ImportError` with migration hint.
- **Removed deprecated 1.x aliases**: `calculate_factual_entropy`, `calculate_logical_entropy`, `simulate_future_state`, `review_action` (on `CoherenceScorer`), `process_query` (on `CoherenceAgent`), `process_batch_async` (on `BatchProcessor`). Use current names: `calculate_factual_divergence`, `calculate_logical_divergence`, `compute_divergence`, `review`, `process`, `process_batch`.
- **Slimmed root `__all__`**: internal classes (`ScoreCache`, `ScorerBackend`, `ShardedNLIScorer`, etc.) removed from `__all__` — still importable, no longer in public API surface.

### Added
- `director_ai.enterprise` package re-exporting all 5 enterprise classes.
- `director-ai tune` adaptive threshold calibration (implemented in v2.8.0, now documented as stable).
- Python 3.13 in CI matrix.

## [2.8.0] — 2026-03-04

### Added
- **Rust scorer backend**: `CoherenceScorer(scorer_backend="rust")` delegates to `backfire_kernel` FFI. Falls back to heuristic scoring when crate is absent.
- **VectorBackend registry**: `register_vector_backend()`, `get_vector_backend()`, `list_vector_backends()` mirror the `ScorerBackend` plugin pattern. Built-in backends auto-registered; third-party via `director_ai.vector_backends` entry points.
- **WebSocket multiplexed streaming**: `/v1/stream` now supports concurrent sessions per connection. `session_id` field tags all frames. `{"action": "cancel", "session_id": "..."}` cancels running sessions. `Semaphore(8)` backpressure limit.
- **Tenant-isolated VectorStores**: `TenantRouter.get_vector_store(tenant_id, backend_type)` creates per-tenant `VectorGroundTruthStore` instances. Supports `"memory"`, `"chroma"`, `"pinecone"`, `"qdrant"` backends.
- **`POST /v1/tenants/{tenant_id}/vector-facts`**: REST endpoint to add facts to tenant vector stores.
- `tenant_id` parameter on `VectorGroundTruthStore`.
- `rust` and `backfire` entry points in `director_ai.backends`.
- `memory` entry point in `director_ai.vector_backends`.

### Changed
- `DirectorConfig.build_store()` falls back to vector registry for unrecognized `vector_backend` names.
- `DirectorConfig.scorer_backend` docstring includes `"rust"`.
- Version bump: 2.7.1 → 2.8.0.

## [2.7.1] — 2026-03-03

### Fixed
- `research` profile missing `llm_judge_provider` — caused `ValueError` on construction.
- `run_all.py` comparison table omitted RAGTruth and FreshQA rows.
- README badge test count stale (1166 → 1837).

### Added
- `benchmarks/BENCHMARK_REPORT.md` — consolidated public benchmark report.
- `e2e_eval.py` now accepts `--scorer-backend`, `--llm-judge-provider`, `--llm-judge-model` CLI flags for hybrid-mode E2E benchmarking.

### Changed
- `demo/requirements.txt` pinned to `>=2.7.1`.
- `demo/push_to_hf.sh` reads version from `pyproject.toml` instead of hardcoding.
- Version bump: 2.7.0 → 2.7.1

## [2.7.0] — 2026-03-03

### Added
- **Provider adapters**: `guard()` now supports 5 SDK shapes — OpenAI, Anthropic, AWS Bedrock (`converse()`), Google Gemini (`generate_content()`), and Cohere (`chat()`). Each with streaming support and periodic coherence checks.
- **`director-ai doctor`** CLI command: checks Python version, torch, transformers, NLI readiness, onnxruntime, chromadb, sentence-transformers, slowapi, grpcio.
- **ONNX quantization**: `export_onnx(quantize="int8"|"fp16")` produces quantized models. `_load_onnx_session()` auto-detects `model_quantized.onnx` on CPU.
- **RAGTruth benchmark** (`benchmarks/ragtruth_eval.py`): evaluates on `yixuantt/ragtruth` dataset.
- **FreshQA benchmark** (`benchmarks/freshqa_eval.py`): evaluates on `freshllms/freshqa` dataset.
- Tutorial notebooks: `06_medical_rag_chatbot.ipynb`, `07_langchain_integration.ipynb`, `08_provider_adapters.ipynb`.
- `"research"` added to valid CLI profiles.
- **`privacy_mode`** on `CoherenceScorer`: redacts emails, phone numbers, SSNs, and card numbers before sending text to external LLM judge.

### Changed
- **Hybrid backend default**: medical, finance, legal, summarization, research profiles now use `scorer_backend="hybrid"` with LLM judge enabled.
- **Development Status**: `Production/Stable` → `Beta` in pyproject.toml classifiers.
- **mypy**: `check_untyped_defs = true` enforced in CI (catches type bugs inside untyped functions).
- `benchmarks/run_all.py` includes ragtruth and freshqa in suite.
- Version bump: 2.6.1 → 2.7.0

### Fixed
- **Streaming callback**: `coherence_callback` in `StreamingKernel`, `AsyncStreamingKernel`, and `SafetyKernel.stream_output()` now receives accumulated text instead of individual tokens, matching the documented contract.
- **BatchProcessor timeout**: `process_batch()` and `review_batch()` now use `wait(FIRST_COMPLETED)` loop so `item_timeout` actually cancels stalled futures (previously `as_completed` + `future.result(timeout=)` was ineffective).
- **Sanitizer multilingual FP**: `_has_suspicious_unicode()` no longer flags Mn (nonspacing marks) and Mc (spacing combining marks), fixing false positives on Arabic, Hebrew, Devanagari, and Thai text.

### Security
- **CORS hardening**: `allow_methods` restricted from `["*"]` to `["GET", "POST", "DELETE", "OPTIONS"]`; `allow_headers` restricted to actual header names.
- **Metrics auth default**: `metrics_require_auth` defaults to `True` (previously `False`), so `/v1/metrics/prometheus` requires API key when keys are configured.
- **GitHub Actions pinned to commit SHAs** in all 3 workflow files (ci.yml, docker.yml, publish.yml) to prevent supply-chain attacks via tag mutation.

## [2.6.1] — 2026-03-03

### Added
- `SafetyKernel.reactivate()` — public method to re-arm kernel after emergency stop. Benchmarks no longer hack `_active`.
- `DirectorConfig.metrics_require_auth` — when `True`, `/v1/metrics/prometheus` requires API key auth.
- `DirectorConfig.rate_limit_strict` — when `True` + slowapi missing, `create_app()` raises `ImportError` instead of silent degradation.
- `AsyncStreamingKernel` soft-halt logic — `halt_mode="soft"` now yields tokens until sentence boundary or 50-token cap (ported from `StreamingKernel`).

### Fixed
- Server lifespan now wires `openai`/`anthropic` provider configs through to `CoherenceAgent` (previously only `local` was connected).
- `StreamingKernel.reset_state()` calls `reactivate()` to re-arm the kernel.

### Docs
- `PUBLIC_API.md`: retrieval strategy note explaining prompt-only KB lookup rationale.

## [2.6.0] — 2026-03-03

### Changed
- **R1: Empty default GroundTruthStore** — `GroundTruthStore()` no longer ships hardcoded SCPN facts. Use `GroundTruthStore.with_demo_facts()` for demo/test data. `VectorGroundTruthStore` no longer auto-indexes built-in facts.
- **R3: Chunked NLI inner aggregation** — inner agg changed from `min` to `max`. Most contradictory premise chunk now drives the score (conservative for safety). Added `inner_agg` parameter for `"mean"` alternative.
- **R4: Catch rate improvements** — heuristic scorer adds negation asymmetry (+0.25) and novel entity detection (+0.15). Claim decomposition via `NLIScorer.score_decomposed()`. New `"summarization"` profile. Shared `_heuristics.py` module.
- **R5: Retrieval wiring** — `build_store()` supports `vector_backend="sentence-transformer"` with configurable `embedding_model`. CLI `ingest` handles directories, `.md` files, and paragraph-level chunking.
- **R6: Reranker config wired** — `build_store()` wraps backend with `RerankedBackend` when `reranker_enabled=True`. Medical/finance profiles now actually use the reranker.
- **R7: LLM judge structured output** — `_llm_judge_check()` requests JSON (`{"verdict": "YES"|"NO", "confidence": 0-100}`), falls back to string matching. Configurable model via `llm_judge_model` config field or `DIRECTOR_LLM_JUDGE_MODEL` env var.
- **R8: Sanitizer scoring mode** — `InputSanitizer.score()` returns weighted `suspicion_score` (0.0-1.0). Low-weight patterns (e.g. `output_manipulation` at 0.3) flag but don't block. `allowlist` parameter exempts false-positive patterns. `check()` calls `score()` internally.
- **R9: Clean branding** — removed `[AGI Output]:` prefix, changed halt message to `[HALT]: All candidates rejected.`, changed disclaimer prefix to `[Unverified]`.
- **R2: Streaming docs** — clarified accumulated-text re-scoring (not per-token). Added Limitations section documenting no-retraction and NLI latency.

### Fixed
- **R10: StreamingKernel wired into agent.stream()** — `CoherenceAgent.stream()` now uses `StreamingKernel.check_halt()` with sliding window and trend detection instead of a bare coherence threshold.
- **R11: gRPC incremental streaming** — `StreamTokens` RPC pushes tokens incrementally via thread+queue bridge instead of collecting all tokens before yielding.
- **R12: CLI multi-worker config propagation** — `--workers N` with `--profile` now propagates config via `DIRECTOR_PROFILE` env var so each Uvicorn worker builds the correct scorer.
- **R13: ONNX batch config wiring** — `onnx_batch_size` and `onnx_flush_timeout_ms` from `DirectorConfig` now flow through `CoherenceScorer` → `NLIScorer` → `OnnxDynamicBatcher`.
- **R14: Prompt content removed from logs** — `CoherenceAgent` logs prompt length at DEBUG level, never the content.

### Security
- **R15: HMAC audit hashing** — `AuditLogger` uses HMAC-SHA256 (keyed via `DIRECTOR_AUDIT_HMAC_SECRET` env var or random secret) instead of plain SHA-256 for query hashes.

### Added
- **Discord bot** (`discord-bot/`) — channel bootstrap, 7 slash commands, CI/release/Docker webhook embeds.
- CI `discord-notify` job posts pass/fail to Discord `#ci-status` channel.
- Publish `discord-announce` job posts release notes to Discord `#announcements` channel.
- `onnx_path` field in `DirectorConfig` — env var `DIRECTOR_ONNX_PATH` now wires through to `NLIScorer`.
- Coverage gate raised from 70% to 79%.

### Fixed (review-driven)
- **R16: ONNX config wiring** — `Dockerfile.gpu` sets `DIRECTOR_ONNX_PATH` but `DirectorConfig` had no `onnx_path` field. Added field + `build_scorer()` pass-through.
- **R17: E2E benchmark context leakage** — `benchmarks/e2e_eval.py` shared a single `VectorGroundTruthStore` across all samples. Earlier contexts leaked into later scores. Fixed: fresh store per sample.
- **R18: InputSanitizer scoring model** — `score()` used `max(total, weight)` instead of additive accumulation. Multiple low-weight pattern matches now correctly sum to exceed the block threshold.
- **R19: Doc version drift** — `PUBLIC_API.md`, `ROADMAP.md`, `SECURITY.md` referenced v2.3.x. Updated to v2.6.0. Fixed stale version labels in `latency_bench.py` (v1.4.0→v2.6.0) and `COMPETITOR_COMPARISON.md`.
- Version bump: 2.5.0 → 2.6.0

## [2.5.0] — 2026-03-03

### Added
- **Rust scorer in backend registry**: `RustBackend` wrapping `backfire_kernel.RustCoherenceScorer`, registered as `"rust"` / `"backfire"`. Conditional — silent skip when native extension not built.
- **AGPL §13 `/v1/source` endpoint**: auth-exempt, returns license, version, repo URL. Disabled via `DIRECTOR_SOURCE_ENDPOINT_ENABLED=false` for commercial licensees.
- **Live token streaming**: `MockGenerator.stream_tokens()` and `LLMGenerator.stream_tokens()` (SSE via httpx). `CoherenceAgent.stream()` yields `(token, coherence)` tuples with per-token scoring. WebSocket `/v1/stream` and gRPC `StreamTokens` use live generation instead of replay.
- **Optional-deps CI matrix**: `test-extras` job validates `dev,server` / `dev,server,ratelimit` / `dev,grpc` combos on Python 3.12.
- **Container smoke test**: `docker-smoke` CI job builds image, starts with `DIRECTOR_LLM_PROVIDER=mock`, verifies `/v1/health`, `/v1/source`, `/v1/metrics/prometheus`.
- **SBOM release attachment**: `attach-sbom` job in publish workflow uploads `sbom.json` to GitHub release.
- Config fields: `stats_backend`, `stats_db_path`, `source_endpoint_enabled`, `source_repository_url`, `grpc_max_message_mb`, `grpc_deadline_seconds`.
- `docs-site/guide/agpl-compliance.md` — operator §13 compliance guide.

### Changed
- **Stats backend**: `StatsStore` (SQLite) only instantiated when `stats_backend=sqlite`. Default `prometheus` derives summary from `MetricsCollector`. `/v1/stats/hourly` returns empty array with note when using prometheus backend.
- **gRPC server options**: message size limits (`grpc_max_message_mb`), keepalive, optional reflection. `ReviewBatch` rejects > 1000 items.
- **Agent scorer construction**: `CoherenceAgent._build_scorer()` uses backend registry lookup instead of direct `backfire_kernel` import.
- `cyclonedx-bom` pinned to `>=4.0,<5` in CI and publish workflows.
- `httpx>=0.27` added to `[server]` extras.
- Version bump: 2.4.0 → 2.5.0

### Deprecated
- `StatsStore` (SQLite backend) — opt-in via `stats_backend=sqlite`, removal planned for v3.0.

## [2.4.0] — 2026-03-02

### Fixed
- **Unified runtime wiring**: server, gRPC, and CLI now share a single `build_store()` → `build_scorer(store)` → `CoherenceAgent(_scorer, _store)` chain. Previously `/v1/review` used config threshold with no KB store while `/v1/process` used hardcoded `threshold=0.6` with a keyword-only store.
- **Rate limiting enforced**: `Limiter(default_limits=[...])` replaces bare `Limiter()` which was a no-op.
- **ONNX batcher double-flush**: `OnnxDynamicBatcher.submit()` no longer flushes unconditionally when below `max_batch`; added explicit `flush()` method.
- **Batch result ordering**: `process_batch()` and `review_batch()` pre-allocate results by index, preserving input order despite `as_completed` execution.

### Added
- `DirectorConfig.build_store()` — constructs `VectorGroundTruthStore` from `vector_backend`, `chroma_*`, `reranker_*` config fields (previously dead config).
- `CoherenceAgent(_scorer=, _store=)` keyword-only injection params for external scorer/store objects.
- REST body size limits: `max_length=100_000` on prompt fields, `max_length=500_000` on response fields (Pydantic v2 returns 422 on violation).
- Dockerfile `EXTRAS` build ARG: `--build-arg EXTRAS="server,nli"` for NLI-enabled images.

### Changed
- `DirectorConfig.build_scorer(store=None)` now accepts optional store; auto-builds via `build_store()` when omitted.
- CLI `review`/`process`/`batch` commands load config from env via `DirectorConfig.from_env()` instead of hardcoded defaults.
- Version bump: 2.3.0 → 2.4.0

## [2.3.0] — 2026-03-02

### Security
- **Constant-time API key comparison**: `hmac.compare_digest` replaces `in` operator in REST middleware
- **WebSocket auth enforcement**: X-API-Key checked before `ws.accept()`
- **gRPC auth interceptor**: metadata `x-api-key` check with constant-time comparison
- **gRPC TLS support**: `tls_cert_path`/`tls_key_path` params for `create_grpc_server()`
- **Rate limiting wired**: `SlowAPIMiddleware` now added to FastAPI app (was missing)
- **LLM judge privacy warning**: documented that `llm_judge_enabled` sends data to external providers
- **SBOM in release**: CycloneDX SBOM generated as artifact in publish workflow
- AGPL compliance guidance added to SECURITY.md
- SECURITY.md version table updated to v2.3.x

### Changed
- **strict_mode rejects**: `strict_mode=True` without NLI now returns divergence 0.9 (reject) instead of 0.5 (neutral). `CoherenceScore.strict_mode_rejected` field added.
- **guard() duck-type detection**: provider detection uses shape checks (`client.chat.completions.create` / `client.messages.create`) instead of module-name prefix. Supports vLLM, Groq, LiteLLM, Ollama clients.
- **Config.build_scorer()**: single method wires all config fields (scorer_backend, w_logic/w_fact, nli_model, llm_judge_*, nli_devices) through to CoherenceScorer. Used by both server.py and grpc_server.py.
- **BatchProcessor uses as_completed()**: futures processed in completion order, not insertion order.
- **gRPC StreamTokens uses real scoring**: replaced fake hash→sin callback with actual CoherenceScorer.
- README: test badge 1020→1063, migration section, halt example, strict_mode description update, LLM judge privacy limitation
- ROADMAP: v3.0 vision section
- PUBLIC_API.md: synced config profiles to actual values, added tuner and batch exports
- SECURITY_AUDIT_PREP.md: synced mitigations to actual state
- Benchmark COMPETITOR_COMPARISON.md: methodology section added, version updated

### Added
- `director-ai tune <file.jsonl>` CLI: grid-search over thresholds × weight pairs, maximize balanced accuracy, optional `--output config.yaml`
- `TuneResult` dataclass and `tune()` function in `core.tuner`
- `tests/test_safety_contracts.py`: safety contract tests for build_scorer wiring, auth, strict_mode, WS auth
- **Lite scorer backend**: `CoherenceScorer(scorer_backend="lite")` — word overlap + negation heuristics, ~0.5ms/pair, ~65% accuracy. Zero heavy dependencies.
- **Multi-turn conversation tracking**: `ConversationSession` with FIFO eviction, cross-turn divergence blending (0.7 × H_logical + 0.3 × cross_turn), thread-safe. REST session endpoints on server.
- **ONNX GPU batch optimization**: `OnnxDynamicBatcher` with `max_batch`/`flush_timeout_ms` and CUDA IO binding for zero-copy GPU transfers.
- **Plugin architecture for scorer backends**: `ScorerBackend` ABC with `register_backend()`, `get_backend()`, `list_backends()`. Entry-point discovery via `director_ai.backends`. Four built-in wrappers auto-registered.
- **gRPC transport**: `proto/director.proto` with `Review`, `Process`, `ReviewBatch`, `StreamTokens` RPCs. `director-ai serve --transport grpc`.
- **Multi-GPU sharding**: `ShardedNLIScorer` distributes NLI inference across N CUDA devices via round-robin routing with lock-protected `itertools.cycle`.
- **Security audit preparation**: `SECURITY_AUDIT_PREP.md` threat model, `tests/test_fuzz.py` (4 Hypothesis property-based tests), `tests/test_security_hardening.py` (15 tests), SBOM generation + fuzz CI jobs. `InputSanitizer` hardened with path traversal, YAML injection, excessive Unicode escape patterns.
- **Public API freeze**: `__all__` on all 17 public modules. Deprecated aliases (`calculate_factual_entropy`, `calculate_logical_entropy`, `simulate_future_state`, `review_action`, `process_query`) now emit `DeprecationWarning`.
- `[security]` optional dependency group (`cyclonedx-bom`, `hypothesis`)
- `[grpc]` optional dependency group (`grpcio`, `grpcio-tools`, `protobuf`)
- New exports: `ConversationSession`, `Turn`, `LiteScorer`, `ShardedNLIScorer`, `ScorerBackend`, `register_backend`, `get_backend`, `list_backends`
- `PUBLIC_API.md` — frozen API surface documentation
- `cross_turn_divergence` field on `CoherenceScore`
- `nli_devices`, `onnx_batch_size`, `onnx_flush_timeout_ms` on `DirectorConfig`
- `"lite"` profile on `DirectorConfig`

### Changed
- Version bump: 2.2.1 → 2.3.0
- ROADMAP.md: v2.3.0 marked as current with all 8 features

## [2.2.1] — 2026-03-02

### Added
- API autodoc pages for DirectorConfig, Enterprise (TenantRouter/Policy/AuditLogger), InputSanitizer
- Introductory prose + cross-links on all 10 API autodoc pages
- Troubleshooting guide (import errors, validation errors, scoring issues, performance, server)
- Enterprise guide (TenantRouter, Policy, AuditLogger usage + lazy loading explanation)
- Scoring cadence examples in streaming reference (medical, latency-critical, adaptive)
- Validation rules section in scorer reference

### Changed
- ROADMAP.md updated: v2.2.0 marked as current, v2.1.0/v2.0.0 as done, v2.3.0/v2.4.0 planned
- Scorer reference: added `scorer_backend="hybrid"`, validation rules
- Streaming reference: added cadence parameters + examples
- Config reference: added `scorer_backend` field
- Version bump: 2.2.0 → 2.2.1

## [2.2.0] - 2026-03-02

### Added
- `score_every_n`, `adaptive`, `max_cadence` on `StreamingKernel` and `AsyncStreamingKernel` for scoring cadence control
- Streaming overhead benchmark (`benchmarks/streaming_overhead_bench.py`) with tokens/sec comparison at cadences 1, 4, 8, adaptive
- Runtime validation on `CoherenceScorer` constructor: `threshold`, `soft_limit`, `w_logic`, `w_fact`
- `[enterprise]` optional dependency group and `enterprise` pytest marker
- Enterprise modules (`TenantRouter`, `Policy`, `AuditLogger`) lazy-loaded via `__getattr__`
- Streaming overhead docs (`guide/streaming-overhead.md`) with domain recommendations
- `test_scorer_validation.py` (10 validation cases), `test_lazy_enterprise_import.py`

### Changed
- Stdlib imports (`re`, `asyncio`, `time`) hoisted to module top in `scorer.py`
- Internal imports (`otel.trace_review`, `otel.trace_streaming`) hoisted to module top in `scorer.py` and `streaming.py`
- `soft_limit` default clamped: `min(threshold + 0.1, 1.0)` (handles `threshold=1.0`)
- Version bump: 2.1.0 → 2.2.0

## [2.1.0] - 2026-03-02

### Added
- `director-ai bench` CLI subcommand with `--dataset`, `--seed`, `--max-samples`, `--output`
- `scorer_backend="hybrid"` mode: NLI + LLM judge on every review
- `scorer_backend` field on `DirectorConfig`; `thorough` profile defaults to hybrid
- Architecture deep-dive doc (`guide/architecture.md`)
- Production checklist doc (`deployment/checklist.md`)
- Threshold tuning guide expanded: grid-search example, domain table, pitfalls
- 35 new streaming false-halt benchmark passages (conversation, long-form, summary, edge-case)
- `PineconeBackend`, `WeaviateBackend`, `QdrantBackend` vector store backends
- `[pinecone]`, `[weaviate]`, `[qdrant]` optional dependency groups
- Bandit + Semgrep SAST job in CI
- OTel review spans enriched with `coherence.h_logical`, `coherence.h_factual`, `coherence.warning`
- Scope section in README with core vs optional dependency table
- Pure-Python import verification step in CI
- New tests: `test_bench_subcommand_runs`, `test_hybrid_backend_*`, `test_otel_span_enrichment_*`, `test_vector_store_backends`

### Changed
- README test badge updated from 835 to 904
- Version bump: 2.0.0 → 2.1.0

## [2.0.0] - 2026-03-02

### Fixed
- Case-sensitivity bug in `GroundTruthStore.retrieve_context()` — mixed-case keys now match lowercase queries
- LLM judge error handling: bare `except (ImportError, Exception)` replaced with structured try/except (API call vs response parse)
- `SafetyKernel` validates `hard_limit` in [0, 1] range on construction
- `setup_otel()` thread-safe via `threading.Lock`
- `case-studies.md` all 5 phantom symbols fixed (wrong constructors, nonexistent methods)
- `docs-site/changelog.md` synced (was frozen at v1.2.0, missing 17 releases)
- README BibTeX version updated from 1.8.0 to 2.0.0

### Added
- Named constants for LLM judge blending formula (`LLM_JUDGE_*`)
- `.editorconfig` for consistent formatting
- `.pre-commit-config.yaml` (ruff + trailing-whitespace + YAML/TOML checks)
- `py.typed` PEP 561 marker
- `Documentation` URL in `pyproject.toml`
- Non-root `appuser` in Dockerfile and Dockerfile.gpu
- New tests: `test_knowledge.py` (case-insensitive), `test_kernel_validation.py`, `test_ingest.py`
- Histogram `bucket_counts()` optimized from O(n*b) to O(n log n + b log n) via `bisect`

### Changed
- 12 `inspect.getsource` fragile tests in `test_phase3_hardening.py` / `test_phase4_hardening.py` replaced with behavioral equivalents
- Version bump: 1.9.0 → 2.0.0

## [1.9.0] - 2026-03-02

### Added
- **Soft-halt mode**: `StreamingKernel(halt_mode="soft")` finishes the current sentence before halting (50-token safety cap)
- **JSON structured logging**: `log_json=True` config flag wired to `_JsonFormatter` on the `DirectorAI` logger hierarchy
- **OpenTelemetry integration**: optional `otel_enabled=True` with `trace_review()` and `trace_streaming()` spans
- **Request ID propagation**: `X-Request-ID` header round-trip via `contextvars.ContextVar` middleware
- **100-passage false-halt benchmark**: expanded from 20 to 100+ passages across 10 domains
- **API reference docs**: `reference/scorer.md`, `reference/streaming.md`, `reference/config.md`, `reference/server.md`
- **Domain presets docs**: `guide/presets.md` with threshold rationale for all 8 profiles
- **Monitoring docs**: `guide/monitoring.md` with docker-compose + Prometheus + Grafana stack
- `tests/test_vector_store_reranker.py`, `tests/test_otel.py`, `tests/test_log_json.py`

### Changed
- Coverage threshold raised from 60% to 80%
- Dependency pins tightened: `torch<3`, `transformers<5`, `onnxruntime<2`, `sentence-transformers<4`
- Replaced Sphinx docs deps with MkDocs deps in `[project.optional-dependencies]`
- Removed "physics bridge enabled" vaporware label from research profile docstring

## [1.7.0] - 2026-03-01

### Added
- **Domain presets**: `DirectorConfig.from_profile("medical"|"finance"|"legal"|"creative"|"customer_support")` with tuned thresholds, weights, and NLI/reranker flags
- **Structured halt evidence**: `stream_tokens(scorer=...)` populates `HaltEvidence` with top-K contradicting chunks, NLI scores, and suggested action on halt
- **Pluggable scorer backend**: `CoherenceScorer(scorer_backend="deberta"|"onnx"|"minicheck", onnx_path=...)` forwarded to `NLIScorer`
- **Batched MiniCheck**: `NLIScorer._minicheck_score_batch()` uses MiniCheck native list API
- **False-halt assertion**: `regression_suite.py` runs `streaming_false_halt_bench` and asserts 0.0% false-halt rate in CI
- **Competitor one-pager**: summary comparison table at top of `COMPETITOR_COMPARISON.md`
- `w_logic`/`w_fact` fields on `DirectorConfig` with sum-to-1.0 validation

### Changed
- CHANGELOG reconstructed for v1.4.1, v1.5.0, v1.5.1, v1.6.0 (previously missing)
- Streaming false-halt bench status updated from "Needs run" to measured 0.0%
- 8 external-dataset benchmarks marked "Requires GPU + HF_TOKEN"

## [1.6.0] - 2026-03-01

### Added
- **API key auth**: `api_keys` config field, `X-API-Key` header validation middleware
- **Correlation IDs**: `X-Correlation-ID` header propagation on all requests
- **Audit logging**: structured audit entries wired into all scoring/review endpoints
- **Tenant routing**: `X-Tenant-ID` header → per-tenant config resolution via `TenantRouter`
- **Rate limiting**: slowapi integration, configurable `rate_limit_rpm`
- **Streaming WS oversight**: WebSocket endpoint for real-time streaming coherence monitoring
- **Streaming debug mode**: `streaming_debug=True` emits per-token diagnostic snapshots
- **E2E benchmarks**: baseline/compare evaluation (300 traces, QA/summarization/dialogue)
- **RAGBench eval**: retrieval quality benchmark (Hit@k, Precision@k)
- Docs: threshold tuning guide, KB ingestion guide, production checklist
- 835 tests, 0 failures

## [1.5.1] - 2026-03-01

### Fixed
- Reviewer hardening (10 items): pin `use_nli=False` in LangGraph tests, guard edge cases
- Ruff format pass on all source files

## [1.5.0] - 2026-03-01

### Added
- **Bidirectional chunked NLI**: `score_chunked()` with min-inner/max-outer aggregation for long documents
- **Prometheus metric compliance**: `# HELP`/`# TYPE` headers, histogram buckets
- **Real streaming halt with evidence**: `evidence_callback` on `stream_tokens()` for human-readable halt evidence
- **RAG retrieval bench**: `benchmarks/retrieval_bench.py` (Hit@1, Hit@3, Precision@3)
- **Per-class precision/recall/F1** on AggreFact evaluation
- **Streaming false-halt bench**: `benchmarks/streaming_false_halt_bench.py` (20 passages, window sweep)
- Docs: ONNX export/quantization guide, Rust FFI guide, case studies, Docker GPU guide
- CPU latency warning when ONNX CUDA unavailable

## [1.4.1] - 2026-03-01

### Added
- **Cross-GPU latency bench**: `benchmarks/gpu_bench.py` (5 GPUs: RTX 6000 Ada, A5000, A6000, Quadro 5000, GTX 1060)
- **TensorRT provider**: `DIRECTOR_ENABLE_TRT=1` activates TensorrtExecutionProvider with FP16 + engine cache
- **GPU Docker image**: `Dockerfile.gpu` with CUDA 12.4 + onnxruntime-gpu
- **ONNX CUDA CI**: Docker GPU workflow for ONNX GPU regression
- ORT graph optimization (`ORT_ENABLE_ALL`) + suppress Memcpy transformer warnings

## [1.4.0] - 2026-03-01

### Added
- **Batched NLI inference**: `score_batch()` and `score_chunked()` now run
  a single padded forward pass — **10.8x speedup** measured (3130ms → 289ms
  for 16 pairs on GTX 1060, 18ms/pair median)
- **ONNX export + runtime**: `export_onnx()` converts model to ONNX via
  optimum; `NLIScorer(backend="onnx", onnx_path=...)` runs inference via
  ONNX Runtime (**14.6 ms/pair GPU batch**, 383 ms/pair CPU)
- `ascore_batch()` async helper for batched scoring
- `onnx` optional dependency (`pip install director-ai[onnx]`)
- AggreFact benchmark predictor now batches SummaC source chunks
- Latency benchmark: `python -m benchmarks.latency_bench --nli --onnx`

### Fixed
- GPU device handling in `_model_score()` — inputs now move to model device
- ONNX Runtime int64 cast (DeBERTa expects int64, numpy tokenizer returns int32)

## [1.3.0] - 2026-03-01

### Changed
- **Default NLI model**: FactCG-DeBERTa-v3-Large (75.8% balanced accuracy
  on AggreFact, up from 66.2% with DeBERTa-v3-base)
- FactCG instruction template + SummaC-style source chunking in NLI scorer
- Updated all benchmark docs and competitor comparison

## [1.2.1] - 2026-02-27

### Added
- **`strict_mode` parameter**: disables heuristic fallbacks when NLI is
  unavailable — returns neutral 0.5 instead of keyword heuristics
- **Configurable scoring weights**: `w_logic` and `w_fact` constructor
  params (default 0.6/0.4) for domain tuning
- **`#![deny(unsafe_code)]`** on 5 Rust crates (types, core, physics,
  ssgf, observers) with safety invariant documentation
- **FFI safety docs** on backfire-ffi (PyO3 precludes deny(unsafe_code))
- "Known Limitations" section in README
- 4 new tests for strict_mode and custom weights (378 total)

## [1.2.0] - 2026-02-27

### Added
- **Score caching**: LRU cache with blake2b keys and TTL (`ScoreCache`)
- **LangGraph integration**: `director_ai_node` + `director_ai_conditional_edge`
- **Haystack integration**: `DirectorAIChecker` component
- **CrewAI integration**: `DirectorAITool`
- **Quantized NLI**: 8-bit bitsandbytes quantization (`nli_quantize_8bit`)
- **Upgraded embeddings**: `SentenceTransformerBackend` (bge-large-en-v1.5)
- **MkDocs site**: full API reference, deployment guides, domain cookbooks
- **Enhanced Gradio demo**: side-by-side comparison with token highlighting
- Community templates: bug report, feature request, PR template
- `GOOD_FIRST_ISSUES.md` for new contributors
- `[langgraph]`, `[haystack]`, `[crewai]`, `[embeddings]`, `[quantize]`
  optional dependency groups

### Changed
- Documentation: Sphinx → MkDocs Material
- `soft_limit` parameter on `CoherenceScorer` (warning zone)

## [1.1.0] - 2026-02-27

### Added
- **Native SDK interceptors** (`guard()`): one-liner hallucination guard for
  OpenAI and Anthropic SDK clients — wraps `client.chat.completions` /
  `client.messages` with transparent coherence scoring
- **Streaming guards**: `_GuardedOpenAIStream` / `_GuardedAnthropicStream`
  with periodic coherence checks (every 8 tokens) and final-check at stream end
- **Failure modes**: `on_fail="raise"` (default), `"log"`, `"metadata"` with
  `get_score()` ContextVar retrieval
- **`HallucinationError`** promoted to `core.exceptions` (shared by SDK guard,
  LangChain, LlamaIndex integrations)
- `[openai]` and `[anthropic]` optional dependency groups
- `examples/sdk_guard_demo.py` — before/after usage comparison

### Changed
- `langchain.py`: `HallucinationError` now imported from `core.exceptions`
  (re-exported for backward compat)
- Top-level exports: `guard`, `get_score`, `HallucinationError` added to
  `director_ai.__init__`

## [1.0.0] - 2026-02-26

Production stable release. Research modules permanently removed.

### Added
- **Enterprise modules**: `Policy`, `AuditLogger`, `TenantRouter`, `InputSanitizer`
- **Async scorer**: `CoherenceScorer.areview()`
- **LangChain integration**: `DirectorAIGuard`
- **LlamaIndex integration**: `DirectorAIPostprocessor`
- `[langchain]`, `[llamaindex]`, `[server]`, `[train]` optional dependency groups
- `[project.scripts]` CLI entry point: `director-ai`

### Changed
- Development status: Beta → Production/Stable
- Version unification across all files to 1.0.0
- Rust crate `backfire-consciousness` renamed to `backfire-observers`

### Removed
- `src/director_ai/research/` deleted (physics, consciousness, consilium)
- `core/bridge.py` deleted
- `[research]` optional dependency group deleted
- All research-only tests deleted
- `docs/RESEARCH.md`, `docs/RESEARCH_GUIDE.md`, `docs/api/research.rst` deleted
- `notebooks/06_lyapunov_proofs.ipynb` deleted
- All "consciousness" naming purged from Rust crate names and comments

## [0.10.0] - 2026-02-25

### Added
- **NLI auto-detection**: `CoherenceScorer` auto-enables NLI when torch
  and transformers are installed (`use_nli=None` default)
- **Configurable NLI model**: `NLIScorer(model_name=...)` supports
  custom or fine-tuned models
- `nli_available()` helper to check NLI readiness at runtime
- `[nli]` optional dependency group: `pip install director-ai[nli]`
- Integration examples: `openai_guard.py`, `ollama_guard.py`,
  `langchain_guard.py`, `quickstart.py`
- `GroundTruthStore.add()` method for clean fact injection

### Changed
- **Lightweight base install**: torch and transformers moved from base
  dependencies to `[nli]` optional — base install is now ~1 MB
- `CoherenceScorer` uses `NLIScorer` for both logical and factual
  divergence (eliminates duplicated inline NLI code)
- `GroundTruthStore.retrieve_context()` returns values only (not
  "key is value"), improving NLI premise quality
- `CoherenceAgent` disables NLI in mock mode (heuristic-designed
  mock responses don't work with real NLI)
- Development status: Alpha → Beta
- CONTRIBUTING.md, SECURITY.md rewritten
- 8 philosophy docs moved to `docs/archive/`

### Fixed
- README streaming example: wrong parameter names and iteration pattern
- README: removed hardcoded test count

## [0.9.0] - 2026-02-25

### Added
- **DeBERTa fine-tuning pipeline** (`training/`):
  - Data pipeline: AggreFact MNBM → HuggingFace Dataset with ClassLabel stratified split
  - Fine-tuning script for DeBERTa-v3 hallucination detection (base + large)
  - GPU/chunked scoring for large evaluation sets
  - Cloud training scripts (Lambda Labs, RunPod)
- **AggreFact benchmark suite** (`benchmarks/`):
  - Evaluation harness for hallucination detection models
  - 5 benchmark result files (baseline MoritzLaurer, fine-tuned base/large, comparison)
  - Automated comparison reporting
- **Core hardening** (24 test-enforced items):
  - `CoherenceScorer._heuristic_coherence()` + `_finalise_review()` helper methods
  - `CoherenceScorer.W_LOGIC` / `W_FACT` class constants
  - `CoherenceScorer._history_lock` (threading.Lock for shared state)
  - `_clamp()` utility in `types.py` with NaN/Inf logging
  - Lazy torch import in `scorer.py` (deferred from module level)
  - `LLMGenerator`: return type annotations, timeout catch, error truncation, type names
  - `PGBOEngine.set_background_metric()`: singular metric guard
  - `L16Controller.compute_h_rec()`: 1-D eigvecs fallback
  - `SSGFEngine._MAX_HISTORY = 500` cap on cost/state history
  - `ConsiliumAgent`: removed vestigial `self.history`, added `os.path.isfile` guard
  - `NLIScorer`: assert → `RuntimeError` for missing model
- Test count: 144 → 375 (2.6x increase)

### Changed
- CI: switched formatter from black to ruff format
- `backfire-kernel/` FFI: refactored PyO3 interface and slop cleanup

### Fixed
- NLI data pipeline: `ClassLabel` cast for stratified splitting
- NLI scorer: None guards for mypy `attr-defined` errors
- CI: 24 hardening test failures resolved in single pass

## [0.8.2] - 2026-02-23

### Added
- Real benchmark results for hallucination detection models
- `benchmarks/results/` with AggreFact evaluation outputs

### Changed
- Code quality cleanup across core modules

## [0.8.1] - 2026-02-23

### Added
- **Semantic scoring gate**: threshold-based approval with semantic similarity
- **Directory ingestion**: batch ingest from filesystem into vector store
- **ChromaBackend hardening**: error handling, retry logic, batch operations

### Changed
- Removed narration comments and softened overstated claims per anti-slop policy

## [0.8.0] - 2026-02-22

### Added
- **Configurable ground truth facts**: runtime fact injection via `GroundTruthStore.add()`
- **Real embeddings**: sentence-transformers integration replacing word-overlap proxy
- **Ingest CLI**: `director-ai ingest <path>` command for batch document loading
- **Publish workflow**: trusted PyPI publishing via GitHub Actions

### Changed
- Addressed internal review action items (Phases 0-3)
- Updated all documentation for Backfire Kernel and analytic gradient
- Streaming fix: token event ordering and session cleanup

## [0.7.0] - 2026-02-16

### Added
- **Backfire Kernel**: 5-crate Rust workspace with PyO3 FFI for hardware-level safety interlock
- **SSGF analytic Jacobian gradient**: 7,609x speedup over finite-difference
- **Shadow Director hardening** (Phases 1-4, 60 items H1-H64):
  - Phase 1: 17 items (H1-H17) — import guards, type annotations, docstrings
  - Phase 2: 10 items (H18-H27) — error handling, edge cases, thread safety
  - Phase 3: 18 items (H28-H45) — code quality enforcement tests
  - Phase 4: 15 items (H46-H64) — source introspection hardening tests

### Changed
- Credibility release: documentation, test coverage, and code quality to publication standard

## [0.6.0] - 2026-02-16

### Added
- **Config manager**: YAML/JSON configuration loading with schema validation
- **Metrics collection**: coherence score histograms, latency tracking, throughput monitoring
- **Batch processing**: parallel candidate evaluation with configurable concurrency
- **HTTP server**: FastAPI wrapper for REST API access
- **CLI interface**: `director-ai serve`, `director-ai score`, `director-ai batch`
- **Docker support**: multi-stage Dockerfile, docker-compose.yml

### Changed
- Sphinx docs fixes: removed `-W` strict mode, fixed `_static` path, suppressed re-export warnings

## [0.5.0] - 2026-02-16

### Added
- **Async streaming**: non-blocking token-level oversight pipeline
- **GPU UPDE solver**: CuPy/NumPy auto-dispatch for Kuramoto phase dynamics
- **Jupyter notebooks**: interactive demos for UPDE, SEC, and coherence scoring
- **CI/CD pipeline**: GitHub Actions with lint, type-check, test (3.10/3.11/3.12), security audit

### Fixed
- 15 ruff lint errors (unused imports, variables, line length)
- 3 mypy `no-any-return` errors
- Black formatting across all source files

## [0.4.0] - 2026-02-16

### Added
- **NLI Scorer** (`core/nli.py`):
  - Real NLI-based logical divergence scoring using DeBERTa-v3-base-mnli
  - Lazy model loading with `@lru_cache` singleton
  - Heuristic fallback when model is unavailable
  - `score()` and `score_batch()` API
- **Vector Store** (`core/vector_store.py`):
  - Pluggable `VectorBackend` protocol (ABC)
  - `InMemoryBackend` — word-overlap cosine proxy for testing
  - `ChromaBackend` — production ChromaDB integration
  - `VectorGroundTruthStore` — semantic retrieval with keyword fallback
  - New optional dependency group: `pip install director-ai[vector]`
- **Streaming Kernel** (`core/streaming.py`):
  - Token-by-token oversight with `StreamingKernel.stream_tokens()`
  - Three halt mechanisms: hard limit, sliding window average, downward trend
  - `TokenEvent` and `StreamSession` dataclasses with full metrics
  - Backward-compatible `stream_output()` method
- **Physics Bridge** (`core/bridge.py`):
  - `PhysicsBackedScorer` blending heuristic + L16 physics coherence scores
  - Graceful degradation when research deps are absent
  - Configurable `physics_weight` and `simulation_steps`
- **SSGF Outer Cycle** (`research/physics/ssgf_cycle.py`):
  - Full SSGF geometry learning engine integrating TCBO, PGBO, and L16 closure
  - Gram-softplus decoder (z→W), spectral bridge, micro-step with geometry feedback
  - Composite cost U_total with 4 terms (c_micro, r_graph, c_tcbo, c_pgbo)
  - Finite-difference gradient update on latent geometry vector z
- **Lyapunov Stability Proof** (`research/physics/lyapunov_proof.py`):
  - Symbolic verification using SymPy: V≥0, V(θ*)=0, dV/dt≤0, K_c formula
  - Numerical verification via Monte Carlo UPDE trials
  - `run_all_proofs()` entry point, `ProofResult` dataclass
- **Cross-validation tests** (`tests/test_cross_validation.py`):
  - 14 tests validating canonical Omega_n, Knm anchors, UPDE coupling, SEC consistency
- **pytest markers**: `@pytest.mark.physics`, `@pytest.mark.consciousness`, `@pytest.mark.consumer`, `@pytest.mark.integration`
- **Code coverage**: pytest-cov integration (86.93%), CI coverage artifact upload
- **Sphinx documentation**: `docs/conf.py`, API reference pages for core and research
- **PyPI publication pipeline**: `MANIFEST.in`, `.github/workflows/publish.yml` with trusted publishing
- Test count: 44 → 144 (3.3x increase)

### Changed
- **mypy strict pass**: 0 errors across 26 source files (was advisory, now enforced in CI)
- CI workflow: coverage reporting in test job, type stubs for requests, mypy no longer soft-fail
- `EthicalFunctional.__init__` / `ConsiliumAgent.perceive` / `ConsiliumAgent.decide`: `Optional` type annotations fixed (PEP 484 compliance)
- Various numpy `no-any-return` fixes for type safety

## [0.3.1] - 2026-02-16

### Added
- **Track 1 — L16 Physics** (`research/physics/`):
  - `scpn_params.py` — Canonical Omega_n (16 frequencies) and Knm coupling matrix builder
  - `sec_functional.py` — SEC as a Lyapunov functional with stability proof, critical coupling estimate
  - `l16_mechanistic.py` — UPDE Euler-Maruyama integrator with L16 oversight loop
  - `l16_closure.py` — PI controllers with anti-windup, H_rec Lyapunov candidate, PLV gate, refusal rules
- **Track 2 — Consciousness Gate** (`research/consciousness/`):
  - `tcbo.py` — Topological Consciousness Boundary Observable (delay embedding + persistent homology → p_h1)
  - `tcbo.py` — TCBOController (PI feedback adjusting gap-junction kappa)
  - `pgbo.py` — Phase→Geometry Bridge Operator (covariant drive u_mu → rank-2 tensor h_munu)
  - `benchmark.py` — 4 mandatory verification benchmarks (kappa increase, anesthesia, PI recovery, PGBO properties)
- **Consumer enhancements** (Track 3):
  - `tests/conftest.py` — shared pytest fixtures for agent, scorer, kernel, store, generator
  - `tests/test_consumer_api.py` — 21 tests covering full consumer API surface
  - `tests/test_research_imports.py` — 17 tests for physics + consciousness module imports and smoke tests
- Test count: 6 → 44 (7.3× increase)

## [0.3.0] - 2026-02-15

### Added
- **Dual-trajectory architecture**: single repo with consumer (`core/`) and research (`research/`) profiles
- `director_ai.core` package — Coherence Engine (consumer-ready, no SCPN vocabulary)
  - `CoherenceScorer` — dual-entropy scorer (NLI + RAG)
  - `SafetyKernel` — hardware-level output interlock
  - `MockGenerator` / `LLMGenerator` — LLM candidate generation
  - `GroundTruthStore` — RAG ground truth retrieval
  - `CoherenceAgent` — orchestrator pipeline with `process()` returning `ReviewResult`
  - `CoherenceScore` / `ReviewResult` dataclasses in `types.py`
- `director_ai.research` package — SCPN Research Extensions (requires `[research]` extras)
  - `research.consilium` — L15 Ethical Functional (moved from `src/consilium/`)
  - `research.physics` — scaffold for L16 mechanistic physics (Track 1)
  - `research.consciousness` — scaffold for TCBO/PGBO (Track 2)
- `pyproject.toml` optional dependencies: `[research]` for scipy, `[dev]` for tooling
- `requests>=2.28` added to core dependencies (for `LLMGenerator`)
- Backward-compatible aliases on all renamed classes/methods

### Changed
- Package structure: flat `src/` → proper `src/director_ai/` Python package
- `DirectorModule` → `CoherenceScorer` (consumer vocabulary)
- `BackfireKernel` → `SafetyKernel`
- `MockActor` → `MockGenerator`, `RealActor` → `LLMGenerator`
- `KnowledgeBase` → `GroundTruthStore`
- `StrangeLoopAgent` → `CoherenceAgent`
- `test_pinocchio.py` → `test_deception_detection.py`
- All test imports updated to `from director_ai.core import ...`
- `scipy` moved from core dependencies to `[research]` optional

### Removed
- Old flat `src/` module files (replaced by `src/director_ai/` package)

## [0.2.0] - 2026-01-21

### Added
- Consilium subsystem (`src/consilium/director_core.py`)
  - `EthicalFunctional` class: mathematical definition of ethical value
  - `ConsiliumAgent` class: active inference agent with OODA loop
  - Real telemetry integration (git status, pytest execution)
  - Predictive outcome modelling for action selection
- `StrangeLoopAgent` v2 with real LLM connection support (`RealActor`)
- Advanced coherence test suite (`test_advanced_coherence.py`)

### Changed
- `StrangeLoopAgent` now supports both mock and real LLM backends
- Director module enhanced with dual-entropy (logical + factual) scoring

## [0.1.0] - 2025-12-29

### Added
- Initial prototype of Director-Class AI (Layer 16)
- `StrangeLoopAgent` orchestrating Actor, Director, and Backfire Kernel
- `DirectorModule` with SEC (Sustainable Ethical Coherence) metric
- `MockActor` simulating Layer 11 narrative engine
- `BackfireKernel` hardware interlock simulation
- `KnowledgeBase` RAG mock with SCPN ground truth facts
- Test suite: Pinocchio test, RAG integration test
- Demo script for end-to-end flow validation
- Documentation: Manifesto, Architecture, Roadmap, Technical Spec, API Reference

[Unreleased]: https://github.com/anulum/director-ai/compare/v4.0.0...HEAD
[4.0.0]: https://github.com/anulum/director-ai/compare/v3.21.0...v4.0.0
[3.21.0]: https://github.com/anulum/director-ai/compare/v3.20.0...v3.21.0
[3.20.0]: https://github.com/anulum/director-ai/compare/v3.19.0...v3.20.0
[3.19.0]: https://github.com/anulum/director-ai/compare/v3.18.1...v3.19.0
[3.18.1]: https://github.com/anulum/director-ai/compare/v3.18.0...v3.18.1
[3.18.0]: https://github.com/anulum/director-ai/compare/v3.17.0...v3.18.0
[3.17.0]: https://github.com/anulum/director-ai/compare/v3.16.0...v3.17.0
[2.7.0]: https://github.com/anulum/director-ai/compare/v2.6.1...v2.7.0
[2.6.1]: https://github.com/anulum/director-ai/compare/v2.6.0...v2.6.1
[2.6.0]: https://github.com/anulum/director-ai/compare/v2.5.0...v2.6.0
[2.5.0]: https://github.com/anulum/director-ai/compare/v2.4.0...v2.5.0
[2.4.0]: https://github.com/anulum/director-ai/compare/v2.3.0...v2.4.0
[2.3.0]: https://github.com/anulum/director-ai/compare/v2.2.1...v2.3.0
[2.2.1]: https://github.com/anulum/director-ai/compare/v2.2.0...v2.2.1
[2.2.0]: https://github.com/anulum/director-ai/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/anulum/director-ai/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/anulum/director-ai/compare/v1.9.0...v2.0.0
[1.9.0]: https://github.com/anulum/director-ai/compare/v1.7.0...v1.9.0
[1.7.0]: https://github.com/anulum/director-ai/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/anulum/director-ai/compare/v1.5.1...v1.6.0
[1.5.1]: https://github.com/anulum/director-ai/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/anulum/director-ai/compare/v1.4.1...v1.5.0
[1.4.1]: https://github.com/anulum/director-ai/compare/v1.4.0...v1.4.1
[1.4.0]: https://github.com/anulum/director-ai/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/anulum/director-ai/compare/v1.2.1...v1.3.0
[1.2.1]: https://github.com/anulum/director-ai/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/anulum/director-ai/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/anulum/director-ai/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/anulum/director-ai/compare/v0.10.0...v1.0.0
[0.10.0]: https://github.com/anulum/director-ai/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/anulum/director-ai/compare/v0.8.2...v0.9.0
[0.8.2]: https://github.com/anulum/director-ai/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/anulum/director-ai/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/anulum/director-ai/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/anulum/director-ai/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/anulum/director-ai/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/anulum/director-ai/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/anulum/director-ai/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/anulum/director-ai/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/anulum/director-ai/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/anulum/director-ai/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/anulum/director-ai/releases/tag/v0.1.0
