-- SPDX-License-Identifier: Apache-2.0
-- Commercial licence available
-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
-- © Code 2020–2026 Miroslav Šotek. All rights reserved.
-- ORCID: 0009-0009-3560-0851
-- Contact: www.anulum.li | protoscience@anulum.li
-- Director-Class AI — HaltMonitor core model

/-!
# HaltMonitor core model

A minimal, self-contained model of the `stream_output` loop in
`src/director_ai/core/runtime/kernel.py`. The Python loop consumes a
token generator, queries a coherence callback for each token, and
halts if the returned score drops below `hard_limit`.

The model takes a list of scored tokens. Its recursion stops at the
first failing item and returns the prefix accumulated before that item.
`HaltMonitor.Properties` proves that a fully emitted stream preserves
the input's token order, that every score in such a stream meets the
threshold, and that a failing score forces a halted result.

The model assumes the scores are already available. The proof scope
is the threshold comparison over exact rationals.
-/

namespace HaltMonitor

/-- A string token, matching the Python streaming API. -/
abbrev Token := String

/-- A rational coherence score with exact, decidable threshold comparisons. -/
abbrev Score := Rat

/-- Input item: a token with its scorer output. -/
abbrev Item := Token × Score

/-- The result of running the HaltMonitor on a stream.

`emitted ts` means the monitor walked the entire input and every
token's score was `≥ hard_limit`, so `ts` is exactly the input
token list.

`halted ts` means the monitor emitted the prefix `ts` and then hit
a token whose score was `< hard_limit`. The failing token is NOT
present in `ts`, matching the Python behaviour where the halt
message is returned instead of the offending token.
-/
inductive Output where
  /-- All scores meet the threshold. The result carries every token in order. -/
  | emitted : List Token → Output
  /-- A score falls below the threshold. The result carries the preceding prefix. -/
  | halted  : List Token → Output
  deriving DecidableEq, Repr

/-- Run the HaltMonitor on a list of `(token, score)` items.

Mirrors `stream_output` line-by-line:
`current_score < self.hard_limit` → halt.
-/
def run (hardLimit : Score) : List Item → Output
  | [] => Output.emitted []
  | (tok, score) :: rest =>
    if score < hardLimit then
      Output.halted []
    else
      match run hardLimit rest with
      | Output.emitted toks => Output.emitted (tok :: toks)
      | Output.halted toks => Output.halted (tok :: toks)

/-- Project an `Output` to the emitted token list regardless of
outcome. Useful in proofs about the emitted prefix. -/
def Output.tokens : Output → List Token
  | Output.emitted ts => ts
  | Output.halted ts => ts

/-- Predicate: the output is an `emitted` result. -/
def Output.isEmitted : Output → Bool
  | Output.emitted _ => true
  | Output.halted _ => false

/-- Any input item's score passes the threshold. -/
def Item.passes (hardLimit : Score) (it : Item) : Prop :=
  ¬ (it.2 < hardLimit)

/-- Decide whether the item's rational score meets the supplied threshold. -/
instance (hardLimit : Score) (it : Item) :
    Decidable (Item.passes hardLimit it) := by
  unfold Item.passes
  infer_instance

end HaltMonitor
