// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — counts of the scoring middleware's refusals and unscored forwards

// Package scoring also counts the middleware's refusals and unscored
// forwards, for /metrics.
package scoring

import (
	"fmt"
	"io"
	"sync"
)

// The reasons the middleware counts: one per refusal, and one per
// response it forwards unscored.
const (
	// ReasonBadThreshold counts 400s for a malformed threshold header.
	ReasonBadThreshold = "bad_threshold"
	// ReasonStreamRefused counts 406s for streams.
	ReasonStreamRefused = "stream_scoring_unavailable"
	// ReasonStreamPassthrough counts streams forwarded unscored.
	ReasonStreamPassthrough = "stream_passthrough_unscored"
	// ReasonScoringRefused counts 503s for scoring failures.
	ReasonScoringRefused = "scoring_unavailable"
	// ReasonScoringFailOpen counts responses forwarded unscored after a
	// scoring failure.
	ReasonScoringFailOpen = "scoring_failed_open"
)

// OutcomesMetric is the Prometheus counter the outcomes are written as.
const OutcomesMetric = "director_gateway_scoring_outcomes_total"

// Reasons returns every reason the middleware counts, in a fixed order.
func Reasons() []string {
	return []string{
		ReasonBadThreshold,
		ReasonStreamRefused,
		ReasonStreamPassthrough,
		ReasonScoringRefused,
		ReasonScoringFailOpen,
	}
}

// Outcomes counts the middleware's refusals and unscored forwards by
// reason, so an operator sees how often each path is taken. It is safe
// for concurrent use, and a nil *Outcomes counts nothing.
type Outcomes struct {
	mu     sync.Mutex
	counts map[string]uint64
}

// NewOutcomes returns an Outcomes with every count at zero.
func NewOutcomes() *Outcomes {
	return &Outcomes{counts: map[string]uint64{}}
}

// Inc adds one to the count of reason.
func (o *Outcomes) Inc(reason string) {
	if o == nil {
		return
	}
	o.mu.Lock()
	o.counts[reason]++
	o.mu.Unlock()
}

// Count returns the count of reason.
func (o *Outcomes) Count(reason string) uint64 {
	if o == nil {
		return 0
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.counts[reason]
}

// WritePrometheus writes every reason's count, zero or not, as the
// OutcomesMetric counter in the Prometheus text format.
func (o *Outcomes) WritePrometheus(w io.Writer) error {
	if _, err := fmt.Fprintf(w,
		"# HELP %s Requests the scoring middleware refused or forwarded unscored, by reason.\n"+
			"# TYPE %s counter\n", OutcomesMetric, OutcomesMetric); err != nil {
		return err
	}
	for _, reason := range Reasons() {
		if _, err := fmt.Fprintf(w, "%s{reason=%q} %d\n", OutcomesMetric, reason, o.Count(reason)); err != nil {
			return err
		}
	}
	return nil
}
