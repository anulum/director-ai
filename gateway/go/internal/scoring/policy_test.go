// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — thresholds, streams and scoring failures refuse by default

package scoring

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	directorv1 "github.com/anulum/director-ai/gateway/proto/director/v1"
)

// policyScorer records the threshold it was asked for and returns its
// verdict or error.
type policyScorer struct {
	calls     int
	threshold float32
	err       error
}

// ScoreClaim records threshold and returns the error, or approves at 0.9.
func (s *policyScorer) ScoreClaim(
	_ context.Context, _ string, _ []string, _, _ string, threshold float32,
) (*directorv1.CoherenceVerdict, int64, error) {
	s.calls++
	s.threshold = threshold
	if s.err != nil {
		return nil, 0, s.err
	}
	return &directorv1.CoherenceVerdict{Score: 0.9}, 1, nil
}

// upstreamCounter answers with a chat completion, or an event stream, and
// counts its calls.
type upstreamCounter struct {
	calls  int
	stream bool
}

// ServeHTTP counts the call and answers the completion or the stream.
func (u *upstreamCounter) ServeHTTP(w http.ResponseWriter, _ *http.Request) {
	u.calls++
	if u.stream {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: The sky is green.\n\n"))
		return
	}
	chatResponse(w, http.StatusOK, "The sky is green.")
}

// serve runs one request through m wrapped around up.
func serve(m *Middleware, up *upstreamCounter, header http.Header) *httptest.ResponseRecorder {
	r := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{}`))
	for k, values := range header {
		for _, v := range values {
			r.Header.Add(k, v)
		}
	}
	w := httptest.NewRecorder()
	m.Handler(up).ServeHTTP(w, r)
	return w
}

// errorType returns the type of a JSON error body.
func errorType(t *testing.T, body *bytes.Buffer) string {
	t.Helper()
	var payload struct {
		Error struct {
			Type string `json:"type"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body.Bytes(), &payload); err != nil {
		t.Fatalf("error body is not JSON: %q", body.String())
	}
	return payload.Error.Type
}

// TestThreshold_MalformedHeaderIsRefused checks that a threshold header that
// is not a number in (0, 1] gets 400 bad_threshold before the upstream, and
// is counted.
func TestThreshold_MalformedHeaderIsRefused(t *testing.T) {
	for _, raw := range []string{"abc", "NaN", "Inf", "-Inf", "0", "-0.5", "1.5", "0.7x"} {
		scorer := &policyScorer{}
		up := &upstreamCounter{}
		outcomes := NewOutcomes()
		m := &Middleware{Scorer: scorer, ThresholdHeader: "X-Coherence-Threshold", Outcomes: outcomes}
		w := serve(m, up, http.Header{"X-Coherence-Threshold": {raw}})
		if w.Code != http.StatusBadRequest || errorType(t, w.Body) != ReasonBadThreshold {
			t.Fatalf("%q: status %d body %s; want 400 bad_threshold", raw, w.Code, w.Body)
		}
		if up.calls != 0 || scorer.calls != 0 {
			t.Fatalf("%q: upstream %d, scorer %d calls; want none", raw, up.calls, scorer.calls)
		}
		if outcomes.Count(ReasonBadThreshold) != 1 {
			t.Fatalf("%q: refusal not counted", raw)
		}
	}
}

// TestThreshold_ValidHeaderIsSentToTheScorer checks that a valid threshold,
// 1 included, reaches the scorer, and that no header sends none.
func TestThreshold_ValidHeaderIsSentToTheScorer(t *testing.T) {
	for raw, want := range map[string]float32{"0.72": 0.72, "1": 1, "0.05": 0.05} {
		scorer := &policyScorer{}
		m := &Middleware{Scorer: scorer, ThresholdHeader: "X-Coherence-Threshold"}
		w := serve(m, &upstreamCounter{}, http.Header{"X-Coherence-Threshold": {raw}})
		if w.Code != http.StatusOK || scorer.threshold != want {
			t.Fatalf("%q: status %d, threshold %v; want 200 and %v", raw, w.Code, scorer.threshold, want)
		}
	}
	scorer := &policyScorer{}
	m := &Middleware{Scorer: scorer, ThresholdHeader: "X-Coherence-Threshold"}
	if w := serve(m, &upstreamCounter{}, nil); w.Code != http.StatusOK || scorer.threshold != 0 {
		t.Fatalf("no header: status %d, threshold %v; want 200 and none", w.Code, scorer.threshold)
	}
}

// TestStream_AcceptHeaderIsRefusedByDefault checks that a stream asked for in
// Accept gets 406 before the upstream, and is counted.
func TestStream_AcceptHeaderIsRefusedByDefault(t *testing.T) {
	up := &upstreamCounter{stream: true}
	outcomes := NewOutcomes()
	m := &Middleware{Scorer: &policyScorer{}, Outcomes: outcomes}
	w := serve(m, up, http.Header{"Accept": {"text/event-stream"}})
	if w.Code != http.StatusNotAcceptable || errorType(t, w.Body) != ReasonStreamRefused {
		t.Fatalf("status %d body %s; want 406 stream_scoring_unavailable", w.Code, w.Body)
	}
	if up.calls != 0 || outcomes.Count(ReasonStreamRefused) != 1 {
		t.Fatalf("upstream %d calls, counted %d; want none and 1", up.calls, outcomes.Count(ReasonStreamRefused))
	}
}

// TestStream_StreamedAnswerIsRefusedByDefault checks that an answer streamed
// without the Accept header gets 406 and none of its body.
func TestStream_StreamedAnswerIsRefusedByDefault(t *testing.T) {
	up := &upstreamCounter{stream: true}
	outcomes := NewOutcomes()
	m := &Middleware{Scorer: &policyScorer{}, Outcomes: outcomes}
	w := serve(m, up, nil)
	if w.Code != http.StatusNotAcceptable || strings.Contains(w.Body.String(), "green") {
		t.Fatalf("status %d body %s; want 406 and no upstream body", w.Code, w.Body)
	}
	if outcomes.Count(ReasonStreamRefused) != 1 {
		t.Fatal("refusal not counted")
	}
}

// TestStream_PassthroughIsStampedAndCounted checks that, with passthrough set,
// both kinds of stream are forwarded unscored, stamped and counted.
func TestStream_PassthroughIsStampedAndCounted(t *testing.T) {
	for _, accept := range []string{"text/event-stream", ""} {
		up := &upstreamCounter{stream: true}
		outcomes := NewOutcomes()
		scorer := &policyScorer{}
		m := &Middleware{Scorer: scorer, PassthroughStreams: true, Outcomes: outcomes}
		header := http.Header{}
		if accept != "" {
			header.Set("Accept", accept)
		}
		w := serve(m, up, header)
		if w.Code != http.StatusOK || w.Header().Get(UnscoredHeader) != "stream" {
			t.Fatalf("Accept %q: status %d, %s %q; want 200 and stream", accept, w.Code, UnscoredHeader, w.Header().Get(UnscoredHeader))
		}
		if !strings.Contains(w.Body.String(), "green") || scorer.calls != 0 {
			t.Fatalf("Accept %q: body %q, scorer calls %d; want the stream unscored", accept, w.Body, scorer.calls)
		}
		if outcomes.Count(ReasonStreamPassthrough) != 1 {
			t.Fatalf("Accept %q: passthrough not counted", accept)
		}
	}
}

// TestFailure_ScoringErrorFailsClosedByDefault checks that a scoring error
// gets 503 scoring_unavailable with no upstream body, counted as a refusal.
func TestFailure_ScoringErrorFailsClosedByDefault(t *testing.T) {
	outcomes := NewOutcomes()
	m := &Middleware{Scorer: &policyScorer{err: errors.New("down")}, Outcomes: outcomes}
	w := serve(m, &upstreamCounter{}, nil)
	if w.Code != http.StatusServiceUnavailable || errorType(t, w.Body) != ReasonScoringRefused {
		t.Fatalf("status %d body %s; want 503 scoring_unavailable", w.Code, w.Body)
	}
	if strings.Contains(w.Body.String(), "green") {
		t.Fatalf("the upstream body leaked: %s", w.Body)
	}
	if outcomes.Count(ReasonScoringRefused) != 1 || outcomes.Count(ReasonScoringFailOpen) != 0 {
		t.Fatal("the refusal must be counted, and as a refusal")
	}
}

// TestFailure_FailOpenForwardsAndCounts checks that, failing open, a scoring
// error forwards the answer with X-Coherence-Error and is counted.
func TestFailure_FailOpenForwardsAndCounts(t *testing.T) {
	outcomes := NewOutcomes()
	m := &Middleware{Scorer: &policyScorer{err: errors.New("down")}, FailOpen: true, Outcomes: outcomes}
	w := serve(m, &upstreamCounter{}, nil)
	if w.Code != http.StatusOK || w.Header().Get("X-Coherence-Error") != "scoring unavailable" {
		t.Fatalf("status %d, X-Coherence-Error %q; want 200 and the error header", w.Code, w.Header().Get("X-Coherence-Error"))
	}
	if !strings.Contains(w.Body.String(), "green") || outcomes.Count(ReasonScoringFailOpen) != 1 {
		t.Fatalf("body %s, counted %d; want the upstream body and one count", w.Body, outcomes.Count(ReasonScoringFailOpen))
	}
}

// TestOutcomes_NilCountsNothing checks that a nil Outcomes is safe and counts
// nothing.
func TestOutcomes_NilCountsNothing(t *testing.T) {
	var o *Outcomes
	o.Inc(ReasonBadThreshold)
	if o.Count(ReasonBadThreshold) != 0 {
		t.Fatal("a nil Outcomes must count nothing")
	}
}

// TestOutcomes_PrometheusListsEveryReason checks that every reason is written,
// zero or not, under the counter's TYPE line.
func TestOutcomes_PrometheusListsEveryReason(t *testing.T) {
	o := NewOutcomes()
	o.Inc(ReasonScoringRefused)
	o.Inc(ReasonScoringRefused)
	var out bytes.Buffer
	if err := o.WritePrometheus(&out); err != nil {
		t.Fatal(err)
	}
	text := out.String()
	if !strings.Contains(text, "# TYPE "+OutcomesMetric+" counter\n") {
		t.Fatalf("no TYPE line: %s", text)
	}
	for _, reason := range Reasons() {
		want := 0
		if reason == ReasonScoringRefused {
			want = 2
		}
		line := OutcomesMetric + `{reason="` + reason + `"} ` + strconv.Itoa(want) + "\n"
		if !strings.Contains(text, line) {
			t.Fatalf("missing %q in:\n%s", line, text)
		}
	}
}
