// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — scoring response middleware

// Package scoring also holds the middleware that scores each assistant
// response before the gateway returns it.
package scoring

import (
	"bytes"
	"context"
	"encoding/json"
	"log"
	"math"
	"net/http"
	"strconv"
	"strings"
	"time"

	directorv1 "github.com/anulum/director-ai/gateway/proto/director/v1"
)

// Scorer is the subset of Client methods the middleware depends on.
// Extracted so tests can inject a stub without wiring gRPC.
type Scorer interface {
	// ScoreClaim scores claim against documents for tenantID and returns the
	// verdict and the server's latency in milliseconds.
	ScoreClaim(
		ctx context.Context,
		claim string,
		documents []string,
		tenantID, requestID string,
		threshold float32,
	) (*directorv1.CoherenceVerdict, int64, error)
}

// UnscoredHeader marks a response the gateway forwarded without scoring;
// its value says why ("stream").
const UnscoredHeader = "X-Coherence-Unscored"

// Middleware runs ScoreClaim against the assistant response once the
// upstream handler returns. The verdict is attached to the response
// headers. A streamed response cannot be scored here, so by default it
// is refused with 406; a scoring failure is refused with 503 unless
// FailOpen is set.
type Middleware struct {
	// Scorer scores each claim; nil turns the middleware off.
	Scorer Scorer
	// Timeout bounds each scoring call; zero or less means 2 s.
	Timeout time.Duration
	// ThresholdHeader, when set, lets clients send a threshold per
	// request in this HTTP header (e.g. "X-Coherence-Threshold"). The
	// scoring server applies the stricter of it and its own, so a client
	// can only tighten. A value that is not a number in (0, 1] is
	// refused with 400 bad_threshold. An empty string reads no header.
	ThresholdHeader string
	// PassthroughStreams forwards a streamed response unscored, stamped
	// with UnscoredHeader. When false, the default, it is refused with
	// 406 stream_scoring_unavailable.
	PassthroughStreams bool
	// FailOpen forwards the unscored response with X-Coherence-Error when
	// scoring fails. When false, the default, the gateway answers 503
	// scoring_unavailable and sends none of the upstream body.
	FailOpen bool
	// Outcomes counts each refusal and each unscored forward by reason.
	// Nil counts nothing.
	Outcomes *Outcomes
	// Tenant returns the tenant the request's API key is bound to, which
	// is sent with the claim. The client's ``X-Tenant-ID`` header is never
	// sent: authentication has already refused one it cannot confirm. Nil
	// sends no tenant.
	Tenant func(*http.Request) string
}

// Handler wraps next with post-response scoring. The middleware
// buffers the upstream response so it can read the assistant message,
// calls ScoreClaim with it, and either:
//
//   - adds X-Coherence-Score and X-Coherence-Halted headers and
//     forwards the body unchanged (halted=false), or
//   - rewrites the response as 422 JSON (halted=true), signalling a
//     hallucination.
//
// A malformed threshold header gets 400 before the upstream is called.
// A stream, asked for by the Accept header or answered as
// text/event-stream, gets 406 or is forwarded unscored, by
// PassthroughStreams. A scoring failure gets 503 or is forwarded
// unscored, by FailOpen.
//
// A zero-value Middleware returns next unchanged. Use Enabled to check
// that a scorer was supplied before wiring.
func (m *Middleware) Handler(next http.Handler) http.Handler {
	if !m.Enabled() {
		return next
	}
	timeout := m.Timeout
	if timeout <= 0 {
		timeout = 2 * time.Second
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		threshold, ok := parseThresholdHeader(r, m.ThresholdHeader)
		if !ok {
			m.refuse(w, http.StatusBadRequest, ReasonBadThreshold,
				m.ThresholdHeader+" must be a number in (0, 1]")
			return
		}
		if wantsStream(r) {
			if !m.PassthroughStreams {
				m.refuse(w, http.StatusNotAcceptable, ReasonStreamRefused, streamRefusal)
				return
			}
			m.Outcomes.Inc(ReasonStreamPassthrough)
			w.Header().Set(UnscoredHeader, "stream")
			next.ServeHTTP(w, r)
			return
		}
		rec := &bufferRecorder{header: http.Header{}}
		next.ServeHTTP(rec, r)
		// A body that asked for "stream": true is answered as an event
		// stream even without the Accept header; it cannot be scored
		// either, and its body is never forwarded when refused.
		if rec.status < 400 && isEventStream(rec.header) {
			if !m.PassthroughStreams {
				m.refuse(w, http.StatusNotAcceptable, ReasonStreamRefused, streamRefusal)
				return
			}
			m.Outcomes.Inc(ReasonStreamPassthrough)
			w.Header().Set(UnscoredHeader, "stream")
			rec.flushTo(w)
			return
		}
		// Surface the upstream body verbatim whenever we cannot
		// inspect it — e.g. an error status or an unexpected
		// content type.
		if rec.status >= 400 || !looksLikeChatCompletion(rec.header) {
			rec.flushTo(w)
			return
		}
		claim := extractAssistantContent(rec.body.Bytes())
		if claim == "" {
			rec.flushTo(w)
			return
		}
		ctx, cancel := context.WithTimeout(r.Context(), timeout)
		defer cancel()
		verdict, _, err := m.Scorer.ScoreClaim(
			ctx,
			claim,
			nil,
			m.tenantOf(r),
			r.Header.Get("X-Request-ID"),
			threshold,
		)
		if err != nil {
			log.Printf("scoring request failed: %v", err)
			if !m.FailOpen {
				m.refuse(w, http.StatusServiceUnavailable, ReasonScoringRefused, "scoring unavailable")
				return
			}
			// Fail-open was chosen explicitly: forward the unscored
			// response; a client must observe X-Coherence-Error.
			m.Outcomes.Inc(ReasonScoringFailOpen)
			w.Header().Set("X-Coherence-Error", "scoring unavailable")
			rec.flushTo(w)
			return
		}
		w.Header().Set(
			"X-Coherence-Score",
			strconv.FormatFloat(float64(verdict.GetScore()), 'f', 4, 64),
		)
		if verdict.GetHalted() {
			w.Header().Set("X-Coherence-Halted", "true")
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnprocessableEntity)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"error": map[string]any{
					"type":    "hallucination_detected",
					"message": firstNonEmpty(verdict.GetMessage(), "coherence below threshold"),
					"score":   verdict.GetScore(),
				},
			})
			return
		}
		w.Header().Set("X-Coherence-Halted", "false")
		rec.flushTo(w)
	})
}

// tenantOf returns the bound tenant of r, or "" without a Tenant function.
func (m *Middleware) tenantOf(r *http.Request) string {
	if m.Tenant == nil {
		return ""
	}
	return m.Tenant(r)
}

// streamRefusal is the message of a refused stream.
const streamRefusal = "a streamed response cannot be scored by this gateway"

// refuse answers the request with status and a JSON error of type reason,
// and counts the refusal.
func (m *Middleware) refuse(w http.ResponseWriter, status int, reason, message string) {
	m.Outcomes.Inc(reason)
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{"type": reason, "message": message},
	})
}

// Enabled reports whether the middleware is wired to a real scorer.
func (m *Middleware) Enabled() bool {
	return m != nil && m.Scorer != nil
}

// bufferRecorder captures the full response so the middleware can
// re-emit it conditionally. The recorder only buffers when the
// upstream produces a bounded body; streaming requests take a
// separate path.
type bufferRecorder struct {
	header http.Header
	body   bytes.Buffer
	status int
}

// Header returns the buffered response's header.
func (r *bufferRecorder) Header() http.Header { return r.header }

// WriteHeader records the first status code written.
func (r *bufferRecorder) WriteHeader(code int) {
	if r.status == 0 {
		r.status = code
	}
}

// Write buffers p, recording 200 if no status was written.
func (r *bufferRecorder) Write(p []byte) (int, error) {
	if r.status == 0 {
		r.status = http.StatusOK
	}
	return r.body.Write(p)
}

// flushTo writes the buffered header, status and body to w.
func (r *bufferRecorder) flushTo(w http.ResponseWriter) {
	for k, values := range r.header {
		for _, v := range values {
			w.Header().Add(k, v)
		}
	}
	if r.status == 0 {
		r.status = http.StatusOK
	}
	w.WriteHeader(r.status)
	_, _ = w.Write(r.body.Bytes())
}

// wantsStream reports whether a POST asks for an event stream in its Accept
// header.
func wantsStream(r *http.Request) bool {
	if r.Method != http.MethodPost {
		return false
	}
	accept := r.Header.Get("Accept")
	return strings.Contains(strings.ToLower(accept), "text/event-stream")
}

// isEventStream reports whether the response is an event stream.
func isEventStream(header http.Header) bool {
	return strings.Contains(strings.ToLower(header.Get("Content-Type")), "text/event-stream")
}

// looksLikeChatCompletion reports whether the response is JSON.
func looksLikeChatCompletion(header http.Header) bool {
	return strings.Contains(strings.ToLower(header.Get("Content-Type")), "application/json")
}

// chatCompletion is a minimal subset of the OpenAI response shape —
// only the fields we need to pull the assistant text out.
type chatCompletion struct {
	// Choices are the completion's alternatives; only their messages are read.
	Choices []struct {
		Message struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
}

// extractAssistantContent returns the first non-empty assistant message of a
// chat completion, or "" when the body is not one.
func extractAssistantContent(body []byte) string {
	var payload chatCompletion
	if err := json.Unmarshal(body, &payload); err != nil {
		return ""
	}
	for _, c := range payload.Choices {
		if c.Message.Role == "assistant" && c.Message.Content != "" {
			return c.Message.Content
		}
	}
	return ""
}

// parseThresholdHeader returns the threshold the request asks for, 0 when
// it asks for none, and false when the header is not a number in (0, 1].
func parseThresholdHeader(r *http.Request, headerName string) (float32, bool) {
	if headerName == "" {
		return 0, true
	}
	raw := r.Header.Get(headerName)
	if raw == "" {
		return 0, true
	}
	f, err := strconv.ParseFloat(raw, 64)
	// NaN fails every comparison, so it is refused by name; an infinity is
	// out of range.
	if err != nil || math.IsNaN(f) || f <= 0 || f > 1 {
		return 0, false
	}
	return float32(f), true
}

// firstNonEmpty returns the first non-empty value, or "".
func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}
