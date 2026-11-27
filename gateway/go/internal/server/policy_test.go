// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — the assembled gateway refuses by default and counts each path

package server

import (
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"google.golang.org/grpc"

	"github.com/anulum/director-ai/gateway/internal/audit"
	"github.com/anulum/director-ai/gateway/internal/config"
)

// failingScoringAddr serves gRPC with no scoring service, so every
// ScoreClaim fails with Unimplemented.
func failingScoringAddr(t *testing.T) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	rpc := grpc.NewServer()
	go func() { _ = rpc.Serve(lis) }()
	t.Cleanup(rpc.Stop)
	return lis.Addr().String()
}

// gateway builds the assembled gateway over an upstream that answers a
// chat completion, or an event stream, and returns its URL.
func gateway(t *testing.T, cfg *config.Config, stream bool) string {
	t.Helper()
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if stream {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: The sky is green.\n\n"))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"The sky is green."}}]}`))
	}))
	t.Cleanup(upstream.Close)
	cfg.UpstreamURL = upstream.URL
	cfg.UpstreamTimeout = 5 * time.Second
	cfg.AuditSalt = []byte("test-salt")
	cfg.RateLimitRPM, cfg.RateLimitBurst = 6000, 1000
	cfg.ScoringAddr = failingScoringAddr(t)
	cfg.ScoringTimeout = 5 * time.Second
	c, err := Build(cfg, audit.New(io.Discard))
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	srv := httptest.NewServer(c.Handler)
	t.Cleanup(srv.Close)
	return srv.URL
}

// call posts one chat request and returns the response with its body read.
func call(t *testing.T, url string, header http.Header) (*http.Response, string) {
	t.Helper()
	req, _ := http.NewRequest("POST", url+"/v1/chat/completions", strings.NewReader(`{}`))
	for k, values := range header {
		for _, v := range values {
			req.Header.Add(k, v)
		}
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	return resp, string(body)
}

// metricLine returns the /metrics line of reason.
func metricLine(t *testing.T, url, reason string) string {
	t.Helper()
	resp, err := http.Get(url + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/metrics status %d", resp.StatusCode)
	}
	for _, line := range strings.Split(string(body), "\n") {
		if strings.Contains(line, `reason="`+reason+`"`) {
			return line
		}
	}
	t.Fatalf("no %s line in /metrics:\n%s", reason, body)
	return ""
}

// TestServer_ScoringFailureFailsClosedByDefault checks that the assembled
// gateway answers a scoring failure with 503 and counts it in /metrics.
func TestServer_ScoringFailureFailsClosedByDefault(t *testing.T) {
	url := gateway(t, &config.Config{}, false)
	resp, body := call(t, url, nil)
	if resp.StatusCode != http.StatusServiceUnavailable || strings.Contains(body, "green") {
		t.Fatalf("status %d body %s; want 503 and no upstream body", resp.StatusCode, body)
	}
	if line := metricLine(t, url, "scoring_unavailable"); !strings.HasSuffix(line, " 1") {
		t.Fatalf("metric line %q; want a count of 1", line)
	}
}

// TestServer_FailOpenIsExplicit checks that fail_open forwards the answer and
// counts it in /metrics.
func TestServer_FailOpenIsExplicit(t *testing.T) {
	url := gateway(t, &config.Config{ScoringFailure: config.ScoringFailOpen}, false)
	resp, body := call(t, url, nil)
	if resp.StatusCode != http.StatusOK || !strings.Contains(body, "green") {
		t.Fatalf("status %d body %s; want the upstream answer", resp.StatusCode, body)
	}
	if line := metricLine(t, url, "scoring_failed_open"); !strings.HasSuffix(line, " 1") {
		t.Fatalf("metric line %q; want a count of 1", line)
	}
}

// TestServer_StreamsAreRefusedByDefault checks that the assembled gateway
// answers a stream with 406.
func TestServer_StreamsAreRefusedByDefault(t *testing.T) {
	url := gateway(t, &config.Config{}, true)
	resp, _ := call(t, url, http.Header{"Accept": {"text/event-stream"}})
	if resp.StatusCode != http.StatusNotAcceptable {
		t.Fatalf("status %d; want 406", resp.StatusCode)
	}
}

// TestServer_StreamPassthroughIsExplicit checks that passthrough_unscored
// forwards the stream, stamped.
func TestServer_StreamPassthroughIsExplicit(t *testing.T) {
	url := gateway(t, &config.Config{StreamPolicy: config.StreamPassthroughUnscored}, true)
	resp, body := call(t, url, http.Header{"Accept": {"text/event-stream"}})
	if resp.StatusCode != http.StatusOK || resp.Header.Get("X-Coherence-Unscored") != "stream" || !strings.Contains(body, "green") {
		t.Fatalf("status %d, stamp %q; want the stream, stamped", resp.StatusCode, resp.Header.Get("X-Coherence-Unscored"))
	}
}

// TestServer_MalformedThresholdIsRefused checks that the assembled gateway
// answers a NaN threshold with 400 and counts it in /metrics.
func TestServer_MalformedThresholdIsRefused(t *testing.T) {
	url := gateway(t, &config.Config{}, false)
	resp, _ := call(t, url, http.Header{"X-Coherence-Threshold": {"NaN"}})
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status %d; want 400", resp.StatusCode)
	}
	if line := metricLine(t, url, "bad_threshold"); !strings.HasSuffix(line, " 1") {
		t.Fatalf("metric line %q; want a count of 1", line)
	}
}
