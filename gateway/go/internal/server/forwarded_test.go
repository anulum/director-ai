// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — the assembled gateway rate-limits and forwards by the real client

package server

import (
	"io"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"strings"
	"testing"
	"time"

	"github.com/anulum/director-ai/gateway/internal/audit"
	"github.com/anulum/director-ai/gateway/internal/config"
)

// TestServer_ASpoofedForwardedForNeitherPicksABucketNorReachesTheUpstream
// checks the gateway end to end with no key: a second request with a new
// spoofed header is still limited, and the upstream saw only the peer.
func TestServer_ASpoofedForwardedForNeitherPicksABucketNorReachesTheUpstream(t *testing.T) {
	var seen []string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen = append(seen, strings.Join(r.Header.Values("X-Forwarded-For"), "|"))
		w.WriteHeader(http.StatusOK)
	}))
	defer upstream.Close()
	cfg := &config.Config{
		UpstreamURL:     upstream.URL,
		UpstreamTimeout: 5 * time.Second,
		AuditSalt:       []byte("test-salt"),
		RateLimitRPM:    60,
		RateLimitBurst:  1,
	}
	c, err := Build(cfg, audit.New(io.Discard))
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	srv := httptest.NewServer(c.Handler)
	defer srv.Close()

	statuses := []int{}
	for _, claimed := range []string{"203.0.113.1", "203.0.113.2"} {
		req, _ := http.NewRequest("POST", srv.URL+"/v1/chat/completions", strings.NewReader(`{}`))
		req.Header.Set("X-Forwarded-For", claimed)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.ReadAll(resp.Body)
		resp.Body.Close()
		statuses = append(statuses, resp.StatusCode)
	}

	if statuses[0] != http.StatusOK || statuses[1] != http.StatusTooManyRequests {
		t.Fatalf("statuses %v; the spoofed second request must share the first one's bucket", statuses)
	}
	if len(seen) != 1 || seen[0] != "127.0.0.1" {
		t.Fatalf("upstream saw X-Forwarded-For %q; want only the peer 127.0.0.1", seen)
	}
}

// TestServer_BehindATrustedProxyEachClientIsItsOwn checks the gateway end to
// end behind a trusted proxy: two forwarded clients get their own buckets,
// and the upstream receives each client's address.
func TestServer_BehindATrustedProxyEachClientIsItsOwn(t *testing.T) {
	var seen []string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen = append(seen, strings.Join(r.Header.Values("X-Forwarded-For"), "|"))
		w.WriteHeader(http.StatusOK)
	}))
	defer upstream.Close()
	trusted, err := netip.ParsePrefix("127.0.0.1/32")
	if err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{
		UpstreamURL:     upstream.URL,
		UpstreamTimeout: 5 * time.Second,
		AuditSalt:       []byte("test-salt"),
		RateLimitRPM:    60,
		RateLimitBurst:  1,
		TrustedProxies:  []netip.Prefix{trusted},
	}
	c, err := Build(cfg, audit.New(io.Discard))
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	srv := httptest.NewServer(c.Handler)
	defer srv.Close()

	for _, client := range []string{"203.0.113.1", "203.0.113.2"} {
		req, _ := http.NewRequest("POST", srv.URL+"/v1/chat/completions", strings.NewReader(`{}`))
		req.Header.Set("X-Forwarded-For", "6.6.6.6, "+client)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("client %s got %d; each forwarded client has its own bucket", client, resp.StatusCode)
		}
	}
	if strings.Join(seen, ",") != "203.0.113.1,203.0.113.2" {
		t.Fatalf("upstream saw %q; want each client's own address", seen)
	}
}
