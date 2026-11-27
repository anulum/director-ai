// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — the upstream gets the resolved client, never the client's own header

package proxy

import (
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/anulum/director-ai/gateway/internal/clientip"
)

// forwardedFor forwards one request from remote, carrying the client's own
// X-Forwarded-For, and returns the X-Forwarded-For the upstream received.
func forwardedFor(t *testing.T, resolver clientip.Resolver, remote, claimed string) []string {
	t.Helper()
	var received []string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		received = r.Header.Values("X-Forwarded-For")
		w.WriteHeader(http.StatusOK)
	}))
	defer upstream.Close()
	client, err := New(upstream.URL, 5*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	client.SetClientIP(resolver.ClientIP)
	r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	r.RemoteAddr = remote
	if claimed != "" {
		r.Header.Set("X-Forwarded-For", claimed)
	}
	client.Forward(httptest.NewRecorder(), r)
	return received
}

// TestForward_DropsTheClientsOwnForwardedFor checks that a spoofed header is
// replaced by the peer's address, without its port.
func TestForward_DropsTheClientsOwnForwardedFor(t *testing.T) {
	got := forwardedFor(t, clientip.Resolver{}, "198.51.100.7:4321", "6.6.6.6")
	if len(got) != 1 || got[0] != "198.51.100.7" {
		t.Fatalf("upstream received %q; want only the peer address", got)
	}
}

// TestForward_SendsTheClientBehindATrustedProxy checks that behind a trusted
// proxy the upstream gets the client that proxy recorded.
func TestForward_SendsTheClientBehindATrustedProxy(t *testing.T) {
	trusted, err := clientip.Parse("10.0.0.0/8")
	if err != nil {
		t.Fatal(err)
	}
	got := forwardedFor(t, clientip.New(trusted), "10.0.0.9:443", "6.6.6.6, 203.0.113.5")
	if len(got) != 1 || got[0] != "203.0.113.5" {
		t.Fatalf("upstream received %q; want the client the trusted proxy recorded", got)
	}
}
