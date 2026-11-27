// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — the assembled gateway binds tenants to keys

package server

import (
	"bytes"
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc"

	"github.com/anulum/director-ai/gateway/internal/audit"
	"github.com/anulum/director-ai/gateway/internal/config"
	directorv1 "github.com/anulum/director-ai/gateway/proto/director/v1"
)

// post sends one chat request with the given key and tenant header and
// returns the status and how many requests reached the upstream so far.
func post(t *testing.T, cfg *config.Config, key, claimed string) (int, int) {
	t.Helper()
	reached := 0
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		reached++
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"The sky is blue."}}]}`))
	}))
	defer upstream.Close()
	cfg.UpstreamURL = upstream.URL
	var logBuf bytes.Buffer
	c, err := Build(cfg, audit.New(&logBuf))
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	srv := httptest.NewServer(c.Handler)
	defer srv.Close()
	req, _ := http.NewRequest("POST", srv.URL+"/v1/chat/completions", strings.NewReader(`{}`))
	if key != "" {
		req.Header.Set("X-API-Key", key)
	}
	if claimed != "" {
		req.Header.Set("X-Tenant-ID", claimed)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.ReadAll(resp.Body)
	resp.Body.Close()
	return resp.StatusCode, reached
}

// tenantConfig returns a gateway configuration with these keys and tenants.
func tenantConfig(keys []string, tenants map[string]string) *config.Config {
	return &config.Config{
		UpstreamTimeout: 5 * time.Second,
		APIKeys:         keys,
		TenantMap:       tenants,
		AuditSalt:       []byte("test-salt"),
		RateLimitRPM:    6000,
		RateLimitBurst:  1000,
	}
}

// TestServer_TenantHeaderWithoutMapIsForbidden checks that a gateway without
// a map refuses a tenant claim before the upstream.
func TestServer_TenantHeaderWithoutMapIsForbidden(t *testing.T) {
	status, reached := post(t, tenantConfig([]string{"sk-a"}, nil), "sk-a", "acme")
	if status != http.StatusForbidden || reached != 0 {
		t.Fatalf("status %d, upstream reached %d times; want 403 and none", status, reached)
	}
}

// TestServer_MapOnlyConfigStillRequiresAKey checks that a gateway configured
// with only a map is not open, and passes the bound key.
func TestServer_MapOnlyConfigStillRequiresAKey(t *testing.T) {
	cfg := tenantConfig(nil, map[string]string{"sk-acme": "acme"})
	if status, reached := post(t, cfg, "", ""); status != http.StatusUnauthorized || reached != 0 {
		t.Fatalf("status %d, reached %d; a map-only gateway must not be open", status, reached)
	}
	if status, reached := post(t, cfg, "sk-acme", "acme"); status != http.StatusOK || reached != 1 {
		t.Fatalf("status %d, reached %d; the bound key and its tenant must pass", status, reached)
	}
}

// TestServer_MismatchingTenantIsForbidden checks that a claim of another
// tenant gets 403 before the upstream.
func TestServer_MismatchingTenantIsForbidden(t *testing.T) {
	cfg := tenantConfig(nil, map[string]string{"sk-acme": "acme"})
	if status, reached := post(t, cfg, "sk-acme", "globex"); status != http.StatusForbidden || reached != 0 {
		t.Fatalf("status %d, reached %d; want 403 and no upstream call", status, reached)
	}
}

// tenantScorer is a real gRPC scoring service that records each claim's tenant.
type tenantScorer struct {
	directorv1.UnimplementedCoherenceScoringServer
	mu      sync.Mutex
	tenants []string
}

// ScoreClaim records the request's tenant and approves at 0.9.
func (s *tenantScorer) ScoreClaim(
	_ context.Context, req *directorv1.ScoreClaimRequest,
) (*directorv1.ScoreClaimResponse, error) {
	s.mu.Lock()
	s.tenants = append(s.tenants, req.GetTenantId())
	s.mu.Unlock()
	return &directorv1.ScoreClaimResponse{Verdict: &directorv1.CoherenceVerdict{Score: 0.9}}, nil
}

// TestServer_ScorerGetsTheKeysTenant checks, with a real gRPC scorer, that
// the assembled gateway scores with the key's tenant.
func TestServer_ScorerGetsTheKeysTenant(t *testing.T) {
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	scorer := &tenantScorer{}
	rpc := grpc.NewServer()
	directorv1.RegisterCoherenceScoringServer(rpc, scorer)
	go func() { _ = rpc.Serve(lis) }()
	t.Cleanup(rpc.Stop)

	cfg := tenantConfig(nil, map[string]string{"sk-acme": "acme"})
	cfg.ScoringAddr = lis.Addr().String()
	cfg.ScoringTimeout = 5 * time.Second
	if status, reached := post(t, cfg, "sk-acme", ""); status != http.StatusOK || reached != 1 {
		t.Fatalf("status %d, reached %d; want the scored response", status, reached)
	}
	scorer.mu.Lock()
	defer scorer.mu.Unlock()
	if len(scorer.tenants) != 1 || scorer.tenants[0] != "acme" {
		t.Fatalf("scorer saw tenants %q; want the key's tenant acme", scorer.tenants)
	}
}
