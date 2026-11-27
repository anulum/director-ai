// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — the scorer receives the key's tenant, never the header's

package scoring

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	directorv1 "github.com/anulum/director-ai/gateway/proto/director/v1"
)

// tenantRecorder is a scorer that records the tenant of its last call.
type tenantRecorder struct{ tenant string }

// ScoreClaim records tenantID and approves at 0.9.
func (s *tenantRecorder) ScoreClaim(
	_ context.Context, _ string, _ []string, tenantID, _ string, _ float32,
) (*directorv1.CoherenceVerdict, int64, error) {
	s.tenant = tenantID
	return &directorv1.CoherenceVerdict{Score: 0.9}, 1, nil
}

// scoredTenant scores one chat completion that claims the tenant "evil"
// in its header and returns the tenant the scorer received.
func scoredTenant(t *testing.T, tenant func(*http.Request) string) string {
	t.Helper()
	scorer := &tenantRecorder{tenant: "<not called>"}
	m := Middleware{Scorer: scorer, Tenant: tenant}
	h := m.Handler(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		chatResponse(w, http.StatusOK, "The sky is blue.")
	}))
	r := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{}`))
	r.Header.Set("X-Tenant-ID", "evil")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	if w.Code != http.StatusOK {
		t.Fatalf("status %d", w.Code)
	}
	return scorer.tenant
}

// TestTenant_ScorerGetsTheBoundTenant checks that the scorer receives the
// tenant the Tenant function returns, not the header's.
func TestTenant_ScorerGetsTheBoundTenant(t *testing.T) {
	got := scoredTenant(t, func(*http.Request) string { return "acme" })
	if got != "acme" {
		t.Fatalf("scorer got tenant %q, want the key's tenant acme", got)
	}
}

// TestTenant_ScorerNeverGetsTheHeader checks that without a Tenant function
// the scorer receives no tenant, whatever the header claims.
func TestTenant_ScorerNeverGetsTheHeader(t *testing.T) {
	if got := scoredTenant(t, nil); got != "" {
		t.Fatalf("scorer got tenant %q, want none without a Tenant function", got)
	}
}
