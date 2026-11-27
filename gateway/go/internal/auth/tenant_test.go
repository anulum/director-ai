// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — the tenant comes from the key, never from the header

package auth

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// serveTenant runs one request through m and returns its status, its body
// and the tenant the next handler saw.
func serveTenant(m *Middleware, key, claimed string) (int, string, string) {
	seen := "<not reached>"
	h := m.Handler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen = TenantFromContext(r)
		w.WriteHeader(http.StatusOK)
	}))
	r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	if key != "" {
		r.Header.Set("X-API-Key", key)
	}
	if claimed != "" {
		r.Header.Set(TenantHeader, claimed)
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	return w.Code, w.Body.String(), seen
}

// boundMiddleware accepts three keys and binds two of them, to acme and
// globex; sk-unbound is valid but bound to no tenant.
func boundMiddleware() *Middleware {
	m := New([]string{"sk-acme", "sk-globex", "sk-unbound"}, []byte("salt"))
	m.SetTenantMap(map[string]string{"sk-acme": "acme", "sk-globex": "globex"})
	return m
}

// TestTenant_BoundFromTheKey checks that a bound key's request carries its
// tenant when no header is sent.
func TestTenant_BoundFromTheKey(t *testing.T) {
	code, _, seen := serveTenant(boundMiddleware(), "sk-acme", "")
	if code != http.StatusOK || seen != "acme" {
		t.Fatalf("status %d, tenant %q; want 200 and the bound tenant acme", code, seen)
	}
}

// TestTenant_MatchingHeaderIsAccepted checks that a header naming the key's
// own tenant passes.
func TestTenant_MatchingHeaderIsAccepted(t *testing.T) {
	code, _, seen := serveTenant(boundMiddleware(), "sk-globex", "globex")
	if code != http.StatusOK || seen != "globex" {
		t.Fatalf("status %d, tenant %q; want 200 and globex", code, seen)
	}
}

// TestTenant_MismatchingHeaderIsForbidden checks that a header naming another
// tenant gets 403 and never reaches the next handler.
func TestTenant_MismatchingHeaderIsForbidden(t *testing.T) {
	code, body, seen := serveTenant(boundMiddleware(), "sk-acme", "globex")
	if code != http.StatusForbidden || !strings.Contains(body, "not authorized for this tenant") {
		t.Fatalf("status %d, body %s; want 403 for a tenant the key is not bound to", code, body)
	}
	if seen != "<not reached>" {
		t.Fatal("a refused request reached the next handler")
	}
}

// TestTenant_UnboundKeyIsForbidden checks that a valid key the map does not
// bind gets 403.
func TestTenant_UnboundKeyIsForbidden(t *testing.T) {
	code, body, _ := serveTenant(boundMiddleware(), "sk-unbound", "")
	if code != http.StatusForbidden || !strings.Contains(body, "not bound to any tenant") {
		t.Fatalf("status %d, body %s; want 403 for a key the map does not bind", code, body)
	}
}

// TestTenant_InvalidKeyIsStillUnauthorised checks that an invalid key gets
// 401 before any tenant check.
func TestTenant_InvalidKeyIsStillUnauthorised(t *testing.T) {
	code, _, _ := serveTenant(boundMiddleware(), "sk-wrong", "acme")
	if code != http.StatusUnauthorized {
		t.Fatalf("status %d; want 401 before any tenant check", code)
	}
}

// TestTenant_NoMapRefusesAnyClaim checks that without a map any non-empty
// header gets 403, in no-auth mode too.
func TestTenant_NoMapRefusesAnyClaim(t *testing.T) {
	keyed := New([]string{"sk-a"}, []byte("salt"))
	code, body, _ := serveTenant(keyed, "sk-a", "acme")
	if code != http.StatusForbidden || !strings.Contains(body, "tenant map") {
		t.Fatalf("status %d, body %s; want 403 for a claim no map confirms", code, body)
	}
	open := New(nil, []byte("salt"))
	if code, _, _ := serveTenant(open, "", "acme"); code != http.StatusForbidden {
		t.Fatalf("status %d; want 403 in no-auth mode too", code)
	}
}

// TestTenant_NoMapNoClaimBindsNothing checks that without a map and without
// a header the request passes with no tenant.
func TestTenant_NoMapNoClaimBindsNothing(t *testing.T) {
	code, _, seen := serveTenant(New([]string{"sk-a"}, []byte("salt")), "sk-a", "")
	if code != http.StatusOK || seen != "" {
		t.Fatalf("status %d, tenant %q; want 200 and no tenant", code, seen)
	}
	if code, _, seen := serveTenant(New(nil, []byte("salt")), "", ""); code != http.StatusOK || seen != "" {
		t.Fatalf("no-auth mode: status %d, tenant %q; want 200 and no tenant", code, seen)
	}
}

// TestTenant_MapIsCopied checks that SetTenantMap copies the map, so a later
// change to the caller's map rebinds nothing.
func TestTenant_MapIsCopied(t *testing.T) {
	tenants := map[string]string{"sk-acme": "acme"}
	m := New([]string{"sk-acme"}, []byte("salt"))
	m.SetTenantMap(tenants)
	tenants["sk-acme"] = "globex"
	if _, _, seen := serveTenant(m, "sk-acme", ""); seen != "acme" {
		t.Fatalf("tenant %q; a later change to the caller's map must not rebind the key", seen)
	}
}

// TestTenant_ExemptPathsIgnoreTheClaim checks that the health path stays open
// whatever tenant a request claims.
func TestTenant_ExemptPathsIgnoreTheClaim(t *testing.T) {
	h := boundMiddleware().Handler(http.HandlerFunc(ok))
	r := httptest.NewRequest("GET", "/health", nil)
	r.Header.Set(TenantHeader, "anyone")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	if w.Code != http.StatusOK {
		t.Fatalf("status %d; health must stay open", w.Code)
	}
}
