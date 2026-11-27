// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — gateway API-key authentication

// Package auth validates API keys in exactly the same shape as the
// Python middleware (an Authorization: Bearer or an X-API-Key header) and
// produces audit fingerprints that match audit_salt.get_audit_salt
// on the Python side. Any fingerprint persisted by the Go gateway is
// interchangeable with one persisted by the Python server.
package auth

import (
	"crypto/hmac"
	"crypto/sha512"
	"encoding/hex"
	"net/http"
	"strings"
	"sync"
)

// Context key type — unexported so callers cannot forge values.
type ctxKey int

const (
	// KeyFingerprint is the context key under which a successfully
	// authenticated request carries its key fingerprint. Downstream
	// middleware (rate limit, audit) reads it with
	// ``r.Context().Value(KeyFingerprint)``.
	KeyFingerprint ctxKey = iota
	// KeyAuthenticated flags whether the request cleared auth. Always
	// true when set; absence means unauthenticated.
	KeyAuthenticated
	// KeyTenant is the context key under which a request carries the
	// tenant its API key is bound to. Absent when no tenant map is set.
	KeyTenant
)

// TenantHeader is the header a client may send to name its tenant. The
// gateway never trusts it: with a tenant map it must equal the tenant the
// key is bound to, and without one any non-empty value is refused.
const TenantHeader = "X-Tenant-ID"

// ExemptPaths matches the Python server list. Health and metrics
// endpoints must stay reachable without a key.
var exemptPaths = map[string]struct{}{
	"/":        {},
	"/health":  {},
	"/healthz": {},
	"/ready":   {},
	"/metrics": {},
}

// Middleware validates API keys and binds each request to the tenant its
// key is mapped to. With no keys it authenticates nothing (dev mode) — the
// caller is responsible for logging that choice — but it still refuses a
// tenant claim.
type Middleware struct {
	keys      [][]byte
	tenants   map[string]string
	auditSalt []byte
	keysLock  sync.RWMutex
}

// New constructs a middleware from the decoded keys and audit salt.
// keys may be empty (no-auth mode); passing nil is equivalent.
func New(keys []string, auditSalt []byte) *Middleware {
	m := &Middleware{auditSalt: auditSalt}
	m.SetKeys(keys)
	return m
}

// SetKeys replaces the valid key list atomically. Safe for concurrent
// readers running through Handler.
func (m *Middleware) SetKeys(keys []string) {
	buf := make([][]byte, 0, len(keys))
	for _, k := range keys {
		if trimmed := strings.TrimSpace(k); trimmed != "" {
			buf = append(buf, []byte(trimmed))
		}
	}
	m.keysLock.Lock()
	m.keys = buf
	m.keysLock.Unlock()
}

// SetTenantMap replaces the key-to-tenant map atomically. With a map set,
// a valid key that has no entry in it is refused with 403.
func (m *Middleware) SetTenantMap(tenants map[string]string) {
	copied := make(map[string]string, len(tenants))
	for key, tenant := range tenants {
		copied[key] = tenant
	}
	m.keysLock.Lock()
	m.tenants = copied
	m.keysLock.Unlock()
}

// Fingerprint returns the truncated salted SHA-512 HMAC of key,
// matching director_ai.middleware.api_key._hash_key on the Python
// side (16 hex chars).
func (m *Middleware) Fingerprint(key string) string {
	mac := hmac.New(sha512.New, m.auditSalt)
	mac.Write([]byte(key))
	return hex.EncodeToString(mac.Sum(nil))[:16]
}

// Handler wraps next with API-key validation and tenant binding. Exempt
// paths are forwarded unchanged. Invalid or missing keys return 401 JSON;
// a key the tenant map does not bind, or a TenantHeader naming a tenant
// the key is not bound to, returns 403 JSON.
func (m *Middleware) Handler(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if _, ok := exemptPaths[r.URL.Path]; ok {
			next.ServeHTTP(w, r)
			return
		}
		claimed := r.Header.Get(TenantHeader)
		m.keysLock.RLock()
		hasKeys := len(m.keys) > 0
		m.keysLock.RUnlock()
		if !hasKeys {
			if claimed != "" {
				forbid(w, unboundClaim)
				return
			}
			next.ServeHTTP(w, r)
			return
		}

		provided := extractKey(r)
		if provided == "" || !m.validate(provided) {
			reject(w, "invalid or missing API key")
			return
		}
		tenant, refusal := m.bindTenant(provided, claimed)
		if refusal != "" {
			forbid(w, refusal)
			return
		}

		ctx := withFingerprint(r.Context(), m.Fingerprint(provided))
		if tenant != "" {
			ctx = withTenant(ctx, tenant)
		}
		next.ServeHTTP(w, r.WithContext(ctx))
	})
}

// unboundClaim refuses a tenant header that no tenant map can confirm.
const unboundClaim = "X-Tenant-ID needs an API-key tenant map"

// bindTenant returns the tenant the provided key is bound to, or why the
// request is refused. Without a map no tenant is bound and a claimed one
// is refused, since the header alone proves nothing.
func (m *Middleware) bindTenant(provided, claimed string) (tenant, refusal string) {
	m.keysLock.RLock()
	defer m.keysLock.RUnlock()
	if len(m.tenants) == 0 {
		if claimed != "" {
			return "", unboundClaim
		}
		return "", ""
	}
	bound, ok := m.tenants[provided]
	if !ok {
		return "", "API key not bound to any tenant"
	}
	if claimed != "" && claimed != bound {
		return "", "API key not authorized for this tenant"
	}
	return bound, ""
}

// validate reports whether provided equals one of the keys, comparing
// each in constant time.
func (m *Middleware) validate(provided string) bool {
	candidate := []byte(provided)
	m.keysLock.RLock()
	defer m.keysLock.RUnlock()
	for _, valid := range m.keys {
		if hmac.Equal(candidate, valid) {
			return true
		}
	}
	return false
}

// extractKey returns the key a request presents: an Authorization Bearer
// token, else the X-API-Key header, trimmed.
func extractKey(r *http.Request) string {
	auth := r.Header.Get("Authorization")
	if strings.HasPrefix(strings.ToLower(auth), "bearer ") {
		return strings.TrimSpace(auth[len("bearer "):])
	}
	return strings.TrimSpace(r.Header.Get("X-API-Key"))
}

// reject answers 401 with msg as a JSON error.
func reject(w http.ResponseWriter, msg string) {
	refuse(w, http.StatusUnauthorized, msg)
}

// forbid answers 403 with msg as a JSON error.
func forbid(w http.ResponseWriter, msg string) {
	refuse(w, http.StatusForbidden, msg)
}

// refuse answers status with msg as a JSON error. Every msg is a constant
// of this package, so none needs JSON escaping.
func refuse(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write([]byte(`{"error":"` + msg + `"}`))
}

// FingerprintFromContext returns the audit fingerprint attached by a
// prior Handler run, or the empty string if no authentication
// occurred on this request.
func FingerprintFromContext(r *http.Request) string {
	if fp, ok := r.Context().Value(KeyFingerprint).(string); ok {
		return fp
	}
	return ""
}

// TenantFromContext returns the tenant a prior Handler run bound the
// request to, or the empty string when no tenant map is set. It never
// reads the TenantHeader.
func TenantFromContext(r *http.Request) string {
	if tenant, ok := r.Context().Value(KeyTenant).(string); ok {
		return tenant
	}
	return ""
}
