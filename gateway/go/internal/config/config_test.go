// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — config resolver tests

package config

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

// isolateEnv removes every DIRECTOR_* variable so one test's leaks do
// not contaminate another's expectations. The Go test runner reuses
// a process, so os.Unsetenv is the only safe reset.
func isolateEnv(t *testing.T) {
	t.Helper()
	for _, k := range []string{
		"DIRECTOR_LISTEN_ADDR",
		"DIRECTOR_UPSTREAM_URL",
		"DIRECTOR_UPSTREAM_TIMEOUT_SECONDS",
		"DIRECTOR_RATE_LIMIT_RPM",
		"DIRECTOR_RATE_LIMIT_BURST",
		"DIRECTOR_API_KEYS",
		"DIRECTOR_AUDIT_SALT",
		"DIRECTOR_AUDIT_SALT_FILE",
		"DIRECTOR_AUDIT_SALT_STRICT",
		"DIRECTOR_AUDIT_LOG",
		"DIRECTOR_ALLOW_HTTP_UPSTREAM",
		"DIRECTOR_API_KEY_TENANT_MAP",
		"DIRECTOR_STREAM_POLICY",
		"DIRECTOR_SCORING_FAILURE",
		"DIRECTOR_TRUSTED_PROXIES",
	} {
		t.Setenv(k, "")
		os.Unsetenv(k)
	}
}

// TestLoad_Defaults checks the defaults with no DIRECTOR_* variable set.
func TestLoad_Defaults(t *testing.T) {
	isolateEnv(t)
	cfg, err := Load()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if cfg.ListenAddr != defaultListenAddr {
		t.Errorf("ListenAddr = %q; want %q", cfg.ListenAddr, defaultListenAddr)
	}
	if cfg.UpstreamURL != defaultUpstreamURL {
		t.Errorf("UpstreamURL = %q; want %q", cfg.UpstreamURL, defaultUpstreamURL)
	}
	if cfg.UpstreamTimeout != defaultUpstreamTimeout {
		t.Errorf("UpstreamTimeout = %v; want %v", cfg.UpstreamTimeout, defaultUpstreamTimeout)
	}
	if cfg.RateLimitRPM != defaultRateLimitRPM {
		t.Errorf("RateLimitRPM = %d; want %d", cfg.RateLimitRPM, defaultRateLimitRPM)
	}
	if len(cfg.APIKeys) != 0 {
		t.Errorf("expected no API keys by default; got %v", cfg.APIKeys)
	}
	if string(cfg.AuditSalt) != legacyAuditSalt {
		t.Errorf("AuditSalt = %q; want legacy default", cfg.AuditSalt)
	}
}

// TestLoad_EnvOverrides checks that each variable overrides its default.
func TestLoad_EnvOverrides(t *testing.T) {
	isolateEnv(t)
	t.Setenv("DIRECTOR_LISTEN_ADDR", ":9090")
	t.Setenv("DIRECTOR_UPSTREAM_URL", "https://api.anthropic.com")
	t.Setenv("DIRECTOR_UPSTREAM_TIMEOUT_SECONDS", "15")
	t.Setenv("DIRECTOR_RATE_LIMIT_RPM", "1200")
	t.Setenv("DIRECTOR_RATE_LIMIT_BURST", "200")
	t.Setenv("DIRECTOR_API_KEYS", "sk-a, sk-b ,,sk-c")
	t.Setenv("DIRECTOR_AUDIT_SALT", "deployment-xyz")
	t.Setenv("DIRECTOR_AUDIT_LOG", "/tmp/audit.jsonl")
	cfg, err := Load()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if cfg.ListenAddr != ":9090" {
		t.Errorf("ListenAddr = %q", cfg.ListenAddr)
	}
	if cfg.UpstreamURL != "https://api.anthropic.com" {
		t.Errorf("UpstreamURL = %q", cfg.UpstreamURL)
	}
	if cfg.UpstreamTimeout != 15*time.Second {
		t.Errorf("UpstreamTimeout = %v", cfg.UpstreamTimeout)
	}
	if cfg.RateLimitRPM != 1200 {
		t.Errorf("RateLimitRPM = %d", cfg.RateLimitRPM)
	}
	if cfg.RateLimitBurst != 200 {
		t.Errorf("RateLimitBurst = %d", cfg.RateLimitBurst)
	}
	want := []string{"sk-a", "sk-b", "sk-c"}
	if len(cfg.APIKeys) != 3 {
		t.Fatalf("APIKeys = %v; want %v", cfg.APIKeys, want)
	}
	for i, k := range want {
		if cfg.APIKeys[i] != k {
			t.Errorf("APIKeys[%d] = %q; want %q", i, cfg.APIKeys[i], k)
		}
	}
	if string(cfg.AuditSalt) != "deployment-xyz" {
		t.Errorf("AuditSalt = %q", cfg.AuditSalt)
	}
	if cfg.AuditLogPath != "/tmp/audit.jsonl" {
		t.Errorf("AuditLogPath = %q", cfg.AuditLogPath)
	}
}

// TestLoad_AuditSaltFromFile checks that the salt is read, trimmed, from
// DIRECTOR_AUDIT_SALT_FILE.
func TestLoad_AuditSaltFromFile(t *testing.T) {
	isolateEnv(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "salt")
	if err := os.WriteFile(path, []byte("file-salt-value\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("DIRECTOR_AUDIT_SALT_FILE", path)
	cfg, err := Load()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if string(cfg.AuditSalt) != "file-salt-value" {
		t.Errorf("AuditSalt = %q", cfg.AuditSalt)
	}
}

// TestLoad_InvalidTimeoutRejected checks that a timeout that is not a number
// is refused.
func TestLoad_InvalidTimeoutRejected(t *testing.T) {
	isolateEnv(t)
	t.Setenv("DIRECTOR_UPSTREAM_TIMEOUT_SECONDS", "not-a-number")
	if _, err := Load(); err == nil {
		t.Fatal("expected error for invalid timeout")
	}
}

// TestLoad_HTTPUpstreamRequiresOverride checks that a plain-HTTP upstream is
// refused unless DIRECTOR_ALLOW_HTTP_UPSTREAM is set.
func TestLoad_HTTPUpstreamRequiresOverride(t *testing.T) {
	isolateEnv(t)
	t.Setenv("DIRECTOR_UPSTREAM_URL", "http://upstream.example")
	if _, err := Load(); err == nil {
		t.Fatal("expected error for non-HTTPS upstream without override")
	}
	t.Setenv("DIRECTOR_ALLOW_HTTP_UPSTREAM", "1")
	if _, err := Load(); err != nil {
		t.Errorf("expected success with override: %v", err)
	}
}

// TestLoad_InvalidRateLimitRejected checks that a negative rate limit is
// refused.
func TestLoad_InvalidRateLimitRejected(t *testing.T) {
	isolateEnv(t)
	t.Setenv("DIRECTOR_RATE_LIMIT_RPM", "-1")
	if _, err := Load(); err == nil {
		t.Fatal("expected error for negative RPM")
	}
}

// TestSplitKeys_Trims checks that keys are trimmed and empty ones dropped.
func TestSplitKeys_Trims(t *testing.T) {
	got := splitKeys("  a  ,b,, c ,")
	want := []string{"a", "b", "c"}
	if len(got) != len(want) {
		t.Fatalf("got %v; want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("[%d] = %q; want %q", i, got[i], want[i])
		}
	}
}

// TestLoad_StrictRefusesLegacyAuditSalt checks that strict mode refuses the
// legacy salt.
func TestLoad_StrictRefusesLegacyAuditSalt(t *testing.T) {
	isolateEnv(t)
	t.Setenv("DIRECTOR_AUDIT_SALT_STRICT", "1")
	if _, err := Load(); err == nil {
		t.Fatal("expected Load to refuse the legacy default salt in strict mode")
	}
}

// TestLoad_StrictAcceptsExplicitAuditSalt checks that strict mode accepts an
// explicit salt.
func TestLoad_StrictAcceptsExplicitAuditSalt(t *testing.T) {
	isolateEnv(t)
	t.Setenv("DIRECTOR_AUDIT_SALT_STRICT", "true")
	t.Setenv("DIRECTOR_AUDIT_SALT", "a-real-deployment-secret-salt")
	cfg, err := Load()
	if err != nil {
		t.Fatalf("unexpected error with explicit salt under strict mode: %v", err)
	}
	if string(cfg.AuditSalt) != "a-real-deployment-secret-salt" {
		t.Errorf("AuditSalt = %q; want the explicit value", cfg.AuditSalt)
	}
}

// TestLoad_StrictAcceptsSaltFile checks that strict mode accepts a salt file,
// trimmed.
func TestLoad_StrictAcceptsSaltFile(t *testing.T) {
	isolateEnv(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "salt")
	if err := os.WriteFile(path, []byte("  file-provided-salt  \n"), 0o600); err != nil {
		t.Fatalf("write salt file: %v", err)
	}
	t.Setenv("DIRECTOR_AUDIT_SALT_STRICT", "1")
	t.Setenv("DIRECTOR_AUDIT_SALT_FILE", path)
	cfg, err := Load()
	if err != nil {
		t.Fatalf("unexpected error with salt file under strict mode: %v", err)
	}
	if string(cfg.AuditSalt) != "file-provided-salt" {
		t.Errorf("AuditSalt = %q; want trimmed file contents", cfg.AuditSalt)
	}
}

// TestLoad_NonStrictKeepsLegacyAuditSalt checks that an explicitly false
// strict flag keeps the legacy salt.
func TestLoad_NonStrictKeepsLegacyAuditSalt(t *testing.T) {
	isolateEnv(t)
	// An explicit falsey strict flag must not refuse the dev default.
	t.Setenv("DIRECTOR_AUDIT_SALT_STRICT", "0")
	cfg, err := Load()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if string(cfg.AuditSalt) != legacyAuditSalt {
		t.Errorf("AuditSalt = %q; want legacy default in non-strict mode", cfg.AuditSalt)
	}
}
