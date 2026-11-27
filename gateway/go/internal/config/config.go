// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — gateway configuration loader

// Package config resolves gateway settings from the environment. Kept
// deliberately flat: each field has one env var, one flag override,
// and an explicit default. No YAML, no TOML, no struct tags.
package config

import (
	"errors"
	"fmt"
	"log"
	"net/netip"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Config is the fully resolved gateway configuration.
type Config struct {
	// ListenAddr is the HTTP listen address (DIRECTOR_LISTEN_ADDR).
	ListenAddr string
	// UpstreamURL is the LLM API requests are forwarded to
	// (DIRECTOR_UPSTREAM_URL).
	UpstreamURL string
	// UpstreamTimeout bounds each upstream request
	// (DIRECTOR_UPSTREAM_TIMEOUT_SECONDS).
	UpstreamTimeout time.Duration
	// APIKeys are the keys DIRECTOR_API_KEYS lists. With no TenantMap either,
	// the gateway authenticates nothing (dev mode).
	APIKeys []string
	// TenantMap binds each API key to the one tenant its requests act for
	// (DIRECTOR_API_KEY_TENANT_MAP, a JSON object). Its keys are API keys
	// too: see EffectiveAPIKeys.
	TenantMap map[string]string
	// AuditSalt salts the audit fingerprints: DIRECTOR_AUDIT_SALT, else
	// DIRECTOR_AUDIT_SALT_FILE, else the legacy constant.
	AuditSalt []byte
	// AuditLogPath is the JSONL audit sink; empty writes to stdout
	// (DIRECTOR_AUDIT_LOG).
	AuditLogPath string
	// RateLimitRPM is each key's request budget per minute
	// (DIRECTOR_RATE_LIMIT_RPM).
	RateLimitRPM int
	// RateLimitBurst is the token bucket's size (DIRECTOR_RATE_LIMIT_BURST).
	RateLimitBurst int
	// AllowHTTPUpstream accepts a plain-HTTP upstream
	// (DIRECTOR_ALLOW_HTTP_UPSTREAM).
	AllowHTTPUpstream bool
	// TrustedProxies are the proxies whose X-Forwarded-For the gateway
	// trusts (DIRECTOR_TRUSTED_PROXIES, comma-separated CIDR ranges or
	// addresses). Empty, the default, trusts none: the connection's peer
	// is the client.
	TrustedProxies []netip.Prefix
	// ScoringAddr is the gRPC scoring server's host:port; empty turns scoring
	// off (DIRECTOR_SCORING_ADDR).
	ScoringAddr string
	// ScoringTimeout bounds each scoring call (DIRECTOR_SCORING_TIMEOUT_MS).
	ScoringTimeout time.Duration
	// StreamPolicy says what the scoring middleware does with a streamed
	// response it cannot score (DIRECTOR_STREAM_POLICY): StreamRefuse
	// (the default) or StreamPassthroughUnscored.
	StreamPolicy string
	// ScoringFailure says what it does when scoring fails
	// (DIRECTOR_SCORING_FAILURE): ScoringFailClosed (the default) or
	// ScoringFailOpen.
	ScoringFailure string
	// RiskEnabled turns the risk budget middleware on
	// (DIRECTOR_RISK_ENABLED).
	RiskEnabled bool
	// RiskAllowance is the risk budget per window (DIRECTOR_RISK_ALLOWANCE).
	RiskAllowance float64
	// RiskWindowSeconds is the risk budget's window
	// (DIRECTOR_RISK_WINDOW_SECONDS).
	RiskWindowSeconds float64
}

// The stream policies and scoring-failure modes Load accepts.
const (
	// StreamRefuse answers a stream the gateway cannot score with 406.
	StreamRefuse = "refuse"
	// StreamPassthroughUnscored forwards it unscored, stamped
	// X-Coherence-Unscored: stream.
	StreamPassthroughUnscored = "passthrough_unscored"
	// ScoringFailClosed answers a scoring failure with 503 and no upstream
	// body.
	ScoringFailClosed = "fail_closed"
	// ScoringFailOpen forwards the unscored response with
	// X-Coherence-Error.
	ScoringFailOpen = "fail_open"
)

const (
	// defaultListenAddr is the listen address when DIRECTOR_LISTEN_ADDR is
	// unset.
	defaultListenAddr = ":8080"
	// defaultUpstreamURL is the upstream when DIRECTOR_UPSTREAM_URL is unset.
	defaultUpstreamURL = "https://api.openai.com"
	// defaultUpstreamTimeout bounds an upstream request by default.
	defaultUpstreamTimeout = 30 * time.Second
	// defaultRateLimitRPM is each key's default budget per minute.
	defaultRateLimitRPM = 600
	// defaultRateLimitBurst is the default token bucket size.
	defaultRateLimitBurst = 60
	// defaultScoringTimeout bounds a scoring call by default.
	defaultScoringTimeout = 2 * time.Second
	// legacyAuditSalt is the predictable salt older deployments used; strict
	// mode refuses it.
	legacyAuditSalt = "director-ai-audit-v1"
)

// Load reads the configuration from environment variables and returns
// an error if anything is malformed. Unset values fall back to
// safe defaults; empty "DIRECTOR_API_KEYS" means "no auth" (dev mode
// only) and is accepted but logged by the caller.
func Load() (*Config, error) {
	cfg := &Config{
		ListenAddr:        envOr("DIRECTOR_LISTEN_ADDR", defaultListenAddr),
		UpstreamURL:       envOr("DIRECTOR_UPSTREAM_URL", defaultUpstreamURL),
		UpstreamTimeout:   defaultUpstreamTimeout,
		RateLimitRPM:      defaultRateLimitRPM,
		RateLimitBurst:    defaultRateLimitBurst,
		AllowHTTPUpstream: envBool("DIRECTOR_ALLOW_HTTP_UPSTREAM"),
		AuditLogPath:      os.Getenv("DIRECTOR_AUDIT_LOG"),
		ScoringAddr:       os.Getenv("DIRECTOR_SCORING_ADDR"),
		ScoringTimeout:    defaultScoringTimeout,
		StreamPolicy:      StreamRefuse,
		ScoringFailure:    ScoringFailClosed,
		RiskEnabled:       envBool("DIRECTOR_RISK_ENABLED"),
		RiskAllowance:     10.0,
		RiskWindowSeconds: 60.0,
	}

	if raw := os.Getenv("DIRECTOR_RISK_ALLOWANCE"); raw != "" {
		v, err := strconv.ParseFloat(raw, 64)
		if err != nil || v <= 0 {
			return nil, fmt.Errorf("DIRECTOR_RISK_ALLOWANCE: %q", raw)
		}
		cfg.RiskAllowance = v
	}
	if raw := os.Getenv("DIRECTOR_RISK_WINDOW_SECONDS"); raw != "" {
		v, err := strconv.ParseFloat(raw, 64)
		if err != nil || v <= 0 {
			return nil, fmt.Errorf("DIRECTOR_RISK_WINDOW_SECONDS: %q", raw)
		}
		cfg.RiskWindowSeconds = v
	}

	if raw := os.Getenv("DIRECTOR_STREAM_POLICY"); raw != "" {
		if raw != StreamRefuse && raw != StreamPassthroughUnscored {
			return nil, fmt.Errorf(
				"DIRECTOR_STREAM_POLICY: %q is not %s or %s",
				raw, StreamRefuse, StreamPassthroughUnscored,
			)
		}
		cfg.StreamPolicy = raw
	}
	if raw := os.Getenv("DIRECTOR_SCORING_FAILURE"); raw != "" {
		if raw != ScoringFailClosed && raw != ScoringFailOpen {
			return nil, fmt.Errorf(
				"DIRECTOR_SCORING_FAILURE: %q is not %s or %s",
				raw, ScoringFailClosed, ScoringFailOpen,
			)
		}
		cfg.ScoringFailure = raw
	}

	if raw := os.Getenv("DIRECTOR_SCORING_TIMEOUT_MS"); raw != "" {
		ms, err := strconv.Atoi(raw)
		if err != nil || ms <= 0 {
			return nil, fmt.Errorf("DIRECTOR_SCORING_TIMEOUT_MS: %q", raw)
		}
		cfg.ScoringTimeout = time.Duration(ms) * time.Millisecond
	}

	if raw := os.Getenv("DIRECTOR_UPSTREAM_TIMEOUT_SECONDS"); raw != "" {
		secs, err := strconv.Atoi(raw)
		if err != nil || secs <= 0 {
			return nil, fmt.Errorf("DIRECTOR_UPSTREAM_TIMEOUT_SECONDS: %q", raw)
		}
		cfg.UpstreamTimeout = time.Duration(secs) * time.Second
	}

	if raw := os.Getenv("DIRECTOR_RATE_LIMIT_RPM"); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n < 0 {
			return nil, fmt.Errorf("DIRECTOR_RATE_LIMIT_RPM: %q", raw)
		}
		cfg.RateLimitRPM = n
	}

	if raw := os.Getenv("DIRECTOR_RATE_LIMIT_BURST"); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n <= 0 {
			return nil, fmt.Errorf("DIRECTOR_RATE_LIMIT_BURST: %q", raw)
		}
		cfg.RateLimitBurst = n
	}

	if raw := os.Getenv("DIRECTOR_API_KEYS"); raw != "" {
		cfg.APIKeys = splitKeys(raw)
	}
	if raw := os.Getenv("DIRECTOR_TRUSTED_PROXIES"); raw != "" {
		proxies, err := parseTrustedProxies(raw)
		if err != nil {
			return nil, fmt.Errorf("DIRECTOR_TRUSTED_PROXIES: %w", err)
		}
		cfg.TrustedProxies = proxies
	}
	if raw := os.Getenv("DIRECTOR_API_KEY_TENANT_MAP"); raw != "" {
		tenants, err := ParseTenantMap(raw)
		if err != nil {
			return nil, fmt.Errorf("DIRECTOR_API_KEY_TENANT_MAP: %w", err)
		}
		cfg.TenantMap = tenants
	}

	salt, usedLegacy := resolveAuditSalt()
	if len(salt) == 0 {
		return nil, errors.New("audit salt resolved to empty value")
	}
	if usedLegacy {
		// The legacy default salt is predictable, so audit fingerprints become
		// forgeable/correlatable. Refuse it in strict mode (mirrors the Python
		// get_audit_salt(strict=production_mode) fail-fast); warn otherwise.
		if auditSaltStrict() {
			return nil, errors.New(
				"refusing the legacy default audit salt in strict mode: set " +
					"DIRECTOR_AUDIT_SALT or DIRECTOR_AUDIT_SALT_FILE",
			)
		}
		log.Println(
			"WARNING: using the legacy default audit salt; set DIRECTOR_AUDIT_SALT " +
				"(or DIRECTOR_AUDIT_SALT_FILE) before production",
		)
	}
	cfg.AuditSalt = salt

	if strings.HasPrefix(cfg.UpstreamURL, "http://") && !cfg.AllowHTTPUpstream {
		return nil, fmt.Errorf(
			"non-HTTPS upstream %q — set DIRECTOR_ALLOW_HTTP_UPSTREAM=1 to override",
			cfg.UpstreamURL,
		)
	}

	return cfg, nil
}

// EffectiveAPIKeys returns the keys authentication accepts: APIKeys, then
// each TenantMap key not among them, in sorted order. A configuration with
// only a tenant map still requires a key, as the Python server's does;
// enforcing APIKeys alone would let any request through.
func (c *Config) EffectiveAPIKeys() []string {
	keys := append([]string(nil), c.APIKeys...)
	listed := make(map[string]bool, len(keys))
	for _, k := range keys {
		listed[k] = true
	}
	bound := make([]string, 0, len(c.TenantMap))
	for k := range c.TenantMap {
		if !listed[k] {
			bound = append(bound, k)
		}
	}
	sort.Strings(bound)
	return append(keys, bound...)
}

// splitKeys splits a comma-separated key list, trimming each key and
// dropping empty ones.
func splitKeys(raw string) []string {
	parts := strings.Split(raw, ",")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if trimmed := strings.TrimSpace(p); trimmed != "" {
			out = append(out, trimmed)
		}
	}
	return out
}

// resolveAuditSalt returns the audit salt and whether it fell back to the
// legacy default (an explicit env value or salt file is preferred).
func resolveAuditSalt() (salt []byte, usedLegacy bool) {
	if explicit := os.Getenv("DIRECTOR_AUDIT_SALT"); explicit != "" {
		return []byte(explicit), false
	}
	if path := os.Getenv("DIRECTOR_AUDIT_SALT_FILE"); path != "" {
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, false
		}
		trimmed := strings.TrimSpace(string(data))
		if trimmed == "" {
			return nil, false
		}
		return []byte(trimmed), false
	}
	return []byte(legacyAuditSalt), true
}

// auditSaltStrict reports whether DIRECTOR_AUDIT_SALT_STRICT is set truthy, in
// which case the legacy default salt is refused (production fail-fast).
func auditSaltStrict() bool {
	v := strings.TrimSpace(os.Getenv("DIRECTOR_AUDIT_SALT_STRICT"))
	if v == "" {
		return false
	}
	strict, err := strconv.ParseBool(v)
	return err == nil && strict
}

// envOr returns the variable key, or fallback when it is unset or empty.
func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

// envBool reports whether the variable key is 1, true, yes or on, in any
// case.
func envBool(key string) bool {
	switch strings.ToLower(os.Getenv(key)) {
	case "1", "true", "yes", "on":
		return true
	}
	return false
}
