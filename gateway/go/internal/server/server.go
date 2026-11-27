// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — gateway HTTP server assembly

// Package server wires the gateway middleware chain: request-ID →
// audit → auth → rate limit → proxy. The chain is deliberately short;
// every piece can be tested in isolation.
package server

import (
	"net/http"
	"time"

	"github.com/anulum/director-ai/gateway/internal/audit"
	"github.com/anulum/director-ai/gateway/internal/auth"
	"github.com/anulum/director-ai/gateway/internal/clientip"
	"github.com/anulum/director-ai/gateway/internal/config"
	"github.com/anulum/director-ai/gateway/internal/proxy"
	"github.com/anulum/director-ai/gateway/internal/ratelimit"
	"github.com/anulum/director-ai/gateway/internal/risk"
	"github.com/anulum/director-ai/gateway/internal/scoring"
)

// Components bundles the wired middleware so callers can assemble a
// server once and reuse it for tests.
type Components struct {
	// Config is the configuration the gateway was built from.
	Config *config.Config
	// Auth authenticates keys and binds tenants.
	Auth *auth.Middleware
	// Rate limits each key's requests.
	Rate *ratelimit.Limiter
	// Proxy forwards requests to the upstream.
	Proxy *proxy.Client
	// Audit records every request.
	Audit *audit.Logger
	// Scoring is the gRPC scoring client; nil when scoring is off.
	Scoring *scoring.Client
	// Outcomes counts the scoring middleware's refusals and unscored
	// forwards; /metrics serves them.
	Outcomes *scoring.Outcomes
	// Risk is the risk budget middleware; nil when it is off.
	Risk *risk.Middleware
	// Handler is the assembled middleware chain.
	Handler http.Handler
}

// Build builds the middleware chain from a resolved config.
// auditLogger receives every audit record; tests pass one that writes to
// a buffer so they can read the records back.
func Build(cfg *config.Config, auditLogger *audit.Logger) (*Components, error) {
	prx, err := proxy.New(cfg.UpstreamURL, cfg.UpstreamTimeout)
	if err != nil {
		return nil, err
	}
	authMW := auth.New(cfg.EffectiveAPIKeys(), cfg.AuditSalt)
	authMW.SetTenantMap(cfg.TenantMap)
	rate := ratelimit.New(cfg.RateLimitRPM, cfg.RateLimitBurst)
	// One resolver for the rate limiter and the upstream's X-Forwarded-For,
	// trusting the forwarded header only from the configured proxies.
	clients := clientip.New(cfg.TrustedProxies)
	rate.SetClientIP(clients.ClientIP)
	prx.SetClientIP(clients.ClientIP)

	outcomes := scoring.NewOutcomes()
	var scoringClient *scoring.Client
	var scoringMW *scoring.Middleware
	if cfg.ScoringAddr != "" {
		scoringClient, err = scoring.Dial(cfg.ScoringAddr, cfg.ScoringTimeout)
		if err != nil {
			return nil, err
		}
		scoringMW = &scoring.Middleware{
			Scorer:          scoringClient,
			Timeout:         cfg.ScoringTimeout,
			ThresholdHeader: "X-Coherence-Threshold",
			Tenant:          auth.TenantFromContext,
			// The zero values refuse streams and fail closed; only an
			// explicit setting restores either old behaviour.
			PassthroughStreams: cfg.StreamPolicy == config.StreamPassthroughUnscored,
			FailOpen:           cfg.ScoringFailure == config.ScoringFailOpen,
			Outcomes:           outcomes,
		}
	}

	var riskMW *risk.Middleware
	if cfg.RiskEnabled {
		budget, err := risk.NewBudget(
			cfg.RiskAllowance, cfg.RiskWindowSeconds, nil,
		)
		if err != nil {
			return nil, err
		}
		riskMW = risk.NewMiddleware(risk.NewScorer(), budget)
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/health", health)
	mux.HandleFunc("/healthz", health)
	mux.HandleFunc("/ready", health)
	mux.Handle("/metrics", metrics(outcomes))
	mux.Handle("/v1/", http.HandlerFunc(prx.Forward))

	// Middleware order: outer → inner. Request flows from the
	// outermost wrapper inward; the audit middleware must run after
	// auth so it can read the fingerprint the latter stamps onto the
	// request context, but it must wrap the rate limiter so 429s get
	// logged too. Scoring, when enabled, wraps the proxy so it sees
	// the assistant message after the upstream returns. Risk runs
	// between auth and rate so obvious attacks are rejected before
	// the token bucket or the upstream call, and the budget
	// reservation key is the authenticated fingerprint. Final chain:
	//   requestID → auth → audit → risk → rate → scoring → mux
	var handler http.Handler = mux
	if scoringMW.Enabled() {
		handler = scoringMW.Handler(handler)
	}
	handler = rate.Handler(handler, auth.FingerprintFromContext)
	if riskMW.Enabled() {
		handler = riskMW.Handler(handler)
	}
	handler = auditMiddleware(auditLogger, cfg.UpstreamURL)(handler)
	handler = authMW.Handler(handler)
	handler = requestIDMiddleware(handler)

	return &Components{
		Config:   cfg,
		Auth:     authMW,
		Rate:     rate,
		Proxy:    prx,
		Audit:    auditLogger,
		Scoring:  scoringClient,
		Outcomes: outcomes,
		Risk:     riskMW,
		Handler:  handler,
	}, nil
}

// Run starts an HTTP server on the configured listen address and
// blocks until the server exits.
func Run(cfg *config.Config, auditLogger *audit.Logger) error {
	c, err := Build(cfg, auditLogger)
	if err != nil {
		return err
	}
	srv := &http.Server{
		Addr:              cfg.ListenAddr,
		Handler:           c.Handler,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       60 * time.Second,
		WriteTimeout:      0, // zero = streaming responses may run long
		IdleTimeout:       120 * time.Second,
	}
	return srv.ListenAndServe()
}

// metrics serves the scoring outcomes in the Prometheus text format. The
// path is open, like the health endpoints: the counts carry no tenant,
// key or request data.
func metrics(outcomes *scoring.Outcomes) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		w.WriteHeader(http.StatusOK)
		_ = outcomes.WritePrometheus(w)
	})
}

// health answers the health endpoints with {"status":"ok"}.
func health(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(`{"status":"ok"}`))
}
