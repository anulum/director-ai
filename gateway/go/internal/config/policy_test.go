// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — streams are refused and scoring fails closed unless set otherwise

package config

import (
	"strings"
	"testing"
)

// TestLoad_PoliciesDefaultToRefuseAndFailClosed checks that streams are
// refused and scoring fails closed by default.
func TestLoad_PoliciesDefaultToRefuseAndFailClosed(t *testing.T) {
	isolateEnv(t)
	cfg, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	if cfg.StreamPolicy != StreamRefuse || cfg.ScoringFailure != ScoringFailClosed {
		t.Fatalf("defaults %q and %q; want refuse and fail_closed", cfg.StreamPolicy, cfg.ScoringFailure)
	}
}

// TestLoad_PoliciesAreRestorableExplicitly checks that both old behaviours can
// be set explicitly.
func TestLoad_PoliciesAreRestorableExplicitly(t *testing.T) {
	isolateEnv(t)
	t.Setenv("DIRECTOR_STREAM_POLICY", "passthrough_unscored")
	t.Setenv("DIRECTOR_SCORING_FAILURE", "fail_open")
	cfg, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	if cfg.StreamPolicy != StreamPassthroughUnscored || cfg.ScoringFailure != ScoringFailOpen {
		t.Fatalf("loaded %q and %q", cfg.StreamPolicy, cfg.ScoringFailure)
	}
}

// TestLoad_UnknownPoliciesAreRefused checks that an unknown value of either
// variable is refused, naming the variable.
func TestLoad_UnknownPoliciesAreRefused(t *testing.T) {
	for _, variable := range []string{"DIRECTOR_STREAM_POLICY", "DIRECTOR_SCORING_FAILURE"} {
		isolateEnv(t)
		t.Setenv(variable, "sometimes")
		if _, err := Load(); err == nil || !strings.Contains(err.Error(), variable) {
			t.Fatalf("%s=sometimes: %v; want an error naming the variable", variable, err)
		}
	}
}
