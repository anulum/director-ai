// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — the trusted proxies load from the environment

package config

import (
	"strings"
	"testing"
)

// TestLoad_TrustsNoProxyByDefault checks the default: no trusted proxy.
func TestLoad_TrustsNoProxyByDefault(t *testing.T) {
	isolateEnv(t)
	cfg, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.TrustedProxies) != 0 {
		t.Fatalf("trusted proxies %v; want none by default", cfg.TrustedProxies)
	}
}

// TestLoad_ReadsTheTrustedProxies checks that DIRECTOR_TRUSTED_PROXIES loads
// ranges and addresses, and that a bad entry refuses to load, naming the
// variable.
func TestLoad_ReadsTheTrustedProxies(t *testing.T) {
	isolateEnv(t)
	t.Setenv("DIRECTOR_TRUSTED_PROXIES", "10.0.0.0/8, 192.0.2.7")
	cfg, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.TrustedProxies) != 2 || cfg.TrustedProxies[1].String() != "192.0.2.7/32" {
		t.Fatalf("trusted proxies %v", cfg.TrustedProxies)
	}

	t.Setenv("DIRECTOR_TRUSTED_PROXIES", "10.0.0.0/8, nonsense")
	if _, err := Load(); err == nil || !strings.Contains(err.Error(), "DIRECTOR_TRUSTED_PROXIES") {
		t.Fatalf("a bad range must refuse to load, naming the variable: %v", err)
	}
}
