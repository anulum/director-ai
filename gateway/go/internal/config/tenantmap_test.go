// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — the tenant map parses as the Python server's does

package config

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// tenantMapCase is one entry of the fixture both languages read.
type tenantMapCase struct {
	// Name labels the case's subtest.
	Name string `json:"name"`
	// Raw is the map's JSON text.
	Raw string `json:"raw"`
	// Valid says whether both validators accept the map.
	Valid bool `json:"valid"`
	// Map is what a valid map parses to.
	Map map[string]string `json:"map"`
	// Error is a phrase both refusals contain; empty pins none.
	Error string `json:"error"`
}

// The fixture lives with the Python tests at the repository root, so the Go
// and Python validators are held to the same cases.
func loadTenantMapCases(t *testing.T) []tenantMapCase {
	t.Helper()
	path := filepath.Join("..", "..", "..", "..", "tests", "fixtures", "api_key_tenant_maps.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read the shared fixture: %v", err)
	}
	var doc struct {
		Cases []tenantMapCase `json:"cases"`
	}
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatalf("parse the shared fixture: %v", err)
	}
	if len(doc.Cases) == 0 {
		t.Fatal("the shared fixture has no cases")
	}
	return doc.Cases
}

// TestParseTenantMap_SharedFixture holds ParseTenantMap to every case of the
// fixture the Python loader's test reads.
func TestParseTenantMap_SharedFixture(t *testing.T) {
	cases := loadTenantMapCases(t)
	kinds := map[bool]bool{}
	for _, c := range cases {
		kinds[c.Valid] = true
	}
	if !kinds[true] || !kinds[false] {
		t.Fatal("the shared fixture needs valid and invalid cases")
	}
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			got, err := ParseTenantMap(c.Raw)
			if c.Valid {
				if err != nil {
					t.Fatalf("valid map refused: %v", err)
				}
				if !reflect.DeepEqual(got, c.Map) {
					t.Fatalf("parsed %v, want %v", got, c.Map)
				}
				return
			}
			if err == nil {
				t.Fatalf("invalid map accepted as %v", got)
			}
			if c.Error != "" && !strings.Contains(err.Error(), c.Error) {
				t.Fatalf("refused with %q, want the phrase %q", err, c.Error)
			}
		})
	}
}

// TestParseTenantMap_ErrorNamesPositionNeverKey checks that a refusal names
// the entry's position and never its key.
func TestParseTenantMap_ErrorNamesPositionNeverKey(t *testing.T) {
	_, err := ParseTenantMap(`{"key-secret-1": "acme", "key-secret-2": "acme/evil"}`)
	if err == nil {
		t.Fatal("a bad tenant id was accepted")
	}
	if !strings.Contains(err.Error(), "entry 1") || strings.Contains(err.Error(), "key-secret") {
		t.Fatalf("the error must name the position and never the key: %v", err)
	}
}

// TestLoad_TenantMapFromEnvironment checks that Load reads the map, and
// refuses a bad one naming the variable.
func TestLoad_TenantMapFromEnvironment(t *testing.T) {
	isolateEnv(t)
	t.Setenv("DIRECTOR_API_KEY_TENANT_MAP", `{"key-a": "acme"}`)
	cfg, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	if cfg.TenantMap["key-a"] != "acme" {
		t.Fatalf("tenant map not loaded: %v", cfg.TenantMap)
	}

	t.Setenv("DIRECTOR_API_KEY_TENANT_MAP", `{"key-a": ""}`)
	if _, err := Load(); err == nil || !strings.Contains(err.Error(), "DIRECTOR_API_KEY_TENANT_MAP") {
		t.Fatalf("a bad map must refuse to load, naming the variable: %v", err)
	}
}

// TestEffectiveAPIKeys_IncludeTheTenantMapKeys checks that the map's keys are
// API keys too, after APIKeys and in sorted order.
func TestEffectiveAPIKeys_IncludeTheTenantMapKeys(t *testing.T) {
	cfg := &Config{
		APIKeys:   []string{"key-a", "key-b"},
		TenantMap: map[string]string{"key-c": "acme", "key-a": "acme"},
	}
	got := cfg.EffectiveAPIKeys()
	want := []string{"key-a", "key-b", "key-c"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("effective keys %v, want %v", got, want)
	}

	mapOnly := &Config{TenantMap: map[string]string{"key-z": "acme", "key-y": "globex"}}
	if got := mapOnly.EffectiveAPIKeys(); !reflect.DeepEqual(got, []string{"key-y", "key-z"}) {
		t.Fatalf("a map-only config must still require its keys: %v", got)
	}
}
