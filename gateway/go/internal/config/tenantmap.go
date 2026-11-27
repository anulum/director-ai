// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — the gateway's API-key-to-tenant map

// Package config also parses the API-key-to-tenant map.
package config

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"regexp"
	"strings"
	"unicode"
)

// TenantIDRule describes the shared tenant-id format in words.
const TenantIDRule = "1-128 chars: letters, numbers, dot, underscore, colon, dash"

// tenantIDPattern is the shared tenant-id format as a regular expression.
var tenantIDPattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$`)

// ValidTenantID reports whether id has the shared tenant-id format: 1 to 128
// letters, numbers, dots, underscores, colons and dashes, starting with a
// letter or number. The Python server checks the same format.
func ValidTenantID(id string) bool {
	return tenantIDPattern.MatchString(id)
}

// ParseTenantMap parses a JSON object mapping API keys to tenant ids, with the
// rules of the Python server's load_api_key_tenant_map: every key non-blank
// and unpadded, no key repeated (JSON would keep only its last tenant), and
// every tenant id in the shared format. An error names the entry's position,
// never its key, which is a secret.
func ParseTenantMap(raw string) (map[string]string, error) {
	dec := json.NewDecoder(strings.NewReader(raw))
	start, err := dec.Token()
	if err != nil {
		return nil, errors.New("api_key_tenant_map is not valid JSON")
	}
	if delim, ok := start.(json.Delim); !ok || delim != '{' {
		return nil, errors.New(
			"api_key_tenant_map must be a JSON object mapping API keys to tenant ids",
		)
	}
	entries := map[string]string{}
	for position := 0; dec.More(); position++ {
		token, err := dec.Token()
		if err != nil {
			return nil, errors.New("api_key_tenant_map is not valid JSON")
		}
		key, ok := token.(string)
		if !ok {
			return nil, errors.New("api_key_tenant_map is not valid JSON")
		}
		var value json.RawMessage
		if err := dec.Decode(&value); err != nil {
			return nil, errors.New("api_key_tenant_map is not valid JSON")
		}
		if trimPythonSpace(key) == "" {
			return nil, fmt.Errorf("api_key_tenant_map entry %d: the API key is blank", position)
		}
		if key != trimPythonSpace(key) {
			return nil, fmt.Errorf(
				"api_key_tenant_map entry %d: the API key has leading or trailing "+
					"whitespace, so no request can present it", position,
			)
		}
		if _, seen := entries[key]; seen {
			return nil, fmt.Errorf(
				"api_key_tenant_map entry %d: the API key repeats an earlier entry", position,
			)
		}
		tenant, isString := tenantString(value)
		if !isString || !ValidTenantID(tenant) {
			return nil, fmt.Errorf(
				"api_key_tenant_map entry %d: the tenant id must be %s, "+
					"starting with a letter or number", position, TenantIDRule,
			)
		}
		entries[key] = tenant
	}
	if end, err := dec.Token(); err != nil || end != json.Delim('}') {
		return nil, errors.New("api_key_tenant_map is not valid JSON")
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, errors.New("api_key_tenant_map is not valid JSON")
	}
	return entries, nil
}

// trimPythonSpace trims what Python's str.strip trims: Go's Unicode white
// space and the four separators U+001C to U+001F, which Python counts as
// white space and Go does not. A key padded with one is refused by both.
func trimPythonSpace(s string) string {
	return strings.TrimFunc(s, func(r rune) bool {
		return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f)
	})
}

// tenantString returns value as a Go string when it is a JSON string.
func tenantString(value json.RawMessage) (string, bool) {
	trimmed := bytes.TrimSpace(value)
	if len(trimmed) == 0 || trimmed[0] != '"' {
		return "", false
	}
	var tenant string
	if err := json.Unmarshal(trimmed, &tenant); err != nil {
		return "", false
	}
	return tenant, true
}
