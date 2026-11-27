// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — the proxies whose forwarded header the gateway trusts

// Package config also reads the trusted proxy ranges.
package config

import (
	"net/netip"

	"github.com/anulum/director-ai/gateway/internal/clientip"
)

// parseTrustedProxies reads DIRECTOR_TRUSTED_PROXIES with the client-address
// resolver's own parser, so the two accept the same ranges.
func parseTrustedProxies(raw string) ([]netip.Prefix, error) {
	return clientip.Parse(raw)
}
