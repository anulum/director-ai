// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — auth context helpers

// Package auth keeps the fingerprint and the tenant of an authenticated
// request in its context.
package auth

import "context"

// withFingerprint marks ctx authenticated, with the key fingerprint fp.
func withFingerprint(ctx context.Context, fp string) context.Context {
	ctx = context.WithValue(ctx, KeyFingerprint, fp)
	ctx = context.WithValue(ctx, KeyAuthenticated, true)
	return ctx
}

// withTenant records the tenant the request's key is bound to.
func withTenant(ctx context.Context, tenant string) context.Context {
	return context.WithValue(ctx, KeyTenant, tenant)
}
