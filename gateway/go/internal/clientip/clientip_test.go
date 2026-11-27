// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — the forwarded header is trusted only from trusted proxies

package clientip

import (
	"net/http/httptest"
	"strings"
	"testing"
)

// resolve returns the client address of a request from remote with the
// X-Forwarded-For header values, under the trusted ranges.
func resolve(t *testing.T, trusted, remote string, forwarded ...string) string {
	t.Helper()
	ranges, err := Parse(trusted)
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	req.RemoteAddr = remote
	for _, value := range forwarded {
		req.Header.Add("X-Forwarded-For", value)
	}
	return New(ranges).ClientIP(req)
}

// TestClientIP_WithNoTrustedProxyTheHeaderIsIgnored checks that a client's own
// X-Forwarded-For never names its address.
func TestClientIP_WithNoTrustedProxyTheHeaderIsIgnored(t *testing.T) {
	if got := resolve(t, "", "198.51.100.7:4321", "203.0.113.5, 10.0.0.1"); got != "198.51.100.7" {
		t.Fatalf("got %q; want the peer", got)
	}
}

// TestClientIP_AnUntrustedPeerIsTheClient checks that a peer outside the
// trusted ranges is the client even when other proxies are trusted.
func TestClientIP_AnUntrustedPeerIsTheClient(t *testing.T) {
	if got := resolve(t, "10.0.0.0/8", "198.51.100.7:4321", "203.0.113.5"); got != "198.51.100.7" {
		t.Fatalf("got %q; want the untrusted peer", got)
	}
}

// TestClientIP_ATrustedPeerIsWalkedFromTheRight checks that the hop its proxy
// appended is the client, and the client's own leftmost claim is not.
func TestClientIP_ATrustedPeerIsWalkedFromTheRight(t *testing.T) {
	got := resolve(t, "10.0.0.0/8", "10.0.0.9:443", "6.6.6.6, 203.0.113.5")
	if got != "203.0.113.5" {
		t.Fatalf("got %q; want the hop the trusted proxy appended", got)
	}
}

// TestClientIP_TrustedHopsAreSkipped checks that a chain of trusted proxies is
// walked past to the first untrusted hop.
func TestClientIP_TrustedHopsAreSkipped(t *testing.T) {
	got := resolve(t, "10.0.0.0/8, 192.0.2.7", "10.0.0.9:443", "6.6.6.6, 203.0.113.5, 192.0.2.7", "10.1.1.1")
	if got != "203.0.113.5" {
		t.Fatalf("got %q; want the first untrusted hop from the right, across repeated headers", got)
	}
}

// TestClientIP_AllTrustedOrNoHeaderFallsBackToThePeer checks the two cases
// with no untrusted hop.
func TestClientIP_AllTrustedOrNoHeaderFallsBackToThePeer(t *testing.T) {
	if got := resolve(t, "10.0.0.0/8", "10.0.0.9:443", "10.2.2.2"); got != "10.0.0.9" {
		t.Fatalf("all hops trusted: got %q; want the peer", got)
	}
	if got := resolve(t, "10.0.0.0/8", "10.0.0.9:443"); got != "10.0.0.9" {
		t.Fatalf("no header: got %q; want the peer", got)
	}
}

// TestClientIP_AnUnparsableHopFallsBackToThePeer checks that a hop that is not
// an address ends the walk at the peer.
func TestClientIP_AnUnparsableHopFallsBackToThePeer(t *testing.T) {
	if got := resolve(t, "10.0.0.0/8", "10.0.0.9:443", "203.0.113.5, unknown"); got != "10.0.0.9" {
		t.Fatalf("got %q; want the peer", got)
	}
}

// TestClientIP_IPv6AndPortsAndMappedAddresses checks address forms.
func TestClientIP_IPv6AndPortsAndMappedAddresses(t *testing.T) {
	if got := resolve(t, "2001:db8::/32", "[2001:db8::1]:443", "2001:db8:ffff::5", "[2606:4700::1]:5555"); got != "2606:4700::1" {
		t.Fatalf("got %q; want the IPv6 client without its port", got)
	}
	if got := resolve(t, "10.0.0.0/8", "[::ffff:10.0.0.9]:443", "203.0.113.5"); got != "203.0.113.5" {
		t.Fatalf("got %q; an IPv4-mapped trusted peer must be trusted", got)
	}
}

// TestClientIP_APeerWithoutAPort checks a RemoteAddr with no port: an address
// is used whole and walked as usual, and a peer that is not an address, such
// as a Unix socket's, is never trusted.
func TestClientIP_APeerWithoutAPort(t *testing.T) {
	if got := resolve(t, "", "198.51.100.7", "203.0.113.5"); got != "198.51.100.7" {
		t.Fatalf("got %q; want the whole peer address", got)
	}
	if got := resolve(t, "10.0.0.0/8", "10.0.0.9", "203.0.113.5"); got != "203.0.113.5" {
		t.Fatalf("got %q; a trusted peer without a port must still be walked", got)
	}
	if got := resolve(t, "0.0.0.0/0, ::/0", "@", "203.0.113.5"); got != "@" {
		t.Fatalf("got %q; a peer that is not an address must not trust the header", got)
	}
}

// TestParse_RefusesAnInvalidRange checks that a bad entry is an error naming it.
func TestParse_RefusesAnInvalidRange(t *testing.T) {
	_, err := Parse("10.0.0.0/8, not-a-range")
	if err == nil || !strings.Contains(err.Error(), "not-a-range") {
		t.Fatalf("got %v; want an error naming the entry", err)
	}
	ranges, err := Parse(" 192.0.2.7 ,,10.0.0.0/8 ")
	if err != nil || len(ranges) != 2 || ranges[0].Bits() != 32 {
		t.Fatalf("got %v, %v; want a /32 and a /8", ranges, err)
	}
}
