// SPDX-License-Identifier: Apache-2.0
// Commercial licence available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Director-Class AI — the client address, trusting forwarded headers only from known proxies

// Package clientip resolves the address a request came from. It trusts
// X-Forwarded-For only from configured proxies: with none configured, the
// client is the connection's peer, whatever the header says.
package clientip

import (
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/netip"
	"strings"
)

// Resolver resolves a request's client address against a list of trusted
// proxy ranges. The zero value trusts no proxy.
type Resolver struct {
	trusted []netip.Prefix
}

// New returns a Resolver that trusts X-Forwarded-For from peers in trusted.
func New(trusted []netip.Prefix) Resolver {
	return Resolver{trusted: append([]netip.Prefix(nil), trusted...)}
}

// Parse reads a comma-separated list of CIDR ranges or single addresses,
// such as "10.0.0.0/8, 192.0.2.7". An empty string is no range.
func Parse(raw string) ([]netip.Prefix, error) {
	var ranges []netip.Prefix
	for _, part := range strings.Split(raw, ",") {
		item := strings.TrimSpace(part)
		if item == "" {
			continue
		}
		if prefix, err := netip.ParsePrefix(item); err == nil {
			ranges = append(ranges, prefix.Masked())
			continue
		}
		addr, err := netip.ParseAddr(item)
		if err != nil {
			return nil, fmt.Errorf("trusted proxy %q is neither an address nor a CIDR range", item)
		}
		ranges = append(ranges, netip.PrefixFrom(addr.Unmap(), addr.Unmap().BitLen()))
	}
	return ranges, nil
}

// ClientIP returns the client address of req.
//
// A peer that is not a trusted proxy is the client, and its own
// X-Forwarded-For is ignored, since anyone can write that header. A trusted
// peer's X-Forwarded-For is walked from the right, the end its own proxy
// appended to, skipping trusted hops; the first hop that is not trusted is
// the client. The leftmost hop is never taken just for being first. If the
// walk finds no such hop, or finds one that is not an address, the peer is
// returned.
func (r Resolver) ClientIP(req *http.Request) string {
	peer := remoteHost(req.RemoteAddr)
	peerAddr, err := parseHop(peer)
	if err != nil || !r.trusts(peerAddr) {
		return peer
	}
	hops := forwardedHops(req.Header)
	for i := len(hops) - 1; i >= 0; i-- {
		addr, err := parseHop(hops[i])
		if err != nil {
			return peer
		}
		if !r.trusts(addr) {
			return addr.String()
		}
	}
	return peer
}

// trusts reports whether addr lies in a trusted range.
func (r Resolver) trusts(addr netip.Addr) bool {
	for _, prefix := range r.trusted {
		if prefix.Contains(addr) {
			return true
		}
	}
	return false
}

// remoteHost returns the host part of a RemoteAddr, or the whole value when
// it has no port.
func remoteHost(remote string) string {
	host, _, err := net.SplitHostPort(remote)
	if err != nil {
		return remote
	}
	return host
}

// forwardedHops returns every X-Forwarded-For hop, across repeated headers,
// in order.
func forwardedHops(header http.Header) []string {
	var hops []string
	for _, value := range header.Values("X-Forwarded-For") {
		for _, part := range strings.Split(value, ",") {
			if hop := strings.TrimSpace(part); hop != "" {
				hops = append(hops, hop)
			}
		}
	}
	return hops
}

// errNotAnAddress reports a hop that is not an address.
var errNotAnAddress = errors.New("not an address")

// parseHop parses one hop as an address, with or without a port, IPv4-mapped
// IPv6 unmapped.
func parseHop(hop string) (netip.Addr, error) {
	if addr, err := netip.ParseAddr(hop); err == nil {
		return addr.Unmap(), nil
	}
	if addrPort, err := netip.ParseAddrPort(hop); err == nil {
		return addrPort.Addr().Unmap(), nil
	}
	return netip.Addr{}, errNotAnAddress
}
