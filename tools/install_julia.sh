#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — verified Julia toolchain installation

set -euo pipefail

: "${RUNNER_TEMP:?RUNNER_TEMP must name the job temporary directory}"
: "${GITHUB_PATH:?GITHUB_PATH must name the job path file}"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]] ||
   ! getconf GNU_LIBC_VERSION >/dev/null; then
    printf '%s\n' 'The pinned Julia build requires Linux x86_64 with glibc.' >&2
    exit 2
fi

tools_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=$(mktemp -d "${RUNNER_TEMP}/director-julia.XXXXXXXX")

# Publish a path only after all downloads and native checks have passed.
cleanup_failed_install() {
    if (( $? != 0 )); then
        rm -rf -- "$root"
    fi
}
trap cleanup_failed_install EXIT

# Use the distribution checksum and the checksums in the two tagged JLL registries.
download_verified() {
    local url=$1 digest=$2 archive=$3
    curl --proto '=https' --proto-redir '=https' --tlsv1.2 --location \
        --fail --silent --show-error --retry 3 --retry-connrefused \
        --connect-timeout 20 --max-time 300 --output "$archive" "$url"
    printf '%s  %s\n' "$digest" "$archive" | sha256sum --check --strict
}

download_verified \
    'https://julialang-s3.julialang.org/bin/linux/x64/1.13/julia-1.13.4-linux-x86_64.tar.gz' \
    cf1658f13b91facccd57d41464d7125a0e48a1d24f49062d71532d04d4ec4130 "$root/julia.tar.gz"
download_verified \
    'https://github.com/JuliaBinaryWrappers/OpenSSL_jll.jl/releases/download/OpenSSL-v3.5.10%2B0/OpenSSL.v3.5.10.x86_64-linux-gnu.tar.gz' \
    f8654623e774858f4a485e934978881a6f02d8f2639d9a0ee2166393376d6a72 "$root/openssl.tar.gz"
download_verified \
    'https://github.com/JuliaBinaryWrappers/LibCURL_jll.jl/releases/download/LibCURL-v8.23.0%2B0/LibCURL.v8.23.0.x86_64-linux-gnu.tar.gz' \
    97a3b0d65c9e03a30bfdc89185ddf1ef0fe14b7e1a95d93d8ffc9cf57fb2a161 "$root/libcurl.tar.gz"
download_verified \
    'https://github.com/JuliaBinaryWrappers/PCRE2_jll.jl/releases/download/PCRE2-v10.49.1%2B0/PCRE2.v10.49.1.x86_64-linux-gnu.tar.gz' \
    81a9d677e1a6e4ecb7f876d7fe941a5fc8d233c6c519bbdf8c1710da9929ae9b "$root/pcre2.tar.gz"
download_verified \
    'https://github.com/JuliaBinaryWrappers/Zlib_jll.jl/releases/download/Zlib-v1.4.2/Zlib.v1.4.2.x86_64-linux-gnu.tar.gz' \
    95d4227d5986d75adf4da5f76adcc9e60605a48897d68b47d5f036dc10d750b8 "$root/zlib.tar.gz"

# Until the Julia distribution ships these fixes, replace its bundled SONAMEs
# in the job-local runtime and record the effective stdlib package versions.
tar -xzf "$root/julia.tar.gz" -C "$root"
runtime="$root/julia-1.13.4"
mkdir -- "$root/jll"
tar -xzf "$root/openssl.tar.gz" -C "$root/jll" lib/libssl.so.3 lib/libcrypto.so.3
tar -xzf "$root/libcurl.tar.gz" -C "$root/jll" lib/libcurl.so.4.8.0
tar -xzf "$root/pcre2.tar.gz" -C "$root/jll" lib/libpcre2-8.so.0.16.1
tar -xzf "$root/zlib.tar.gz" -C "$root/jll" lib/libz.so.1.4
install -m 755 -- "$root/jll/lib/libssl.so.3" "$runtime/lib/julia/libssl.so.3"
install -m 755 -- "$root/jll/lib/libcrypto.so.3" "$runtime/lib/julia/libcrypto.so.3"
install -m 755 -- "$root/jll/lib/libcurl.so.4.8.0" "$runtime/lib/julia/libcurl.so.4.8.0"
# The patched PCRE2 and zlib keep their sonames (libpcre2-8.so.0, libz.so.1); the runtime's
# links move to them and the replaced files are removed, so nothing can load the old copies.
install -m 755 -- "$root/jll/lib/libpcre2-8.so.0.16.1" "$runtime/lib/julia/libpcre2-8.so.0.16.1"
ln -sfn -- libpcre2-8.so.0.16.1 "$runtime/lib/julia/libpcre2-8.so.0"
ln -sfn -- libpcre2-8.so.0.16.1 "$runtime/lib/julia/libpcre2-8.so"
rm -f -- "$runtime/lib/julia/libpcre2-8.so.0.15.0"
install -m 755 -- "$root/jll/lib/libz.so.1.4" "$runtime/lib/julia/libz.so.1.4"
ln -sfn -- libz.so.1.4 "$runtime/lib/julia/libz.so.1"
rm -f -- "$runtime/lib/julia/libz.so.1.3.2"

stdlib="$runtime/share/julia/stdlib/v1.13"
sed -i 's/^version = "3\.5\.8+0"$/version = "3.5.10+0"/' "$stdlib/OpenSSL_jll/Project.toml"
sed -i 's/^version = "8\.22\.0+0"$/version = "8.23.0+0"/' "$stdlib/LibCURL_jll/Project.toml"
sed -i 's/^version = "10\.47\.0+0"$/version = "10.49.1+0"/' "$stdlib/PCRE2_jll/Project.toml"
sed -i 's/^version = "1\.3\.2+0"$/version = "1.4.2"/' "$stdlib/Zlib_jll/Project.toml"
JULIA_LOAD_PATH=@stdlib "$runtime/bin/julia" --startup-file=no --history-file=no \
    "$tools_dir/julia_tuner/verify_runtime.jl" "$tools_dir/julia_tuner/Manifest.toml" \
    "$tools_dir/quality_ratchet_julia/Manifest.toml"
rm -rf -- "$root/jll" "$root/julia.tar.gz" "$root/openssl.tar.gz" "$root/libcurl.tar.gz" \
    "$root/pcre2.tar.gz" "$root/zlib.tar.gz"
printf '%s\n' "$runtime/bin" >> "$GITHUB_PATH"
