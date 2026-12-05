# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — Julia runtime and lock verification

import LibCURL_jll
import OpenSSL_jll
import PCRE2_jll
import Zlib_jll
import TOML
using SHA: sha256

"""Verify the loaded Julia libraries and their entries in the supplied project locks."""
function verify_runtime(tuner_lock::AbstractString, analyzer_lock::AbstractString)
    Sys.islinux() && Sys.ARCH == :x86_64 || error("Unexpected Julia runtime platform")
    VERSION == VersionNumber("1.13.4") || error("Unexpected Julia version: $VERSION")
    library_dir = realpath(joinpath(Sys.BINDIR, "..", "lib", "julia"))
    paths = (OpenSSL_jll.libssl_path, OpenSSL_jll.libcrypto_path, LibCURL_jll.libcurl_path,
             PCRE2_jll.libpcre2_8_path, Zlib_jll.libz_path)
    for path in paths
        dirname(realpath(path)) == library_dir || error("Library loaded outside Julia: $path")
    end

    openssl = unsafe_string(ccall((:OpenSSL_version, OpenSSL_jll.libcrypto), Cstring, (Cint,), 0))
    startswith(openssl, "OpenSSL 3.5.10 ") || error("Unexpected loaded OpenSSL: $openssl")
    curl = unsafe_string(ccall((:curl_version, LibCURL_jll.libcurl), Cstring, ()))
    startswith(curl, "libcurl/8.23.0 OpenSSL/3.5.10 zlib/1.4 ") || error("Unexpected loaded LibCURL: $curl")
    pcre2_buffer = zeros(UInt8, 64)
    pcre2_length = ccall((:pcre2_config_8, PCRE2_jll.libpcre2_8), Cint, (UInt32, Ptr{UInt8}), 11, pcre2_buffer)
    pcre2_length > 1 || error("Loaded PCRE2 reports no version")
    pcre2 = String(pcre2_buffer[1:pcre2_length - 1])
    startswith(pcre2, "10.49 ") || error("Unexpected loaded PCRE2: $pcre2")
    zlib = unsafe_string(ccall((:zlibVersion, Zlib_jll.libz), Cstring, ()))
    zlib == "1.4" || error("Unexpected loaded zlib: $zlib")

    packages = (("OpenSSL_jll", pkgversion(OpenSSL_jll), VersionNumber("3.5.10+0")),
                ("LibCURL_jll", pkgversion(LibCURL_jll), VersionNumber("8.23.0+0")),
                ("PCRE2_jll", pkgversion(PCRE2_jll), VersionNumber("10.49.1+0")),
                ("Zlib_jll", pkgversion(Zlib_jll), VersionNumber("1.4.2")))
    for (name, installed, expected) in packages
        installed == expected || error("Unexpected installed $name version: $installed")
    end
    for path in (tuner_lock, analyzer_lock)
        dependencies = TOML.parsefile(path)["deps"]
        for (name, _, expected) in packages
            locked = only(dependencies[name])["version"]
            locked == string(expected) || error("$name lock in $path does not match $expected: $locked")
        end
    end
    digests = map(paths) do path
        open(path) do library
            bytes2hex(sha256(library))
        end
    end
    println(join(("julia-runtime-v2", "linux-x64", digests..., curl), '\t'))
end

verify_runtime(ARGS...)
