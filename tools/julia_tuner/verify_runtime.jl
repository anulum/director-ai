# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — Julia runtime and lock verification

import LibCURL_jll
import OpenSSL_jll
import TOML
using SHA: sha256

"""Verify the loaded Julia libraries and their entries in the supplied project locks."""
function verify_runtime(tuner_lock::AbstractString, analyzer_lock::AbstractString)
    Sys.islinux() && Sys.ARCH == :x86_64 || error("Unexpected Julia runtime platform")
    VERSION == VersionNumber("1.13.4") || error("Unexpected Julia version: $VERSION")
    library_dir = realpath(joinpath(Sys.BINDIR, "..", "lib", "julia"))
    paths = (OpenSSL_jll.libssl_path, OpenSSL_jll.libcrypto_path, LibCURL_jll.libcurl_path)
    for path in paths
        dirname(realpath(path)) == library_dir || error("Library loaded outside Julia: $path")
    end

    openssl = unsafe_string(ccall((:OpenSSL_version, OpenSSL_jll.libcrypto), Cstring, (Cint,), 0))
    startswith(openssl, "OpenSSL 3.5.10 ") || error("Unexpected loaded OpenSSL: $openssl")
    curl = unsafe_string(ccall((:curl_version, LibCURL_jll.libcurl), Cstring, ()))
    startswith(curl, "libcurl/8.23.0 OpenSSL/3.5.10 ") || error("Unexpected loaded LibCURL: $curl")

    packages = (("OpenSSL_jll", pkgversion(OpenSSL_jll), VersionNumber("3.5.10+0")),
                ("LibCURL_jll", pkgversion(LibCURL_jll), VersionNumber("8.23.0+0")))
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
    println(join(("julia-runtime-v1", "linux-x64", digests..., curl), '\t'))
end

verify_runtime(ARGS...)
