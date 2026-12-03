# Security Policy

## Scope

`krylov-sqd-spin` is a scientific computing and quantum algorithm simulation library. It executes local numerical linear algebra and circuit emulation without opening network sockets, persisting credentials, or executing untrusted remote code.

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

If you discover a numerical stability flaw, unsafe deserialization path, or dependency vulnerability:

1. **Do not** disclose exploit details in public issues before a patch is released.
2. Open a private GitHub Security Advisory on the repository or contact the maintainer directly via the profile email.
3. Include reproduction steps, Python/NumPy/SciPy environment details, and expected vs. observed behavior.
