# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` | Yes |

## Reporting a Vulnerability

If you discover a security vulnerability in ChatWithTender, please **do not** open a public GitHub issue with exploit details.

Instead, report it privately via GitHub Security Advisories (**Security -> Advisories -> Report a vulnerability**) on this repository. We will acknowledge reports within 48 hours and work on a fix promptly.

## Threat Model Summary

- Untrusted PDF uploads are validated (`application/pdf`, `%PDF-` magic bytes, 50 MB size limit, 300-page limit, no encryption, character-count cap) and stored under generated UUIDs.
- Document text is treated as untrusted input to defend against prompt injection.
- Production deployments require `ENV=production` and `API_KEY` authentication with per-IP rate limiting.

See [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md) for the full threat model.
