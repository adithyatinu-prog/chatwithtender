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

## Known Unpatched Upstream Advisories (`pip-audit`)

CI runs `pip-audit --skip-editable` on every push and PR. Only upstream advisories with **no fixed release on PyPI** are temporarily ignored in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (re-check date: **2027-01-20**):

- **`orjson` (`3.13.0`, transitive via `chromadb`):** `PYSEC-2026-4403`, `PYSEC-2026-4404`, `PYSEC-2026-4405`, `PYSEC-2026-4406` — `3.13.0` is the latest release on PyPI (`last_affected: 3.13.0`). Re-check: `2027-01-20`.
- **`pillow` (`13.0.0`, transitive via `pdfplumber`/`streamlit`/`sentence-transformers`):** `CVE-2026-137940` — `13.0.0` is the latest release on PyPI with no fix yet. Re-check: `2027-01-20`.
- **`chromadb` (`0.5.0`–`1.5.9`):** `GHSA-2wm9-hf6c-p5cr`, `GHSA-36p7-vc44-83pf`, `GHSA-xph7-9rjv-w5fr`, `PYSEC-2026-3813`, `PYSEC-2026-3814`, `PYSEC-2026-3815` — `1.5.9` is the latest release on PyPI with no fix yet. Mitigated in ChatWithTender because only local embedded `chromadb.PersistentClient` is used (never the ChromaDB HTTP server or `SimpleRBACAuthorizationProvider`). Re-check: `2027-01-20`.
