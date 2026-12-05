# Security Policy

## Artifact Integrity and Supply Chain

- Every published model repository on Hugging Face ships **zero pickle files** (no `.bin`, `.pt`, `.pth`, or `.pkl`). All distributed artifacts are `.safetensors`, compiled Apple `.aimodel`/`.aimodelc`/`.mlmodelc` bundles, JSON/Jinja configs, or plain text.
- No `trust_remote_code` Python execution is required to run either `SwiftRuntime` or `SwiftCoreAIOnly`.
- Every weight package includes root `SHA256SUMS` and `checksums.json` manifests. Verify downloads before loading:

```zsh
shasum -a 256 -c SHA256SUMS
```

## Local Server Network Binding

- Both `inkling2-apple serve` and `inkling2-coreai serve` bind to loopback (`127.0.0.1`) by default and do not implement multi-tenant authentication. Do not expose the local OpenAI-compatible HTTP server directly to untrusted networks without a reverse proxy.

## Reporting a Vulnerability

If you discover a security issue in the Swift runtimes, Metal kernels, HTTP server, or exporter scripts, please open a private report using **GitHub Security Advisories** on this repository rather than a public issue.
