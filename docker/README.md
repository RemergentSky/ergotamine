# Verifier images

Build these images from the repository root using rootless Podman (recommended on Linux) or Docker:

```sh
podman build -f docker/Dockerfile.python -t ergo-verifier-python .
podman build -f docker/Dockerfile.rust -t ergo-verifier-rust .
podman build -f docker/Dockerfile.swift -t ergo-verifier-swift .
```

`verify_docker` auto-selects `podman` when available (passing `--userns keep-id`), falls back to `docker`, or honors `ERGO_CONTAINER_RUNTIME=podman|docker`. It uses `--network none` and `--pull never`, running as the host UID and GID with a writable `/tmp`. Include dependencies in the image or vendor them with the task workspace before verification. Rust runs Cargo offline by default. The Swift image covers Linux Swift Package Manager tasks. Tasks that require Apple SDKs use the local macOS verifier.
