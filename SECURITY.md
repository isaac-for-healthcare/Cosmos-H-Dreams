## Security

NVIDIA is dedicated to the security and trust of our software products and services, including all source code repositories managed through our organization.

If you need to report a security issue, please use the appropriate contact points outlined below. **Please do not report security vulnerabilities through GitHub.** If a potential security issue is inadvertently reported via a public issue or pull request, NVIDIA maintainers may limit public discussion and redirect the reporter to the appropriate private disclosure channels.

## Reporting Potential Security Vulnerability in an NVIDIA Product

To report a potential security vulnerability in any NVIDIA product:
- Web: [Security Vulnerability Submission Form](https://www.nvidia.com/object/submit-security-vulnerability.html)
- E-Mail: psirt@nvidia.com
    - We encourage you to use the following PGP key for secure email communication: [NVIDIA public PGP Key for communication](https://www.nvidia.com/en-us/security/pgp-key)
    - Please include the following information:
        - Product/Driver name and version/branch that contains the vulnerability
     - Type of vulnerability (code execution, denial of service, buffer overflow, etc.)
        - Instructions to reproduce the vulnerability
        - Proof-of-concept or exploit code
        - Potential impact of the vulnerability, including how an attacker could exploit the vulnerability

While NVIDIA currently does not have a bug bounty program, we do offer acknowledgement when an externally reported security issue is addressed under our coordinated vulnerability disclosure policy. Please visit our [Product Security Incident Response Team (PSIRT)](https://www.nvidia.com/en-us/security/psirt-policies/) policies page for more information.

## Security Architecture & Context

Cosmos-H-Dreams is an **application/service**. It runs a GPU-backed autoregressive video model (built on FlashDreams) and streams the rendered surgical simulation to browsers and Meta Quest headsets over WebRTC. Its primary security responsibilities are protecting model artifacts and operator configuration from tampering, and keeping the live session service from being abused by network clients.

Key interfaces (aiohttp servers in `cosmosHDreams/cosmosHDreams/webrtc/`):
- `POST /api/webrtc/offer` and `POST /quest/offer`: accept WebRTC SDP offers from any client that can reach the port.
- `POST /admin/reset` (and `GET /admin/status` in the unified server): control the active session.
- `GET /ws`, `GET /video`, `GET /viewer_events`: control and spectator streams.
- `GET /healthz`, `GET /scenes`, `GET /vr_config`, and the keyboard, Quest and viewer pages.

Trust boundaries:
- **Untrusted:** any network client that can reach the HTTP and WebRTC listeners. The default bind address is `0.0.0.0`.
- **Trusted by the operator:** YAML runtime configuration (parsed with `yaml.safe_load`), CLI arguments, checkpoint and embedding paths, and runner-plugin modules named in the `FLASHDREAMS_RUNNER_CONFIGS` environment variable. Those modules are imported and executed at startup.
- **Model artifacts:** checkpoints are read from local disk, S3 (with a credential file), or the Hugging Face Hub. Safetensors files use the safetensors loader. PyTorch checkpoints and CR1 text embeddings are loaded with `torch.load(..., weights_only=True)`, which rejects arbitrary pickled objects.
- **Transport:** plain HTTP by default. TLS is enabled only when a certificate and key are present. WebXR requires HTTPS on non-localhost origins.

### Threat Model

The following scenarios represent the primary security concerns for this project, including auxiliary and support code:

1. **Unauthenticated control of the live session:** Any client that can reach the listener can call `POST /admin/reset` or submit an offer to `POST /api/webrtc/offer`. Because only one session can be active (a second offer receives HTTP 409), this can interrupt or block an operator's simulation.
2. **Tampered model artifacts:** A modified checkpoint or CR1 embeddings file from S3, the Hugging Face Hub, or a shared local path could change model behavior or exhaust GPU memory. Pickle-based code execution is blocked by `weights_only=True`, but downloaded artifacts are not checked against a hash or signature.
3. **Malformed WebRTC input:** Untrusted SDP offers and the associated RTP/DTLS traffic are parsed by aiortc. Crafted input could crash or stall a session or consume encoder and GPU resources.
4. **Exposure of spectator streams:** `GET /video`, `GET /viewer_events` and `GET /ws` return the rendered surgical video and session state to any client that can reach the port, with no authentication.
5. **Operator-supplied plugin code:** `FLASHDREAMS_RUNNER_CONFIGS` causes the server to import and execute the named Python module at startup. Anyone who can set that environment variable or the runtime configuration can run code in the server process.

### Browser request and viewer error handling

The keyboard, Quest, and unified servers reject requests carrying an `Origin`
whose scheme, hostname, or port differs from the requested server origin. This
includes WebSocket handshakes and simple POSTs that do not trigger a CORS
preflight. Browser fetch metadata identifying another origin is also rejected
when `Origin` is absent. The existing pages work from the server's own origin
without login, tokens, or pairing changes.

Native clients without browser origin metadata remain supported. These checks
are not authentication: non-browser clients can omit or forge the headers, so
network isolation remains required. They also do not establish a trusted Host
allowlist or prevent DNS rebinding. Do not expose the listeners to untrusted
networks. Serve the demo pages and endpoints from the same origin. A reverse
proxy must preserve the public host and arrange trusted scheme handling before
these checks; forwarded headers are not automatically trusted by the servers.

Scene-switch and render failures send generic messages to viewer event streams.
Full exception details remain in server logs, which operators must protect.

### Accepted Risks

- **Development container runs as root:** `docker/Dockerfile` has no `USER` directive, and `.devcontainer/devcontainer.json` runs the container with `--network=host`. *Accepted (2026-12-02): this is a development container. GPU and CUDA workloads commonly run as root for driver compatibility, and the image is not a production deployment artifact. Revisit if the image is used for deployment or outside development.*

## Critical Security Assumptions

- **Network access control:** The listeners are reachable only from trusted networks (lab or headset LAN) or behind a firewall. The code does not perform authentication, authorization or rate limiting on any endpoint.
- **TLS:** Either the operator supplies a certificate and key, or TLS is terminated upstream. Plain HTTP is assumed to run only on localhost or a trusted network.
- **Operator inputs are trusted:** YAML configuration, CLI arguments, `FLASHDREAMS_RUNNER_CONFIGS`, and checkpoint and embedding paths come from the operator and are not validated against an allowlist.
- **Artifact integrity:** Checkpoints from S3 and the Hugging Face Hub are trusted by source. The code does not verify checksums or signatures.
- **Single session and isolation:** The process serves one active session at a time. The GPU driver, CUDA and the host OS enforce memory and process isolation.
- **Protocol input validation:** SDP and RTP parsing is delegated to aiortc. The server only checks that `sdp` and `type` are non-empty strings.
- **Credentials:** S3 and Hugging Face credentials are provided by the operator through the environment or a credential file. The code does not encrypt them at rest.

## NVIDIA Product Security

For all security-related concerns, please visit NVIDIA's Product Security portal at https://www.nvidia.com/en-us/security
