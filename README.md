# VoiceGuard

VoiceGuard is a local-first voice impersonation defence MVP for Smart India Hackathon Problem Statement 26104. Its first milestone is a real, reproducible audio path:

```text
Audio file or microphone -> 16 kHz mono PCM -> VAD -> AASIST-L anti-spoof inference -> evidence + latency
```

The Phase 1 result is detector evidence, **not** a fraud verdict. It returns the real but uncalibrated AASIST-L spoof softmax alongside a transparent deterministic evidence band (`LOW`, `SUSPICIOUS`, `HIGH`, or `INSUFFICIENT_EVIDENCE`). The policy thresholds are not calibrated performance claims. Speaker verification, replay detection, incident handling, and the polished dashboard are intentionally deferred until the baseline is measured.

## Local-first setup

The project requires Node.js 22+ and Python 3.11+ on PATH. It is designed to use the local RTX 5050 8 GB GPU when a compatible PyTorch/CUDA runtime is installed, with CPU fallback for development.

1. Run `scripts/bootstrap-models.ps1` to acquire the approved MIT-licensed AASIST source and its published AASIST-L checkpoint.
2. Create `ml-service/.venv`, install the `ml-service` project dependencies, and start FastAPI on port 8000.
3. Install `web` dependencies and start Vite on port 5173.
4. Open the browser UI and submit an audio file or microphone recording.

Model provenance, checksums, and licenses belong in `models/MODEL_MANIFEST.json` before results are reported.

## Safety boundary

VoiceGuard does not use transcription or an LLM to identify cloned speech. It cannot block ordinary PSTN/mobile calls; future prevention actions apply only to VoiceGuard-controlled workflows.

## Run the Phase 1 baseline

From the `VoiceGuard` root, acquire model artifacts once while connected, then review the manifest it writes:

```powershell
.\scripts\bootstrap-models.ps1
```

Create a Python environment and install the service:

```powershell
cd ml-service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd web
npm install
npm run dev
```

The health endpoint (`http://127.0.0.1:8000/api/v1/health`) reports `setup_required` until the local source checkout and every model artifact match the recorded checksum. See [the Phase 1 contract](docs/phase-1-baseline.md) and [offline demo runbook](docs/offline-demo-runbook.md) before a rehearsal.

## Local account sessions

The local MVP provides account registration, login, current-account lookup, and logout through HttpOnly session cookies. Session cookies are `Secure` by default. For local HTTP development only, set `VOXGUARD_AUTH_COOKIE_SECURE=false`; do not use that override for an HTTPS deployment.

Authentication rate limits currently use in-process IP and normalized-email buckets. A shared rate-limit store is required before production or multi-worker deployment.

Registration currently returns a duplicate-account response, so account enumeration remains a known local MVP limitation. Email verification and an enumeration-resistant registration flow are prerequisites before public launch. No email verification is implemented or simulated yet.

## Monthly voice-check usage

`POST /api/v1/analyze` enforces server-side UTC calendar-month limits after upload
validation and before inference. The defaults are 10 completed checks for a signed-in
Free account and 2 completed checks for an anonymous guest browser. A completed
`INSUFFICIENT_EVIDENCE` result is still a charged check; invalid uploads and analyses
that fail before completion release their reservation. `GET /api/v1/usage` reports the
current caller's scope, usage, remaining checks, and UTC reset timestamp.

Guest identity is an HttpOnly, Secure-by-default opaque cookie. Only its hash is
stored in the account database; the cookie identifies an anonymous browser, not a
verified person. This is a local-MVP abuse deterrent, not robust public-production
identity enforcement: users can reset it by clearing cookies, and IP controls are
imperfect. Plus and Pro remain unadvertised and unavailable for purchase; their
existing schema values do not represent billing or paid entitlements.
