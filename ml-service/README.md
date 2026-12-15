# VoiceGuard backend foundation

VoiceGuard is a local FastAPI security backend. Its decision path is intentionally fixed:

```text
upload -> validate -> 16 kHz mono PCM -> Silero VAD -> AASIST-L evidence
       -> deterministic risk policy -> JSON response
```

The model produces uncalibrated anti-spoof evidence only. `risk_level` is a deterministic application policy over that evidence; no LLM decides whether a voice is genuine or cloned, and no accuracy claim is made.

## Run locally

From the `VoiceGuard` root, bootstrap verified model files once (internet required only for this step), then install the service:

```powershell
.\scripts\bootstrap-models.ps1
cd .\ml-service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [FastAPI docs](http://127.0.0.1:8000/docs). `GET /api/v1/health` always reports the process state. `GET /api/v1/ready` is `200` only after both verified models load, otherwise `503` with setup detail.

In another PowerShell window, generate consent-safe test audio and analyze it:

```powershell
cd .\demo\audio; python .\generate_test_audio.py
curl.exe -X POST http://127.0.0.1:8000/api/v1/analyze -F "file=@synthetic-demo.wav;type=audio/wav"
```

## Separate frontend deployment

The Vite frontend reads `VITE_API_BASE_URL` at build time. Set it in the frontend deployment to the HTTPS origin of this service, with no trailing API path required (for example, the value must resolve `/api/v1/health` correctly). Do not leave it blank in a separate-host production deployment.

Configure the backend with exact, comma-separated browser origins; wildcards are rejected. For the deployed Vercel frontend, set:

```text
VOXGUARD_FRONTEND_ALLOWED_ORIGINS=https://voice-guard-gilt.vercel.app
```

If the backend is hosted on a different site from that Vercel origin—as is normally the case for a separately hosted service—browsers require cross-site cookies to use `SameSite=None; Secure`. Set:

```text
VOXGUARD_AUTH_COOKIE_SAMESITE=none
VOXGUARD_AUTH_COOKIE_SECURE=true
```

Both session and guest cookies stay `HttpOnly`. If the eventual backend is on the same site (for example, a sibling subdomain under the same registrable domain), `lax` remains appropriate. For local HTTP development, retain the default local allowed origins and use `VOXGUARD_AUTH_COOKIE_SECURE=false`; do not set `AUTH_COOKIE_SAMESITE=none` without HTTPS.

## API

`POST /api/v1/analyze` accepts multipart form field `file`. Supported extensions are WAV, FLAC, OGG, WebM, MP3, M4A, and AAC. The service validates MIME/extension, limits uploads to 16 MiB and decoded duration to 45 seconds, then removes temporary source/normalized files. It accepts optional `X-Request-ID` and `X-Session-ID`; otherwise opaque UUIDs are created.

Successful responses contain the requested summary fields: `request_id`, `session_id`, `audio_quality`, `voiced_duration`, `antispoof_score`, `model_name`, `model_version`, `inference_device`, `risk_level`, `recommended_action`, `evidence`, `processing_time_ms`, and `warnings`. Detailed preprocessing, VAD, anti-spoof logits, model provenance, policy explanation, and stage timings are also included for judge-facing auditability.

Example (fields abbreviated):

```json
{
  "request_id": "f0b3...",
  "status": "SUFFICIENT_EVIDENCE",
  "voiced_duration": 6.42,
  "antispoof_score": 0.71,
  "model_name": "clovaai/aasist:AASIST-L",
  "inference_device": "cuda:0",
  "risk_level": "SUSPICIOUS",
  "recommended_action": "Request a second verification channel before taking a sensitive action.",
  "warnings": []
}
```

Errors use HTTP `413` (too large), `415` (unsupported type), `422` (empty, undecodable, too long, or unusable audio), and `504` (inference deadline). They include `detail`, `request_id`, and a machine-readable `error` object. The request ID is also returned as `X-Request-ID`.

## Runtime and model behavior

At process startup the model manager verifies SHA-256 hashes and the pinned AASIST source commit, then loads Silero VAD once on CPU and AASIST-L once. A CUDA-enabled PyTorch build prefers any detected RTX 5050; otherwise it uses `cuda:0`. Unavailable or failed CUDA safely falls back to CPU. Inference is single-file serialized and has a 30-second API deadline to protect 8 GB demo GPUs. The current model IDs/versions/checksums are in `../models/MODEL_MANIFEST.json` and each response.

## Verification

```powershell
cd .\ml-service
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check app tests
```

Common setup errors: `setup_required` means model bootstrap/checksum verification failed. Browser-recorded WebM/Opus and other compressed formats require a locally installed, trusted FFmpeg executable. Add it to `PATH`, or configure its explicit path before starting the service, for example: `$env:VOXGUARD_LOCAL_FFMPEG_PATH = 'C:\\tools\\ffmpeg\\bin\\ffmpeg.exe'`. VoiceGuard never downloads an FFmpeg binary at runtime. `INSUFFICIENT_EVIDENCE` means the safety gate stopped before AASIST-L, commonly because speech is shorter than one AASIST-L window (64,600 samples, or 4.0375 seconds at 16 kHz), too quiet, clipped, or absent.
