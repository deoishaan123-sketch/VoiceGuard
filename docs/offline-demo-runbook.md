# Offline demo runbook

Run this rehearsal with network access disabled after dependencies and artifacts have been prepared.

1. Confirm `models/MODEL_MANIFEST.json` lists SHA-256 values and the health endpoint returns `model_ready: true`.
2. Start FastAPI on loopback: `uvicorn app.main:app --host 127.0.0.1 --port 8000` from `ml-service`.
3. Start Vite on loopback: `npm run dev` from `web`.
4. Submit a preapproved genuine clip, then show the VAD segments, quality facts, model version, and stage latencies.
5. Submit a transparently labelled synthetic clip. State that both outputs are baseline evidence, not validated claims of detection accuracy.
6. If a clip is too short, silent, noisy, or clipped, show `INSUFFICIENT_EVIDENCE` and request a clearer, longer recording.

Keep microphone and replay clips as optional demonstrations. Phase 1 neither verifies identity nor detects replay attacks; it cannot prevent PSTN/mobile calls.
