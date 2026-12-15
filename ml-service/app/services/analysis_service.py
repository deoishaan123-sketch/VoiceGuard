"""Audio-analysis orchestration, kept separate from the FastAPI route layer."""

from __future__ import annotations

import asyncio
from uuid import uuid4

from app.inference.model_registry import ModelUnavailableError
from app.inference.runtime import InferenceRuntime
from app.schemas.analysis import (
    AnalysisResponse,
    AnalysisStatus,
    ModelManifestInfo,
    PreventionDecision,
    RiskAction,
)
from app.schemas.verification import AnalysisVerificationContext
from app.services.audio_normalize import decode_and_normalize
from app.services.quality import assess_quality, extract_voiced_audio
from app.services.risk_policy import (
    apply_sih26104_policy,
    insufficient_evidence_risk,
    load_risk_policy,
    prevention_contract_for_action,
)
from app.services.timing import StageTimer
from app.services.verification import VerificationWorkflow
from app.settings import Settings
from app.utils.logging import log_prevention_decision


class AnalysisTimeoutError(TimeoutError):
    """Raised when an inference request outlives the configured service deadline."""


class AudioAnalysisService:
    """Implements Audio -> normalize -> VAD -> AASIST-L -> policy -> response."""

    def __init__(
        self, settings: Settings, runtime: InferenceRuntime, verification_workflow: VerificationWorkflow
    ) -> None:
        self._settings = settings
        self._runtime = runtime
        self._verification_workflow = verification_workflow
        self._risk_policy = load_risk_policy(settings.risk_policy_config_path)
        self._slots = asyncio.Semaphore(settings.max_concurrent_inferences)

    def _recommended_action(self, action: RiskAction) -> str:
        actions = {
            RiskAction.BLOCK_OR_REQUIRE_STRONG_VERIFICATION: (
                "Block the sensitive action unless strong verification succeeds through an independent channel."
            ),
            RiskAction.WARN_STEP_UP: "Warn and require step-up verification before continuing with a sensitive action.",
            RiskAction.ALLOW_CONTINUE: "Allow or continue; no elevated anti-spoof evidence was observed. This is not identity verification.",
            RiskAction.REQUEST_NEW_SAMPLE: (
                "Capture a clearer sample with at least "
                f"{self._settings.min_voiced_duration_seconds:g} seconds of voiced speech."
            ),
            RiskAction.POLICY_MODEL_MISMATCH: (
                "Do not use a policy decision: the active model checkpoint does not match the DEV-bound policy."
            ),
        }
        return actions[action]

    def _response(
        self,
        *,
        request_id: str,
        session_id: str,
        timer: StageTimer,
        status: AnalysisStatus,
        quality,
        risk,
        preprocessing,
        reasons: list[str] | None = None,
        vad_segments=None,
        vad_model=None,
        anti_spoof=None,
        verified: bool = False,
    ) -> AnalysisResponse:
        warnings = list(dict.fromkeys([*quality.flags, *(reasons or [])]))
        if anti_spoof and anti_spoof.runtime_note:
            warnings.append(anti_spoof.runtime_note)
        if risk.action is RiskAction.POLICY_MODEL_MISMATCH:
            warnings.append("RISK_POLICY_MODEL_MISMATCH")
        timings = timer.finish()
        model_name = anti_spoof.model_id if anti_spoof else "clovaai/aasist:AASIST-L"
        model_version = anti_spoof.model_version if anti_spoof else self._runtime.model_version
        device = anti_spoof.execution_device if anti_spoof else self._runtime.execution_device
        evidence: dict[str, object] = {
            "quality_flags": quality.flags,
            "vad_segments_detected": len(vad_segments or []),
            "risk_policy": risk.policy_rule,
            "model_evidence_available": anti_spoof is not None,
        }
        if anti_spoof:
            evidence["anti_spoof"] = anti_spoof.model_dump()
        analysis_id = str(uuid4())
        prevention_decision, sensitive_action_allowed = prevention_contract_for_action(risk.action)
        log_prevention_decision(
            request_id=request_id,
            session_id=session_id,
            analysis_id=analysis_id,
            prevention_decision=prevention_decision.value,
            risk_band=risk.band.value,
            risk_action=risk.action.value,
            policy_version=risk.policy_version,
            model_sha256=anti_spoof.model_sha256 if anti_spoof else None,
            result_status=status.value,
        )
        verification_context = AnalysisVerificationContext(
            analysis_id=analysis_id,
            session_id=session_id,
            prevention_decision=prevention_decision,
            policy_version=risk.policy_version,
            model_sha256=anti_spoof.model_sha256 if anti_spoof else None,
            result_status=status,
        )
        self._verification_workflow.record_analysis(verification_context)
        verification = None
        if prevention_decision is PreventionDecision.STEP_UP_REQUIRED:
            verification = self._verification_workflow.create_for_analysis(analysis_id, request_id)
        return AnalysisResponse(
            request_id=request_id,
            session_id=session_id,
            analysis_id=analysis_id,
            status=status,
            reasons=reasons or [],
            preprocessing=preprocessing,
            vad_segments=vad_segments or [],
            vad_model=vad_model,
            quality=quality,
            anti_spoof=anti_spoof,
            risk=risk,
            model_manifest=ModelManifestInfo(version=self._runtime.manifest_version, verified=verified),
            latency_ms=timings,
            audio_quality=quality,
            voiced_duration=quality.voiced_duration_seconds,
            antispoof_score=anti_spoof.spoof_probability if anti_spoof else None,
            model_name=model_name,
            model_version=model_version,
            inference_device=device,
            risk_level=risk.level,
            risk_band=risk.band,
            risk_action=risk.action,
            prevention_decision=prevention_decision,
            sensitive_action_allowed=sensitive_action_allowed,
            verification=verification,
            recommended_action=self._recommended_action(risk.action),
            evidence=evidence,
            processing_time_ms=timings["end_to_end"],
            warnings=warnings,
        )

    async def analyze(
        self, payload: bytes, filename: str, request_id: str, session_id: str
    ) -> AnalysisResponse:
        timer = StageTimer()
        with timer.stage("decode"):
            normalized = await asyncio.to_thread(
                decode_and_normalize,
                payload,
                filename,
                target_sample_rate=self._settings.canonical_sample_rate,
                maximum_duration_seconds=self._settings.max_source_duration_seconds,
                ffmpeg_path=self._settings.local_ffmpeg_path,
            )

        if not self._runtime.ready:
            quality = assess_quality(normalized.waveform, [], self._settings.canonical_sample_rate)
            quality.flags.append("MODEL_RUNTIME_UNAVAILABLE")
            return self._response(
                request_id=request_id, session_id=session_id, timer=timer,
                status=AnalysisStatus.MODEL_UNAVAILABLE, quality=quality,
                risk=insufficient_evidence_risk("The model runtime was unavailable, so no model score was produced.", self._risk_policy),
                preprocessing=normalized.facts, reasons=[self._runtime.error or "The local model runtime is not ready."],
            )

        try:
            with timer.stage("vad"):
                segments = await asyncio.to_thread(
                    self._runtime.vad.detect, normalized.waveform, self._settings.canonical_sample_rate
                )
            vad_model = self._runtime.vad.metadata
        except ModelUnavailableError as error:
            quality = assess_quality(normalized.waveform, [], self._settings.canonical_sample_rate)
            quality.flags.append("VOICE_ACTIVITY_MODEL_UNAVAILABLE")
            return self._response(
                request_id=request_id, session_id=session_id, timer=timer,
                status=AnalysisStatus.MODEL_UNAVAILABLE, quality=quality,
                risk=insufficient_evidence_risk("The VAD model was unavailable, so no model score was produced.", self._risk_policy),
                preprocessing=normalized.facts, reasons=[str(error)],
            )

        with timer.stage("quality"):
            quality = assess_quality(normalized.waveform, segments, self._settings.canonical_sample_rate)
            voiced_audio = extract_voiced_audio(normalized.waveform, segments, self._settings.canonical_sample_rate)
        reasons: list[str] = []
        if quality.voiced_duration_seconds < self._settings.min_voiced_duration_seconds:
            quality.flags.append("INSUFFICIENT_VOICED_DURATION")
            reasons.append(
                f"Provide at least {self._settings.min_voiced_duration_seconds:g} seconds of clear voiced speech."
            )
        if "EXTREME_CLIPPING" in quality.flags:
            reasons.append("The sample has excessive clipping; record a cleaner sample.")
        if "LOW_SNR_PROXY" in quality.flags:
            reasons.append("The speech-to-background level is too low for a reliable baseline run.")
        if reasons:
            return self._response(
                request_id=request_id, session_id=session_id, timer=timer,
                status=AnalysisStatus.INSUFFICIENT_EVIDENCE, quality=quality,
                risk=insufficient_evidence_risk("Audio quality gates prevented anti-spoof inference.", self._risk_policy),
                preprocessing=normalized.facts, reasons=reasons, vad_segments=segments,
                vad_model=vad_model, verified=self._runtime.ready,
            )

        try:
            async with self._slots:
                with timer.stage("inference"):
                    output = await asyncio.wait_for(
                        asyncio.to_thread(self._runtime.predict, voiced_audio),
                        timeout=self._settings.inference_timeout_seconds,
                    )
        except TimeoutError as error:
            raise AnalysisTimeoutError("Anti-spoof inference exceeded the service time limit.") from error
        except ModelUnavailableError as error:
            return self._response(
                request_id=request_id, session_id=session_id, timer=timer,
                status=AnalysisStatus.MODEL_UNAVAILABLE, quality=quality,
                risk=insufficient_evidence_risk("The anti-spoof model was unavailable, so no model score was produced.", self._risk_policy),
                preprocessing=normalized.facts, reasons=[str(error)], vad_segments=segments, vad_model=vad_model,
            )
        return self._response(
            request_id=request_id, session_id=session_id, timer=timer,
            status=AnalysisStatus.SUFFICIENT_EVIDENCE, quality=quality,
            risk=apply_sih26104_policy(output, self._risk_policy), preprocessing=normalized.facts,
            vad_segments=segments, vad_model=vad_model, anti_spoof=output, verified=True,
        )
