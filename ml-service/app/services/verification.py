"""Provider-agnostic, non-persistent step-up verification handoff."""

from __future__ import annotations

import hmac
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from threading import Lock
from typing import Protocol
from uuid import uuid4

from app.schemas.analysis import PreventionDecision
from app.schemas.verification import (
    AnalysisVerificationContext,
    DemoVerificationOutcome,
    VerificationRecord,
    VerificationStatus,
)
from app.utils.logging import log_verification_event


class VerificationNotFoundError(LookupError):
    pass


class VerificationNotRequiredError(ValueError):
    pass


class InvalidVerificationTransitionError(ValueError):
    pass


class ExternalCallbackUnavailableError(RuntimeError):
    pass


class ExternalCallbackAuthenticationError(PermissionError):
    pass


class VerificationProvider(Protocol):
    """A provider can be replaced without touching B0 or risk-policy logic."""

    def create_verification(self, context: AnalysisVerificationContext) -> VerificationRecord: ...

    def get_verification(self, verification_id: str) -> VerificationRecord: ...

    def complete_verification(
        self, verification_id: str, outcome: DemoVerificationOutcome, *, result_reason: str
    ) -> VerificationRecord: ...

    def record_analysis(self, context: AnalysisVerificationContext) -> None: ...

    def get_analysis_context(self, analysis_id: str) -> AnalysisVerificationContext: ...


class InMemoryDemoVerificationProvider:
    """Deterministic local-only provider; it stores non-sensitive metadata in process memory."""

    provider_name = "local-demo-v1"

    def __init__(self, ttl_seconds: int, clock: Callable[[], datetime] | None = None) -> None:
        self._ttl = timedelta(seconds=ttl_seconds)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._records: dict[str, VerificationRecord] = {}
        self._contexts: dict[str, AnalysisVerificationContext] = {}
        self._lock = Lock()

    def _now(self) -> datetime:
        now = self._clock()
        return now if now.tzinfo else now.replace(tzinfo=UTC)

    def _expire_if_needed(self, record: VerificationRecord, now: datetime) -> VerificationRecord:
        if record.status is VerificationStatus.PENDING and now >= record.expires_at:
            record = record.model_copy(
                update={
                    "status": VerificationStatus.EXPIRED,
                    "result_reason": "TTL_EXPIRED",
                    "sensitive_action_allowed": False,
                }
            )
            self._records[record.verification_id] = record
        return record

    def record_analysis(self, context: AnalysisVerificationContext) -> None:
        with self._lock:
            self._contexts[context.analysis_id] = context

    def get_analysis_context(self, analysis_id: str) -> AnalysisVerificationContext:
        with self._lock:
            try:
                return self._contexts[analysis_id]
            except KeyError as error:
                raise VerificationNotFoundError(
                    "The analysis context was not found for verification."
                ) from error

    def create_verification(self, context: AnalysisVerificationContext) -> VerificationRecord:
        now = self._now()
        record = VerificationRecord(
            verification_id=str(uuid4()),
            analysis_id=context.analysis_id,
            session_id=context.session_id,
            requested_for_decision=context.prevention_decision,
            status=VerificationStatus.PENDING,
            created_at=now,
            expires_at=now + self._ttl,
            provider=self.provider_name,
            sensitive_action_allowed=False,
        )
        with self._lock:
            self._records[record.verification_id] = record
        return record

    def get_verification(self, verification_id: str) -> VerificationRecord:
        with self._lock:
            try:
                record = self._records[verification_id]
            except KeyError as error:
                raise VerificationNotFoundError("The verification request was not found.") from error
            return self._expire_if_needed(record, self._now())

    def complete_verification(
        self, verification_id: str, outcome: DemoVerificationOutcome, *, result_reason: str
    ) -> VerificationRecord:
        with self._lock:
            try:
                record = self._records[verification_id]
            except KeyError as error:
                raise VerificationNotFoundError("The verification request was not found.") from error
            record = self._expire_if_needed(record, self._now())
            if record.status is not VerificationStatus.PENDING:
                raise InvalidVerificationTransitionError(
                    f"A verification in {record.status.value} state cannot be completed."
                )
            status = VerificationStatus.PASSED if outcome is DemoVerificationOutcome.PASSED else VerificationStatus.FAILED
            record = record.model_copy(
                update={
                    "status": status,
                    "result_reason": result_reason,
                    "sensitive_action_allowed": status is VerificationStatus.PASSED,
                }
            )
            self._records[verification_id] = record
            return record


class ExternalCallbackAuthenticator:
    """Disabled unless a deployment provides a callback token outside source control."""

    def __init__(self, shared_token: str | None) -> None:
        self._shared_token = shared_token

    def authenticate(self, supplied_token: str | None) -> None:
        if not self._shared_token:
            raise ExternalCallbackUnavailableError("External verification callbacks are not configured.")
        if not supplied_token or not hmac.compare_digest(supplied_token, self._shared_token):
            raise ExternalCallbackAuthenticationError("External verification callback authentication failed.")


class VerificationWorkflow:
    """Binds the provider to safe audit events and server-issued analysis context."""

    def __init__(
        self,
        *,
        ttl_seconds: int,
        external_callback_token: str | None = None,
        provider: VerificationProvider | None = None,
    ) -> None:
        self._provider = provider or InMemoryDemoVerificationProvider(ttl_seconds)
        self._callback_authenticator = ExternalCallbackAuthenticator(external_callback_token)

    def record_analysis(self, context: AnalysisVerificationContext) -> None:
        self._provider.record_analysis(context)

    def _context(self, analysis_id: str) -> AnalysisVerificationContext:
        return self._provider.get_analysis_context(analysis_id)

    @staticmethod
    def _requires_or_allows_verification(context: AnalysisVerificationContext) -> bool:
        return context.prevention_decision in {
            PreventionDecision.STEP_UP_REQUIRED,
            PreventionDecision.BLOCKED,
        }

    def _log(self, event: str, request_id: str, record: VerificationRecord, context: AnalysisVerificationContext) -> None:
        log_verification_event(
            event=event,
            request_id=request_id,
            verification_id=record.verification_id,
            analysis_id=record.analysis_id,
            session_id=record.session_id,
            prevention_decision=record.requested_for_decision.value,
            verification_status=record.status.value,
            provider=record.provider,
            result_reason=record.result_reason,
            policy_version=context.policy_version,
            model_sha256=context.model_sha256,
            result_status=context.result_status.value,
            timestamp=record.created_at if event == "verification_created" else datetime.now(UTC),
        )

    def create_for_analysis(self, analysis_id: str, request_id: str) -> VerificationRecord:
        context = self._context(analysis_id)
        if not self._requires_or_allows_verification(context):
            raise VerificationNotRequiredError("Verification is not required for this prevention decision.")
        record = self._provider.create_verification(context)
        self._log("verification_created", request_id, record, context)
        return record

    def create_for_fusion_step_up(
        self, analysis_id: str, fusion_policy_version: str, request_id: str
    ) -> VerificationRecord:
        context = self._context(analysis_id)
        if context.prevention_decision is PreventionDecision.BLOCKED:
            raise VerificationNotRequiredError(
                "Verification is already governed by a blocked prevention decision."
            )
        upgraded = context.model_copy(
            update={
                "prevention_decision": PreventionDecision.STEP_UP_REQUIRED,
                "policy_version": fusion_policy_version,
            }
        )
        self._provider.record_analysis(upgraded)
        record = self._provider.create_verification(upgraded)
        self._log("verification_created", request_id, record, upgraded)
        return record

    def get(self, verification_id: str, request_id: str) -> VerificationRecord:
        record = self._provider.get_verification(verification_id)
        context = self._context(record.analysis_id)
        self._log("verification_status", request_id, record, context)
        return record

    def complete_demo(
        self, verification_id: str, outcome: DemoVerificationOutcome, request_id: str
    ) -> VerificationRecord:
        record = self._provider.complete_verification(
            verification_id,
            outcome,
            result_reason="DEMO_APPROVED" if outcome is DemoVerificationOutcome.PASSED else "DEMO_DECLINED",
        )
        context = self._context(record.analysis_id)
        self._log("verification_completed", request_id, record, context)
        return record

    def complete_external_callback(
        self,
        verification_id: str,
        outcome: DemoVerificationOutcome,
        callback_token: str | None,
        request_id: str,
    ) -> VerificationRecord:
        self._callback_authenticator.authenticate(callback_token)
        record = self._provider.complete_verification(
            verification_id,
            outcome,
            result_reason=(
                "EXTERNAL_CALLBACK_APPROVED"
                if outcome is DemoVerificationOutcome.PASSED
                else "EXTERNAL_CALLBACK_DECLINED"
            ),
        )
        context = self._context(record.analysis_id)
        self._log("verification_external_callback_completed", request_id, record, context)
        return record
