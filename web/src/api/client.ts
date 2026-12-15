const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

function apiUrl(path: string): string {
  return `${API_BASE_URL}${path}`;
}
export type AnalysisStatus = "SUFFICIENT_EVIDENCE" | "INSUFFICIENT_EVIDENCE" | "MODEL_UNAVAILABLE";
export type RiskLevel = "LOW" | "SUSPICIOUS" | "HIGH" | "INSUFFICIENT_EVIDENCE";

export interface AnalysisResponse {
  analysis_id: string;
  status: AnalysisStatus;
  reasons: string[];
  preprocessing: {
    original_sample_rate: number;
    original_channels: number;
    source_duration_seconds: number;
    canonical_sample_rate: number;
    canonical_channels: number;
    canonical_samples: number;
  };
  vad_segments: Array<{ start_seconds: number; end_seconds: number; confidence: number | null }>;
  vad_model: {
    model_id: string;
    model_version: string;
    model_sha256: string | null;
    execution_device: string;
  } | null;
  quality: {
    voiced_duration_seconds: number;
    silence_ratio: number;
    peak: number;
    rms: number;
    clipping_ratio: number;
    snr_proxy_db: number | null;
    flags: string[];
  };
  anti_spoof: {
    model_id: string;
    model_version: string;
    model_sha256: string | null;
    execution_device: string;
    inference_precision: string;
    runtime_note: string | null;
    score_direction: string;
    raw_logits: number[];
    spoof_probability: number;
    bonafide_probability: number;
    windows_analysed: number;
  } | null;
  risk: {
    level: RiskLevel;
    band: string;
    action: string;
    model_score: number | null;
    score_name: string;
    policy_version: string;
    policy_rule: string;
    policy_notice: string;
  };
  model_manifest: { version: string; verified: boolean };
  latency_ms: Record<string, number>;
  audio_quality: AnalysisResponse["quality"];
  voiced_duration: number;
  antispoof_score: number | null;
  model_name: string;
  model_version: string;
  inference_device: string;
  risk_level: RiskLevel;
  risk_band: string;
  risk_action: string;
  prevention_decision: string;
  sensitive_action_allowed: boolean;
  recommended_action: string;
  evidence: Record<string, unknown>;
  processing_time_ms: number;
  warnings: string[];
}

export interface AnalysisHistorySummary {
  analysis_id: string;
  created_at: string;
  status: AnalysisStatus;
  risk_level: RiskLevel;
  raw_spoof_score: number | null;
}

export interface AnalysisHistoryListResponse {
  items: AnalysisHistorySummary[];
  page: number;
  page_size: number;
  total: number;
}

export interface AnalysisHistoryDetail extends AnalysisHistorySummary {
  response: AnalysisResponse;
}

export class ApiError extends Error {
  constructor(message: string, readonly status?: number) {
    super(message);
  }
}

export type AccountPlan = "free" | "plus" | "pro";
export type AccountRole = "user" | "admin";

export interface Account {
  account_id: string;
  email: string;
  plan: AccountPlan;
  created_at: string;
  role: AccountRole;
}

export interface UsageResponse {
  scope: "account" | "guest";
  plan?: AccountPlan;
  used_checks: number;
  monthly_limit: number;
  remaining_checks: number;
  reset_at: string | null;
}

export interface AuthCredentials {
  email: string;
  password: string;
}

export interface SpeakerEnrollmentResponse {
  speaker_id: string;
  enrollment_utterances: number;
  model_sha256: string;
  created_at: string;
  updated_at: string;
}

export interface SpeakerVerificationResponse {
  speaker_id: string;
  similarity: number;
  threshold: number;
  matched: boolean;
  model_sha256: string;
  execution_provider: string;
  enrollment_utterances: number;
}

async function readApiError(response: Response, fallback: string): Promise<ApiError> {
  const payload = (await response.json().catch(() => null)) as { detail?: string } | null;
  return new ApiError(
    payload?.detail || fallback,
    response.status,
  );
}

export async function registerAccount(credentials: AuthCredentials): Promise<Account> {
  const response = await fetch("/api/v1/auth/register", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(credentials),
  });
  if (!response.ok) {
    throw await readApiError(response, "We could not create your account.");
  }
  return response.json() as Promise<Account>;
}

export async function loginAccount(credentials: AuthCredentials): Promise<Account> {
  const response = await fetch("/api/v1/auth/login", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(credentials),
  });
  if (!response.ok) {
    throw await readApiError(response, "The email or password is not correct.");
  }
  return response.json() as Promise<Account>;
}

export async function getCurrentAccount(): Promise<Account> {
  const response = await fetch("/api/v1/auth/me", {
    credentials: "same-origin",
  });
  if (!response.ok) {
    throw await readApiError(response, "You are not signed in.");
  }
  return response.json() as Promise<Account>;
}

export async function logoutAccount(): Promise<void> {
  const response = await fetch("/api/v1/auth/logout", {
    method: "POST",
    credentials: "same-origin",
  });
  if (!response.ok) {
    throw await readApiError(response, "We could not sign you out.");
  }
}

export async function requestPasswordReset(email: string): Promise<{ message: string }> {
  const response = await fetch("/api/v1/auth/password-reset/request", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email }),
  });
  if (!response.ok) {
    throw await readApiError(response, "Password recovery is temporarily unavailable.");
  }
  return response.json() as Promise<{ message: string }>;
}

export async function confirmPasswordReset(token: string, password: string): Promise<void> {
  const response = await fetch("/api/v1/auth/password-reset/confirm", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token, password }),
  });
  if (!response.ok) {
    throw await readApiError(response, "This password reset link is invalid or has expired.");
  }
}

export async function getUsage(): Promise<UsageResponse> {
  const response = await fetch("/api/v1/usage", {
    credentials: "same-origin",
  });
  if (!response.ok) {
    throw await readApiError(response, "Usage information is temporarily unavailable.");
  }
  return response.json() as Promise<UsageResponse>;
}

export async function getAnalysisHistory(
  page: number,
  pageSize: number,
): Promise<AnalysisHistoryListResponse> {
  const params = new URLSearchParams({ page: String(page), page_size: String(pageSize) });
  const response = await fetch(`/api/v1/history?${params}`, { credentials: "same-origin" });
  if (!response.ok) {
    throw await readApiError(response, "Your saved analysis history is temporarily unavailable.");
  }
  return response.json() as Promise<AnalysisHistoryListResponse>;
}

export async function getAnalysisHistoryDetail(analysisId: string): Promise<AnalysisHistoryDetail> {
  const response = await fetch(`/api/v1/history/${encodeURIComponent(analysisId)}`, {
    credentials: "same-origin",
  });
  if (!response.ok) {
    throw await readApiError(response, "This saved analysis could not be loaded.");
  }
  return response.json() as Promise<AnalysisHistoryDetail>;
}

export async function analyseAudio(file: File, signal?: AbortSignal): Promise<AnalysisResponse> {
  const body = new FormData();
  body.append("file", file, file.name || "recording.webm");

  const response = await fetch("/api/v1/analyze", { method: "POST", body, signal });
  const payload = (await response.json().catch(() => null)) as AnalysisResponse | { detail?: string } | null;
  if (!response.ok) {
    throw new ApiError(
      payload && "detail" in payload && payload.detail ? payload.detail : "Analysis could not be completed.",
      response.status,
    );
  }
  return payload as AnalysisResponse;
}

export async function enrollSpeaker(
  speakerId: string,
  files: File[],
): Promise<SpeakerEnrollmentResponse> {
  const body = new FormData();
  files.forEach((file) => body.append("files", file, file.name || "recording.webm"));

  const response = await fetch(`/api/v1/speakers/${encodeURIComponent(speakerId)}/enroll`, {
    method: "POST",
    credentials: "same-origin",
    body,
  });
  if (!response.ok) {
    throw await readApiError(response, "VoiceGuard could not enroll this voice profile.");
  }
  return response.json() as Promise<SpeakerEnrollmentResponse>;
}

export async function verifySpeaker(
  speakerId: string,
  file: File,
): Promise<SpeakerVerificationResponse> {
  const body = new FormData();
  body.append("file", file, file.name || "recording.webm");

  const response = await fetch(`/api/v1/speakers/${encodeURIComponent(speakerId)}/verify`, {
    method: "POST",
    credentials: "same-origin",
    body,
  });
  if (!response.ok) {
    throw await readApiError(response, "VoiceGuard could not verify this voice sample.");
  }
  return response.json() as Promise<SpeakerVerificationResponse>;
}

export async function deleteSpeaker(speakerId: string): Promise<void> {
  const response = await fetch(`/api/v1/speakers/${encodeURIComponent(speakerId)}`, {
    method: "DELETE",
    credentials: "same-origin",
  });
  if (!response.ok) {
    throw await readApiError(response, "VoiceGuard could not delete this voice profile.");
  }
}

export async function getHealth(): Promise<{ status: string; model_ready: boolean; model_manifest_version: string }> {
  const response = await fetch("/api/v1/health");
  if (!response.ok) throw new ApiError("The local analysis service is unavailable.", response.status);
  return response.json() as Promise<{ status: string; model_ready: boolean; model_manifest_version: string }>;
}
