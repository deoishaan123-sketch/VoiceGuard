import { useState } from "react";
import type { AnalysisResponse } from "../api/client";

function milliseconds(value?: number) {
  return value === undefined ? "-" : `${value} ms`;
}

const decisionPresentation = {
  ALLOW: {
    badge: "Policy decision: allow",
    heading: "No elevated anti-spoof evidence was observed",
explanation: "The anti-spoof check did not return elevated warning signals under the active policy. This does not verify the speaker's identity or guarantee that the recording is genuine. Continue using independent safeguards.",    outcome: "allow",
    tone: "allow",
  },
  STEP_UP_REQUIRED: {
    badge: "Policy decision: verify first",
    heading: "Verify before you continue",
    explanation: "Pause the sensitive action and verify the request through a separate, trusted channel before continuing.",
    outcome: "step-up",
    tone: "step-up",
  },
  BLOCKED: {
    badge: "Policy decision: blocked",
    heading: "Do not continue with this sensitive action",
    explanation: "Do not continue with this sensitive action unless the request is confirmed through strong verification on a separate, trusted channel.",
    outcome: "block",
    tone: "block",
  },
  REQUEST_NEW_SAMPLE: {
    badge: "Policy decision: new sample required",
    heading: "A new recording is needed",
    explanation: "This recording did not meet the requirements for a usable check. Record a clearer sample and try again. This does not determine whether the voice is genuine or spoofed, or identify the speaker.",
    outcome: "new-sample",
    tone: "new-sample",
  },
  HOLD: {
    badge: "Policy decision: hold",
    heading: "Do not use this result to proceed",
    explanation: "The audio check did not produce a usable policy decision. Do not treat its score as a decision or use it to continue with a sensitive action.",
    outcome: "hold",
    tone: "hold",
  },
} as const;

const qualityFlagDescriptions: Record<string, string> = {
  NO_SPEECH_DETECTED:
    "No speech segments were detected in this recording.",

  INSUFFICIENT_VOICED_DURATION:
    "Not enough voiced speech was available for the anti-spoof check.",

  EXTREME_CLIPPING:
    "The recording contains substantial audio clipping, which can distort speech.",

  LOW_SNR_PROXY:
    "Speech was low relative to background noise. Try recording in a quieter place.",
};

function DecisionIcon({ tone }: { tone: string }) {
  if (tone === "allow") {
    return <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12 4.2 4.2L19 6.8" /></svg>;
  }
  if (tone === "block") {
    return <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 2.8 20h18.4L12 3Z" /><path d="M12 9v4.5M12 17h.01" /></svg>;
  }
  return <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 3 20h18L12 3Z" /><path d="M12 9v4.5M12 17h.01" /></svg>;
}

function CopyHash({ value }: { value: string | null | undefined }) {
  const [copied, setCopied] = useState(false);
  if (!value) return <>Not available</>;
  const shortened = value.length > 18 ? `${value.slice(0, 10)}…${value.slice(-6)}` : value;
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };
  return <span className="vg-hash-value"><code title={value}>{shortened}</code><button type="button" onClick={copy}>{copied ? "Copied" : "Copy"}</button></span>;
}

export function AnalysisResult({ result, standardMode = false }: { result: AnalysisResponse; standardMode?: boolean }) {
  const modelUnavailable = result.status === "MODEL_UNAVAILABLE";
  const policyPresentation = decisionPresentation[
    result.prevention_decision as keyof typeof decisionPresentation
  ];
  const presentation = policyPresentation ?? {
    badge: "Policy decision unavailable",
    heading: "We could not apply the policy decision",
    explanation: "The analysis service returned a policy decision that this version of VoiceGuard cannot interpret. Do not use this result to continue with a sensitive action.",
    outcome: "neutral",
    tone: "hold",
  };
  const explanation = modelUnavailable
    ? "The analysis service could not complete this check. The policy decision and recommended action below are the instructions returned by the service; do not treat this as a usable voice result."
    : presentation.explanation;
  const stageTimings = [
    ["Decode", result.latency_ms.decode],
    ["VAD", result.latency_ms.vad],
    ["Inference", result.latency_ms.inference],
  ].filter((entry): entry is [string, number] => typeof entry[1] === "number");
  const endToEnd = result.latency_ms.end_to_end;
  const totalTiming = typeof endToEnd === "number" && endToEnd > 0
    ? endToEnd
    : Math.max(1, ...stageTimings.map(([, value]) => value));

  return (
    <section
      className={`panel result-panel ${presentation.tone} vg-guided-result ${standardMode ? "vg-standard-result" : ""} is-outcome-${presentation.outcome}`}
      aria-live="polite"
      aria-labelledby="result-heading"
    >
      <div className="trust-result-header">
        <div className="trust-result-copy">
          <p className="eyebrow">STEP 3 · YOUR RESULT</p>
          <span className={`vg-result-badge is-${presentation.tone} is-${presentation.outcome}`}><DecisionIcon tone={presentation.tone} />{presentation.badge}</span>
          <h2 id="result-heading">{presentation.heading}</h2>
          <p className="trust-result-explanation">{explanation}</p>
          <p className="vg-server-decision"><strong>Server decision:</strong> <code>{result.prevention_decision}</code></p>
        </div>
        <div className="vg-returned-signal" aria-label="Returned stage timings and audio quality metrics">
          <p>Returned check signals</p>
          <div className="vg-timing-bars">
            {stageTimings.map(([label, value]) => <div key={label}><span>{label}</span><i style={{ width: `${Math.max(4, Math.min(100, (value / totalTiming) * 100))}%` }} /><strong>{milliseconds(value)}</strong></div>)}
          </div>
          <div className="vg-quality-signal">
            <span>Voiced <strong>{result.quality.voiced_duration_seconds.toFixed(2)} s</strong></span>
            <span>Silence <strong>{(result.quality.silence_ratio * 100).toFixed(1)}%</strong></span>
            <span>SNR <strong>{result.quality.snr_proxy_db === null ? "—" : `${result.quality.snr_proxy_db.toFixed(1)} dB`}</strong></span>
          </div>
        </div>
      </div>

      <section className="vg-result-evidence" aria-labelledby="result-evidence-heading">
        <h3 id="result-evidence-heading">Server-provided reasons</h3>
        {result.reasons.length ? (
          <ul>
            {result.reasons.map((reason, index) => <li key={index}>{reason}</li>)}
          </ul>
        ) : <p className="vg-server-reason-empty">No reason was returned by the server.</p>}
      </section>

      <div className={`vg-result-next-step is-${presentation.tone} is-${presentation.outcome}`}>
        <span className="vg-result-next-eyebrow">WHAT TO DO NEXT</span>
        <p>{result.recommended_action}</p>
      </div>

      <div className="vg-result-reminder vg-result-policy-notice">
        <span aria-hidden="true">ⓘ</span>
        <p>
          <strong>Calibration and uncertainty:</strong> {result.risk.policy_notice}
        </p>
      </div>

      <details className="trust-technical-details">
        <summary>Show technical details</summary>
        <div className="vg-technical-groups">
          <details><summary>Decision</summary><dl className="technical-details"><div><dt>Analysis status</dt><dd>{result.status}</dd></div><div><dt>Prevention decision</dt><dd>{result.prevention_decision}</dd></div><div><dt>Risk action</dt><dd>{result.risk_action}</dd></div><div><dt>Risk level</dt><dd>{result.risk.level}</dd></div><div><dt>Policy rule</dt><dd>{result.risk.policy_rule}</dd></div><div><dt>Policy version</dt><dd>{result.risk.policy_version}</dd></div><div><dt>Risk model score</dt><dd>{result.risk.model_score === null ? "Unavailable" : result.risk.model_score}</dd></div>{result.anti_spoof ? <div><dt>Raw spoof score (uncalibrated)</dt><dd>{result.anti_spoof.spoof_probability}</dd></div> : null}</dl></details>
          <details><summary>Audio quality</summary><dl className="technical-details"><div><dt>Canonical audio</dt><dd>{result.preprocessing.canonical_sample_rate} Hz / {result.preprocessing.canonical_channels} channels / {result.preprocessing.canonical_samples} samples</dd></div><div><dt>VAD segments</dt><dd>{result.vad_segments.length}</dd></div><div><dt>Voiced duration (seconds)</dt><dd>{result.quality.voiced_duration_seconds}</dd></div><div><dt>Silence ratio</dt><dd>{result.quality.silence_ratio}</dd></div><div><dt>Quality flags</dt><dd>{result.quality.flags.length ? result.quality.flags.map((flag) => qualityFlagDescriptions[flag] ?? flag.replaceAll("_", " ")).join(" ") : "None observed"}</dd></div><div><dt>Peak / RMS</dt><dd>{result.quality.peak} / {result.quality.rms}</dd></div><div><dt>SNR proxy (dB)</dt><dd>{result.quality.snr_proxy_db === null ? "Unavailable" : result.quality.snr_proxy_db}</dd></div></dl></details>
          <details><summary>Model and provenance</summary><dl className="technical-details"><div><dt>Anti-spoof model</dt><dd>{result.anti_spoof ? `${result.anti_spoof.model_id} / ${result.anti_spoof.model_version}` : "Not run"}</dd></div><div><dt>Model SHA-256</dt><dd><CopyHash value={result.anti_spoof?.model_sha256} /></dd></div><div><dt>VAD model</dt><dd>{result.vad_model ? `${result.vad_model.model_id} / ${result.vad_model.model_version}` : "Not run"}</dd></div><div><dt>Model manifest</dt><dd>{result.model_manifest.version} / verified: {String(result.model_manifest.verified)}</dd></div><div><dt>Execution device</dt><dd>{result.anti_spoof?.execution_device ?? "Not run"}</dd></div><div><dt>Inference precision</dt><dd>{result.anti_spoof?.inference_precision ?? "Not run"}</dd></div>{result.anti_spoof?.runtime_note ? <div><dt>Runtime note</dt><dd>{result.anti_spoof.runtime_note}</dd></div> : null}</dl></details>
          <details><summary>Performance</summary><dl className="technical-details"><div><dt>Windows analysed</dt><dd>{result.anti_spoof?.windows_analysed ?? "Not run"}</dd></div><div><dt>Stages</dt><dd>Decode {milliseconds(result.latency_ms.decode)} / VAD {milliseconds(result.latency_ms.vad)} / Inference {milliseconds(result.latency_ms.inference)}</dd></div><div><dt>End-to-end latency</dt><dd>{milliseconds(result.latency_ms.end_to_end)}</dd></div></dl></details>
        </div>
      </details>
    </section>
  );
}
