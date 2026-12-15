import { useEffect, useRef, useState } from "react";
import {
  analyseAudio,
  ApiError,
  type AnalysisResponse,
} from "../api/client";
import { useUsage } from "../auth/UsageContext";
import { AudioInput } from "../components/AudioInput";
import { AnalysisProgress } from "../components/AnalysisProgress";
import { AnalysisResult } from "../components/AnalysisResult";

type HealthState = {
  status: string;
  model_ready: boolean;
  model_manifest_version: string;
};

type CoreDetectionPageProps = {
  health: HealthState | null;
  onRetryHealth: () => void;
  standardMode?: boolean;
};

type StepState = "complete" | "current" | "upcoming";

function formatLocalResetTime(resetAt: string): string {
  const date = new Date(resetAt);
  if (Number.isNaN(date.getTime())) return "the next reset";
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date);
}

function WorkflowStep({
  number,
  title,
  description,
  state,
}: {
  number: string;
  title: string;
  description: string;
  state: StepState;
}) {
  return (
    <li
      className={`vg-guide-step is-${state}`}
      aria-current={state === "current" ? "step" : undefined}
    >
      <span className="vg-guide-number" aria-hidden="true">
        {state === "complete" ? "✓" : number}
      </span>
      <span className="vg-guide-copy">
        <strong>{title}</strong>
        <small>{description}</small>
      </span>
      <span className="vg-guide-state">
        {state === "complete" ? "Done" : state === "current" ? "You are here" : "Next"}
      </span>
    </li>
  );
}

export function CoreDetectionPage({
  health,
  onRetryHealth,
  standardMode = false,
}: CoreDetectionPageProps) {
  const [audio, setAudio] = useState<File | null>(null);
  const [duration, setDuration] = useState<number | null>(null);
  const [isAnalysing, setIsAnalysing] = useState(false);
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const { usage, error: usageError, refresh: refreshUsage } = useUsage();
  const abortController = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => abortController.current?.abort();
  }, []);

  const handleAudioReady = (file: File, seconds: number | null) => {
    setAudio(file);
    setDuration(seconds);
    setResult(null);
    setError(null);
  };

  const handleAudioRemoved = () => {
    abortController.current?.abort();
    setAudio(null);
    setDuration(null);
    setResult(null);
    setError(null);
  };

  const runAnalysis = async () => {
    if (!audio) {
      setError("Add a voice recording in Step 1 before starting the check.");
      return;
    }

    if (!health?.model_ready) {
      setError("The analysis service is not ready yet. Try reconnecting, then run the check again.");
      return;
    }

    abortController.current = new AbortController();
    setIsAnalysing(true);
    setError(null);
    setResult(null);

    try {
      setResult(await analyseAudio(audio, abortController.current.signal));
    } catch (analysisError) {
      if ((analysisError as Error).name !== "AbortError") {
        if (analysisError instanceof ApiError && analysisError.status === 429) {
          setError(
            "Your current voice-check allowance has been reached. "
            + "You can try again after the reset shown above.",
          );
        } else {
          setError(
            analysisError instanceof Error
              ? analysisError.message
              : "VoiceGuard could not finish the check. Please try again.",
          );
        }
      }
    } finally {
      setIsAnalysing(false);
      abortController.current = null;
      void refreshUsage();
    }
  };

  const serviceReady = Boolean(health?.model_ready);
  const stepOneState: StepState = audio ? "complete" : "current";
  const stepTwoState: StepState = result ? "complete" : audio ? "current" : "upcoming";
  const stepThreeState: StepState = result ? "current" : "upcoming";

  return (
    <main className={`vg-guided-check ${standardMode ? "vg-standard-check" : ""}`}>
      <header className="hero vg-check-hero">
        <div>
          <p className="brand">YOUR VOICE CHECK</p>
          <h1>
            Check a voice,
            <br />
            <em>before you act.</em>
          </h1>
          <p className="lede">
            Just follow the three steps below. Add a recording, run the check,
            and follow the guidance. No technical knowledge is needed.
          </p>
        </div>

        <aside className="service-state" aria-label="Analysis service status">
          <span
            className={serviceReady ? "indicator ready" : "indicator"}
            aria-hidden="true"
          />
          <div>
            <strong>
              {serviceReady
                ? "Ready for your recording"
                : health
                  ? "Service needs attention"
                  : "Checking the connection"}
            </strong>
            <small>
              {serviceReady
                ? standardMode ? "You can start a check" : "You can start a voice check"
                : "You can retry the connection below"}
            </small>
          </div>
        </aside>

        <section className="usage-panel usage-panel-compact" aria-label="Your voice-check allowance">
          <div className="usage-panel-heading">
            <div>
              <p className="eyebrow">Your checks</p>
              <strong>
                {usage
                  ? `${usage.used_checks} of ${usage.monthly_limit} used`
                  : "Allowance unavailable"}
              </strong>
            </div>
            {usage ? <span className="usage-scope">{usage.remaining_checks} left</span> : null}
          </div>

          {usage ? (
            <>
              <div
                className="usage-progress"
                role="progressbar"
                aria-label={`${usage.used_checks} of ${usage.monthly_limit} voice checks used`}
                aria-valuemin={0}
                aria-valuemax={usage.monthly_limit}
                aria-valuenow={usage.used_checks}
              >
                <span
                  style={{
                    width: `${usage.monthly_limit > 0
                      ? Math.min(100, (usage.used_checks / usage.monthly_limit) * 100)
                      : 0}%`,
                  }}
                />
              </div>
              <p className="usage-reset">
                {usage.reset_at
                  ? `Your allowance resets ${formatLocalResetTime(usage.reset_at)}`
                  : "Your allowance resets after the limit is reached"}
              </p>
            </>
          ) : (
            <p className="usage-reset" role="status">
              {usageError ?? "Loading your check allowance…"}
            </p>
          )}
        </section>
      </header>

      <section className="vg-first-time-guide" aria-labelledby="vg-first-time-heading">
        <div className="vg-guide-intro">
          <span className="vg-guide-spark" aria-hidden="true">✓</span>
          <div>
            <p className="vg-guide-eyebrow">EASY TO FOLLOW</p>
            <h2 id="vg-first-time-heading">Your voice check, step by step</h2>
            <p>You can see what to do now and what happens next.</p>
          </div>
        </div>
        <ol className="vg-guide-steps" aria-label="Voice check steps">
          <WorkflowStep
            number="1"
            title="Add a recording"
            description="Choose a saved audio file or record now."
            state={stepOneState}
          />
          <WorkflowStep
            number="2"
            title="Run the check"
            description="VoiceGuard checks the recording for warning signs."
            state={stepTwoState}
          />
          <WorkflowStep
            number="3"
            title="Follow the guidance"
            description="Read what the result means and what to do."
            state={stepThreeState}
          />
        </ol>
      </section>

      <section className="workflow vg-detection-workflow" aria-label="Voice analysis workflow">
        <AudioInput
          disabled={isAnalysing}
          onAudioReady={handleAudioReady}
          onAudioRemoved={handleAudioRemoved}
        />

        <section className="panel run-panel vg-run-panel" aria-labelledby="vg-run-heading">
          <div>
            <p className="eyebrow">STEP 2 · RUN THE CHECK</p>
            <h2 id="vg-run-heading">Ready to check this recording?</h2>
            <p>
              VoiceGuard checks that there is enough clear speech, then looks for
              warning signs that may mean the recording needs a closer look.
            </p>
          </div>

          <div className="vg-run-readiness" role="status" aria-live="polite">
            <span className={`vg-readiness-dot ${audio && serviceReady ? "is-ready" : ""}`} />
            <div>
              <strong>
                {isAnalysing
                  ? "Checking your recording…"
                  : !serviceReady
                    ? "Waiting for the analysis service"
                    : audio
                      ? "Your recording is ready"
                      : "Add a recording to continue"}
              </strong>
              <small>
                {isAnalysing
                  ? "Keep this page open while VoiceGuard works."
                  : !serviceReady
                    ? "Reconnect the service before starting a check."
                    : audio
                      ? "Select the button below when you are ready."
                      : "The button will become available after Step 1."}
              </small>
            </div>
          </div>

          {duration !== null && duration < 5 ? (
            <p className="inline-warning">
              This recording is shorter than the recommended five seconds.
              It may still work, but a longer sample can contain more useful speech.
            </p>
          ) : null}

          {error ? (
            <p className="form-error" role="alert">{error}</p>
          ) : null}

          {!serviceReady ? (
            <button
              className="button secondary"
              type="button"
              onClick={onRetryHealth}
            >
              Reconnect to VoiceGuard
            </button>
          ) : null}

          <button
            className="button primary vg-run-button"
            type="button"
            disabled={isAnalysing || !audio || !serviceReady}
            onClick={runAnalysis}
          >
            {isAnalysing ? "Checking your recording…" : "Check this recording"}
          </button>
          <p className="vg-run-footnote">
            {audio && serviceReady
              ? "Your recording will be sent to the connected VoiceGuard analysis service when you press this button."
              : "Your recording is only sent after you select “Check this recording”."}
          </p>
        </section>
      </section>

      <AnalysisProgress active={isAnalysing} />

      {result ? <AnalysisResult result={result} standardMode={standardMode} /> : null}

      <footer className="vg-check-footer">
        <span>VoiceGuard voice screening</span>
        <span>Review the result and follow the recommended action.</span>
      </footer>
    </main>
  );
}
