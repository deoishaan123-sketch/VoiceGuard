import { useCallback, useEffect, useRef, useState, type ReactElement, type ReactNode } from "react";
import { BrowserRouter, Link, Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { LandingPage } from "./pages/LandingPage";
import {
  getHealth,
  getAnalysisHistory,
  logoutAccount,
  type AnalysisHistorySummary,
} from "./api/client";
import { CoreDetectionPage } from "./pages/CoreDetectionPage";
import { HistoryPage } from "./pages/HistoryPage";
import { SpeakerVerificationPage } from "./pages/SpeakerVerificationPage";
import { ResearchLabPage } from "./pages/ResearchLabPage";
import { LoginPage } from "./pages/LoginPage";
import { RegisterPage } from "./pages/RegisterPage";
import { RecoveryRequestPage, RecoveryResetPage } from "./pages/RecoveryPage";
import { ProfilePage } from "./pages/ProfilePage";
import { AccountProfilePage } from "./pages/AccountProfilePage";

import { AuthProvider, useAuth } from "./auth/AuthContext";
import { UsageProvider, useUsage } from "./auth/UsageContext";

type Section = "dashboard" | "protect" | "verification" | "history" | "research" | "how-it-works" | "profile";
type Theme = "light" | "dark";
type HealthState = {
  status: string;
  model_ready: boolean;
  model_manifest_version: string;
};

type SidebarIconName = "overview" | "audio" | "guide" | "verify" | "history" | "research";
type OnboardingStage = "welcome" | "tour" | "complete";

const onboardingSteps = [
  {
    id: "overview",
    title: "Your overview",
    description: "See your available checks, recent activity, and the quickest next step from one calm starting point.",
    selector: '[data-onboarding-target="overview"]',
  },
  {
    id: "protect",
    title: "Protect a voice",
    description: "Add a recording or record one now. VoiceGuard checks the sample for warning signs before you act.",
    selector: '[data-onboarding-target="audio-input"]',
  },
  {
    id: "results",
    title: "Understand the result",
    description: "Read the plain-language outcome and recommended action. A voice check is one signal, not proof of identity.",
    selector: '[data-onboarding-target="results"], .vg-first-time-guide',
  },
  {
    id: "verification",
    title: "Verify a speaker",
    description: "Create a voice profile for someone familiar, then compare a new recording with it when you need another check.",
    selector: '.vg-speaker-page',
  },
  {
    id: "history",
    title: "Find past checks",
    description: "My Activity keeps your previous checks together so you can review an outcome again when needed.",
    selector: '.vg-history-page',
  },
] as const;

const onboardingStoragePrefix = "voxguard-onboarding:";

function onboardingStorageKey(accountId: string): string {
  return `${onboardingStoragePrefix}${accountId}`;
}

function OnboardingTour({
  accountId,
  onReplayReady,
}: {
  accountId: string;
  onReplayReady: (replay: () => void) => void;
}) {
  const [stage, setStage] = useState<OnboardingStage | null>(null);
  const [stepIndex, setStepIndex] = useState(0);
  const [transitionDirection, setTransitionDirection] = useState<"forward" | "backward">("forward");
  const [targetRect, setTargetRect] = useState<DOMRect | null>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const restoreFocusRef = useRef<HTMLElement | null>(null);

  const readPreference = () => {
    try {
      const value = localStorage.getItem(onboardingStorageKey(accountId));
      return value ? JSON.parse(value) as { completed?: boolean; neverShowAutomatically?: boolean } : null;
    } catch {
      return null;
    }
  };

  const writePreference = (neverShowAutomatically = false) => {
    localStorage.setItem(onboardingStorageKey(accountId), JSON.stringify({
      completed: true,
      neverShowAutomatically,
    }));
  };

  const openTour = (nextStage: OnboardingStage = "welcome") => {
    restoreFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setStepIndex(0);
    setTransitionDirection("forward");
    setStage(nextStage);
  };

  const changeStep = (nextIndex: number) => {
    setTransitionDirection(nextIndex >= stepIndex ? "forward" : "backward");
    setStepIndex(nextIndex);
  };

  const closeTour = (savePreference = true, neverShowAutomatically = false) => {
    if (savePreference) writePreference(neverShowAutomatically);
    setStage(null);
    setTargetRect(null);
    window.requestAnimationFrame(() => restoreFocusRef.current?.focus());
  };

  useEffect(() => {
    const preference = readPreference();
    if (!preference?.completed && !preference?.neverShowAutomatically) {
      openTour();
    }
    onReplayReady(() => openTour());
  }, [accountId, onReplayReady]);

  useEffect(() => {
    if (!stage) return;
    window.requestAnimationFrame(() => dialogRef.current?.focus());
  }, [stage]);

  useEffect(() => {
    if (stage !== "tour") return;
    const target = document.querySelector<HTMLElement>(onboardingSteps[stepIndex].selector);
    if (!target) {
      setTargetRect(null);
      return;
    }

    target.scrollIntoView({ behavior: "smooth", block: "center", inline: "nearest" });
    const updateRect = () => setTargetRect(target.getBoundingClientRect());
    const frame = window.requestAnimationFrame(updateRect);
    window.addEventListener("resize", updateRect);
    window.addEventListener("scroll", updateRect, { passive: true });
    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener("resize", updateRect);
      window.removeEventListener("scroll", updateRect);
    };
  }, [stage, stepIndex]);

  useEffect(() => {
    if (!stage) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        closeTour();
      }
    };
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [stage]);

  const currentStep = onboardingSteps[stepIndex];
  if (!stage) return null;

  return (
    <div className={`vg-onboarding-overlay is-${stage}`} role="presentation">
      {stage === "tour" && targetRect ? (
        <div
          className="vg-onboarding-spotlight"
          aria-hidden="true"
          style={{
            top: Math.max(8, targetRect.top - 8),
            left: Math.max(8, targetRect.left - 8),
            width: targetRect.width + 16,
            height: targetRect.height + 16,
          }}
        />
      ) : null}
      <div
        ref={dialogRef}
        className="vg-onboarding-dialog"
        role="dialog"
        aria-modal="false"
        aria-labelledby="vg-onboarding-title"
        aria-describedby="vg-onboarding-description"
        tabIndex={-1}
      >
        <div key={`${stage}-${stepIndex}`} className={`vg-onboarding-content is-${transitionDirection}`}>
        {stage === "welcome" ? (
          <>
            <p className="vg-eyebrow">WELCOME TO VOICEGUARD</p>
            <h2 id="vg-onboarding-title">A clearer next step starts here.</h2>
            <p id="vg-onboarding-description">Take a short tour of the workspace, or explore at your own pace.</p>
            <div className="vg-onboarding-actions">
              <button className="vg-button vg-button-primary" type="button" onClick={() => openTour("tour")}>Start the tour</button>
              <button className="vg-button vg-button-quiet" type="button" onClick={() => closeTour()}>Skip for now</button>
            </div>
            <button className="vg-onboarding-never" type="button" onClick={() => closeTour(true, true)}>Never show automatically</button>
          </>
        ) : stage === "complete" ? (
          <>
            <p className="vg-eyebrow">YOU ARE READY</p>
            <h2 id="vg-onboarding-title">You know where to start.</h2>
            <p id="vg-onboarding-description">Run a voice check whenever a recording or request feels unexpected.</p>
            <div className="vg-onboarding-actions">
              <button className="vg-button vg-button-primary" type="button" onClick={() => closeTour()}>Go to my workspace</button>
              <button className="vg-button vg-button-quiet" type="button" onClick={() => openTour("tour")}>Replay the tour</button>
            </div>
          </>
        ) : (
          <>
            <div className="vg-onboarding-progress" aria-live="polite">
              <span>STEP {stepIndex + 1} OF {onboardingSteps.length}</span>
              <span>{currentStep.id}</span>
            </div>
            <h2 id="vg-onboarding-title">{currentStep.title}</h2>
            <p id="vg-onboarding-description">{currentStep.description}</p>
            {!targetRect ? <p className="vg-onboarding-unavailable">This part of the workspace is not available right now, so you can continue to the next step.</p> : null}
            <div className="vg-onboarding-actions">
              <button className="vg-button vg-button-quiet" type="button" onClick={() => changeStep(Math.max(0, stepIndex - 1))} disabled={stepIndex === 0}>Back</button>
              {stepIndex === onboardingSteps.length - 1 ? (
                <button className="vg-button vg-button-primary" type="button" onClick={() => setStage("complete")}>Finish</button>
              ) : (
                <button className="vg-button vg-button-primary" type="button" onClick={() => changeStep(stepIndex + 1)}>Next</button>
              )}
              </div>
            <button className="vg-onboarding-never" type="button" onClick={() => closeTour()}>Skip tour</button>
          </>
        )}
      </div>
    </div>
    </div>
  );
}

const sectionConfig: Array<{ id: Section; label: string; icon: SidebarIconName }> = [
  { id: "dashboard", label: "Overview", icon: "overview" },
  { id: "how-it-works", label: "How it works", icon: "guide" },
  { id: "protect", label: "Analyze audio", icon: "audio" },
  { id: "research", label: "Research Lab", icon: "research" },
  { id: "verification", label: "Speaker verification", icon: "verify" },
  { id: "history", label: "History", icon: "history" },
  { id: "profile", label: "Profile", icon: "guide" },
];

const standardSectionConfig: Array<{ id: Section; label: string; icon: SidebarIconName }> = [
  { id: "dashboard", label: "Overview", icon: "overview" },
  { id: "protect", label: "Protect a voice", icon: "audio" },
  { id: "verification", label: "Speaker verification", icon: "verify" },
  { id: "history", label: "My activity", icon: "history" },
  { id: "how-it-works", label: "How VoiceGuard works", icon: "guide" },
  { id: "profile", label: "Profile", icon: "guide" },
];

const workspaceSections: Section[] = [
  "dashboard",
  "how-it-works",
  "protect",
  "research",
  "verification",
  "history",
  "profile",
];

function sectionFromLocation(): Section {
  const hashSection = window.location.hash.slice(1) as Section;
  if (workspaceSections.includes(hashSection)) return hashSection;

  const querySection = new URLSearchParams(window.location.search).get("section") as Section;
  return workspaceSections.includes(querySection) ? querySection : "dashboard";
}

function sectionForMode(adminMode: boolean): Section {
  const requested = sectionFromLocation();
  return !adminMode && requested === "research" ? "dashboard" : requested;
}

function SidebarIcon({ name }: { name: SidebarIconName }) {
  const paths: Record<SidebarIconName, ReactNode> = {
    overview: <><rect x="4" y="4" width="6" height="6" rx="1" /><rect x="14" y="4" width="6" height="6" rx="1" /><rect x="4" y="14" width="6" height="6" rx="1" /><rect x="14" y="14" width="6" height="6" rx="1" /></>,
    audio: <><path d="M12 4v10a3 3 0 1 1-2-2.83" /><path d="M12 6 19 4v9" /><path d="M19 10a3 3 0 1 1-2-2.83" /></>,
    guide: <><circle cx="12" cy="12" r="8" /><path d="M12 10v5M12 7h.01" /></>,
    verify: <><path d="M20 11.5V19a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1h10" /><path d="m9 12 2 2 8-8" /></>,
    history: <><path d="M4 12a8 8 0 1 0 2.34-5.66L4 8.67" /><path d="M4 4v4.67h4.67M12 7v5l3 2" /></>,
    research: <><path d="m12 3 1.65 5.35L19 10l-5.35 1.65L12 17l-1.65-5.35L5 10l5.35-1.65L12 3Z" /><path d="m19 16 .7 2.3L22 19l-2.3.7L19 22l-.7-2.3L16 19l2.3-.7L19 16Z" /></>,
  };
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>;
}

function getInitialTheme(): Theme {
  const stored = localStorage.getItem("voxguard-theme");
  if (stored === "light" || stored === "dark") return stored;

  return window.matchMedia("(prefers-color-scheme: light)").matches
    ? "light"
    : "dark";
}

function Dashboard({
  health,
  onProtect,
  onHowItWorks,
}: {
  health: HealthState | null;
  onProtect: () => void;
  onHowItWorks: () => void;
}) {
  const { usage, error: usageError } = useUsage();

  const ready = Boolean(health?.model_ready);
  const usagePercent = usage && usage.monthly_limit > 0
    ? Math.min(100, (usage.used_checks / usage.monthly_limit) * 100)
    : 0;

  return (
    <div className="vg-page vg-overview-page">
      <section className="vg-overview-hero">
        <div className="vg-overview-hero-copy">
          <p className="vg-kicker">YOUR VOICE SECURITY WORKSPACE</p>
          <h1>Check a voice recording before you act.</h1>
          <p>
            Add a recording, run the voice check, and follow the guidance.
            You do not need any technical knowledge to get started.
          </p>
          <div className="vg-overview-actions">
            <button className="vg-button vg-button-primary" onClick={onProtect}>
              Start a voice check <span className="vg-button-arrow" aria-hidden="true">&#8594;</span>
            </button>
            <button className="vg-button vg-button-quiet" onClick={onHowItWorks}>
              How it works
            </button>
          </div>
        </div>

        <aside className="vg-engine-card" aria-label="Analysis service status">
          <div className="vg-engine-card-heading">
            <span>Analysis service</span>
            <span className={`vg-engine-indicator ${ready ? "is-ready" : ""}`} />
          </div>
          <strong className="vg-engine-state">
            {ready ? "Ready for voice checks" : health ? "Not ready yet" : "Checking connection"}
          </strong>
          <p>
            {ready
              ? "The B0 anti-spoof model is available for supported audio samples."
              : "VoiceGuard will let you know when the analysis service is available."}
          </p>
          <div className="vg-engine-meta">
            <span>Detection model</span>
            <strong>AASIST-L / B0</strong>
          </div>
          {health?.model_manifest_version ? (
            <div className="vg-engine-meta">
              <span>Model manifest</span>
              <strong>{health.model_manifest_version}</strong>
            </div>
          ) : null}
        </aside>
      </section>

      <section className="vg-overview-metrics" aria-label="Workspace status">
        <article className="vg-metric-card">
          <div className="vg-metric-heading">
            <span>Voice-check allowance</span>
            <span className="vg-metric-symbol" aria-hidden="true">&#9638;</span>
          </div>
          <strong className="vg-metric-value">{usage ? `${usage.remaining_checks} left` : "—"}</strong>
          <p>{usage ? `${usage.used_checks} used of ${usage.monthly_limit} checks` : usageError ?? "Loading your check allowance"}</p>
          <div
            className="vg-metric-progress"
            role="progressbar"
            aria-label="Voice checks used"
            aria-valuemin={0}
            aria-valuemax={usage?.monthly_limit ?? 0}
            aria-valuenow={usage?.used_checks ?? 0}
          >
            <span style={{ width: `${usagePercent}%` }} />
          </div>
        </article>

      </section>

      <section className="vg-overview-outcomes">
        <div className="vg-section-heading">
          <div>
            <p className="vg-eyebrow">CLEAR NEXT STEPS</p>
            <h2>What each result means</h2>
          </div>
          <span className="vg-soft-chip">Policy guidance</span>
        </div>
        <div className="vg-outcome-grid">
          <article className="vg-outcome-card outcome-allow">
            <span className="vg-outcome-label">Allow</span>
            <h3>No strong warning signs</h3>
            <p>You can continue with normal care. A low-risk result still does not prove who is speaking.</p>
          </article>
          <article className="vg-outcome-card outcome-stepup">
            <span className="vg-outcome-label">Step-up</span>
            <h3>Check another way</h3>
            <p>Pause first. Contact the person using a phone number or channel you already trust.</p>
          </article>
          <article className="vg-outcome-card outcome-block">
            <span className="vg-outcome-label">Blocked</span>
            <h3>Do not act yet</h3>
            <p>Keep the request on hold. Verify the person independently before doing anything sensitive.</p>
          </article>
          <article className="vg-outcome-card outcome-stepup">
            <span className="vg-outcome-label">New sample needed</span>
            <h3>A clearer recording is needed</h3>
            <p>The check could not use this audio. Capture another sample before relying on a voice result.</p>
          </article>
          <article className="vg-outcome-card outcome-stepup">
            <span className="vg-outcome-label">Hold</span>
            <h3>Do not proceed</h3>
            <p>The service has not provided a usable decision. Keep the sensitive action on hold and follow the server guidance.</p>
          </article>
        </div>
      </section>

      <section className="vg-overview-how">
        <div>
          <p className="vg-eyebrow">A SIMPLE WORKFLOW</p>
          <h2>Three simple steps.</h2>
          <p>Add a recording, run the check, then follow the plain-language recommendation. VoiceGuard guides you along the way.</p>
        </div>
        <button className="vg-text-link" onClick={onHowItWorks}>
          Explore how it works <span aria-hidden="true">&#8594;</span>
        </button>
      </section>

      <p className="vg-overview-disclaimer">Voice screening is not identity verification. Always use a known contact method for requests involving money, credentials, or sensitive information.</p>
    </div>
  );
}

function formatOverviewDate(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;

  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date);
}

function getOverviewOutcome(item: AnalysisHistorySummary) {
  if (item.status === "MODEL_UNAVAILABLE") {
    return { label: "Model unavailable", className: "is-inconclusive" };
  }

  if (item.status === "INSUFFICIENT_EVIDENCE" || item.risk_level === "INSUFFICIENT_EVIDENCE") {
    return { label: "Insufficient evidence", className: "is-inconclusive" };
  }

  if (item.risk_level === "HIGH") {
    return { label: "High risk", className: "is-high" };
  }

  if (item.risk_level === "SUSPICIOUS") {
    return { label: "Suspicious", className: "is-suspicious" };
  }

  return { label: "Low risk", className: "is-low" };
}

function StandardDashboard({
  onProtect,
  onVerification,
  onHistory,
  onHowItWorks,
}: {
  onProtect: () => void;
  onVerification: () => void;
  onHistory: () => void;
  onHowItWorks: () => void;
}) {
  const { usage, error: usageError } = useUsage();

const [recentChecks, setRecentChecks] = useState<AnalysisHistorySummary[] | null>(null);
const [historyError, setHistoryError] = useState<string | null>(null);

useEffect(() => {
  let active = true;

  getAnalysisHistory(1, 4)
    .then((response) => {
      if (active) setRecentChecks(response.items);
    })
    .catch((loadError) => {
      if (active) {
        setHistoryError(
          loadError instanceof Error
            ? loadError.message
            : "Recent checks could not be loaded.",
        );
      }
    });

  return () => {
    active = false;
  };
}, []);

  return (
    <div className="vg-page vg-standard-overview">
      <section className="vg-standard-welcome">
        <div>
          <p className="vg-kicker">YOUR VOICE PROTECTION</p>
          <h1>Feel more confident before you act.</h1>
          <p>
            Check a voice recording for warning signs, verify a familiar speaker,
            and use clear next steps when a request feels unexpected.
          </p>
<button className="vg-button vg-button-primary" onClick={onProtect}>
              Protect a voice <span className="vg-button-arrow" aria-hidden="true">→</span>
          </button>
        </div>
        <div className="vg-standard-welcome-mark" aria-hidden="true">
          <span>V</span>
          <i />
        </div>
      </section>

      <section className="vg-standard-summary" aria-label="Your protection summary">
        <article>
          <span className="vg-eyebrow">ALLOWANCE</span>
          <strong>{usage ? `${usage.remaining_checks} checks left` : "Checks available"}</strong>
          <p>{usage ? `${usage.used_checks} of ${usage.monthly_limit} used` : usageError ?? "Your allowance is loading."}</p>
        </article>
        <article>
          <span className="vg-eyebrow">QUICK ACTION</span>
          <strong>Check a new recording</strong>
          <button className="vg-text-link" onClick={onProtect}>Start a check <span aria-hidden="true">→</span></button>
        </article>
        <article>
          <span className="vg-eyebrow">YOUR ACTIVITY</span>
          <strong>Review past checks</strong>
          <button className="vg-text-link" onClick={onHistory}>Open My Activity <span aria-hidden="true">→</span></button>
        </article>
      </section>

          <section className="vg-standard-recent" aria-labelledby="vg-recent-heading">
        <div className="vg-section-heading">
          <div>
            <p className="vg-eyebrow">RECENT ACTIVITY</p>
            <h2 id="vg-recent-heading">Your latest voice checks</h2>
          </div>
          <button type="button" className="vg-text-link" onClick={onHistory}>
            View all activity
          </button>
        </div>

        {recentChecks === null && !historyError ? (
          <p className="vg-recent-state" role="status">
            Loading recent checks…
          </p>
        ) : null}

        {historyError ? (
          <p className="vg-recent-state is-error" role="alert">
            {historyError}
          </p>
        ) : null}

        {!historyError && recentChecks?.length === 0 ? (
          <div className="vg-recent-state">
            <strong>No saved checks yet.</strong>
            <span>Your completed analyses will appear here.</span>
          </div>
        ) : null}

        {!historyError && recentChecks && recentChecks.length > 0 ? (
          <div className="vg-recent-list">
            {recentChecks.map((item) => {
              const classification = getOverviewOutcome(item);

              return (
                <button
                  key={item.analysis_id}
                  type="button"
                  className="vg-recent-entry"
                  onClick={onHistory}
                >
                  <span className={`vg-history-risk-badge ${classification.className}`}>
                    {classification.label}
                  </span>
                  <span className="vg-recent-date">
                    {formatOverviewDate(item.created_at)}
                  </span>
                  <span className="vg-recent-status">{item.status.replaceAll("_", " ")}</span>
                  <span className="vg-recent-action">View activity →</span>
                </button>
              );
            })}
          </div>
        ) : null}
      </section>

      <section className="vg-standard-shortcuts" aria-labelledby="standard-shortcuts-heading">
        <div className="vg-section-heading">
          <div>
            <p className="vg-eyebrow">KEEP GOING</p>
            <h2 id="standard-shortcuts-heading">Choose what you need</h2>
          </div>
        </div>
        <div className="vg-standard-shortcut-grid">
          <button onClick={onVerification}>
            <span className="vg-standard-shortcut-icon" aria-hidden="true">◆</span>
            <strong>Verify a speaker</strong>
            <span>Compare a new recording with a voice profile you created.</span>
            <b aria-hidden="true">→</b>
          </button>
          <button onClick={onHowItWorks}>
            <span className="vg-standard-shortcut-icon" aria-hidden="true">?</span>
            <strong>Learn how it works</strong>
            <span>Understand what VoiceGuard checks and how to use the result.</span>
            <b aria-hidden="true">→</b>
          </button>
        </div>
      </section>

      <p className="vg-overview-disclaimer">
        Voice screening is one helpful signal, not proof of identity. For sensitive requests,
        always use a trusted contact method as well.
      </p>
    </div>
  );
}

function HowItWorks() {
  return (
    <div className="vg-page vg-how-page">
      <div className="vg-page-heading">
        <p className="vg-kicker">HOW VOICEGUARD WORKS</p>
        <h1>Understand the signal. Choose the next step.</h1>
        <p>Follow the steps below. You do not need to understand audio or AI to use VoiceGuard.</p>
      </div>

      <section className="vg-how-grid" aria-label="Voice screening steps">
        <article className="vg-how-card">
          <span className="vg-how-number">01</span>
          <h2>Add a recording</h2>
          <p>Choose an audio file saved on your device or record one now. For a useful check, use one person speaking clearly for about five seconds or longer.</p>
        </article>
        <article className="vg-how-card">
          <span className="vg-how-number">02</span>
          <h2>Run the voice check</h2>
          <p>VoiceGuard first checks that the recording contains enough clear speech. The B0 anti-spoof model then looks for patterns associated with fake or spoofed audio.</p>
        </article>
        <article className="vg-how-card">
          <span className="vg-how-number">03</span>
          <h2>Follow the guidance</h2>
          <p>You will see whether the sample raises a lower-risk signal, needs another check, or shows high risk. If the recording is unclear, VoiceGuard may ask you to try again.</p>
        </article>
      </section>

      <section className="vg-how-note-grid">
        <article className="vg-how-note">
          <p className="vg-eyebrow">IMPORTANT TO KNOW</p>
          <h2>Use a second route for sensitive requests.</h2>
          <p>For money, passwords, or private information, contact the person using details you already trust.</p>
        </article>
        <article className="vg-how-note">
          <p className="vg-eyebrow">WHEN EVIDENCE IS UNCLEAR</p>
          <h2>Sometimes you need a better recording.</h2>
          <p>If there is not enough clear speech, try again in a quieter place. Ask one person to speak naturally for at least five seconds.</p>
        </article>
        <article className="vg-how-note">
          <p className="vg-eyebrow">ADDITIONAL VERIFICATION</p>
          <h2>Some requests need a second check.</h2>
          <p>When VoiceGuard recommends extra verification, confirm the request using a separate contact method you already trust. Do not rely on the voice alone.</p>
        </article>
      </section>
    </div>
  );
}

function Placeholder({
  title,
  eyebrow,
  description,
}: {
  title: string;
  eyebrow: string;
  description: string;
}) {
  return (
    <div className="vg-page">
      <section className="vg-card vg-placeholder">
        <p className="vg-eyebrow">{eyebrow}</p>
        <h1>{title}</h1>
        <p>{description}</p>
        <span className="vg-soft-chip">Coming next</span>
      </section>
    </div>
  );
}

function ProductApp({ adminMode }: { adminMode: boolean }) {
  const navigate = useNavigate();
  const [section, setSection] = useState<Section>(() => sectionForMode(adminMode));
  const [theme, setTheme] = useState<Theme>(() => getInitialTheme());
  const { account, setAccount } = useAuth();
  const { usage, error: usageError } = useUsage();
  const [isLoggingOut, setIsLoggingOut] = useState(false);
  const [logoutError, setLogoutError] = useState<string | null>(null);
  const [accountMenuOpen, setAccountMenuOpen] = useState(false);
  const [onboardingReplay, setOnboardingReplay] = useState<(() => void) | null>(null);
  const [servicePanelOpen, setServicePanelOpen] = useState(false);
  const [isCheckingService, setIsCheckingService] = useState(false);
  const [hasCheckedHealth, setHasCheckedHealth] = useState(false);
  const servicePanelRef = useRef<HTMLDivElement>(null);
  const serviceTriggerRef = useRef<HTMLButtonElement>(null);
  const serviceCloseRef = useRef<HTMLButtonElement>(null);
  const accountMenuRef = useRef<HTMLDivElement>(null);
  const accountTriggerRef = useRef<HTMLButtonElement>(null);
  const [health, setHealth] = useState<{
    status: string;
    model_ready: boolean;
    model_manifest_version: string;
  } | null>(null);

  const sectionElementId = (id: Section) => `workspace-${id}`;
  const scrollToSection = (id: Section, updateUrl = true) => {
    if (updateUrl && window.location.hash !== `#${id}`) {
      window.history.pushState(null, "", `${window.location.pathname}${window.location.search}#${id}`);
    }
    document.getElementById(sectionElementId(id))?.scrollIntoView({ behavior: "smooth", block: "start" });
    setSection(id);
  };

  useEffect(() => {
    const elements = Array.from(document.querySelectorAll<HTMLElement>("[data-workspace-section]"));
    if (!elements.length) return;
    let frame: number | null = null;
    let activeIndex = 0;
    const updateActiveSection = () => {
      frame = null;
      const marker = (document.querySelector(".vg-topbar")?.getBoundingClientRect().bottom ?? 0) + 32;
      const positions = elements.map((element) => element.getBoundingClientRect().top);
      let nextIndex = activeIndex;
      while (nextIndex + 1 < positions.length && positions[nextIndex + 1] <= marker) nextIndex += 1;
      while (nextIndex > 0 && positions[nextIndex] > marker + 72) nextIndex -= 1;
      if (nextIndex !== activeIndex) {
        activeIndex = nextIndex;
        const next = elements[nextIndex].getAttribute("data-workspace-section") as Section | null;
        if (next) setSection(next);
      }
    };
    const handleScroll = () => {
      if (frame === null) frame = window.requestAnimationFrame(updateActiveSection);
    };
    window.addEventListener("scroll", handleScroll, { passive: true });
    updateActiveSection();
    return () => {
      window.removeEventListener("scroll", handleScroll);
      if (frame !== null) window.cancelAnimationFrame(frame);
    };
  }, []);

  useEffect(() => {
    const requested = sectionForMode(adminMode);
    if (!adminMode && sectionFromLocation() === "research") {
      window.history.replaceState(null, "", `${window.location.pathname}${window.location.search}#dashboard`);
    }
    if (requested === "dashboard" && !window.location.hash && !window.location.search.includes("section=")) return;
    window.requestAnimationFrame(() => scrollToSection(requested, !window.location.hash));

    const handleLocationChange = () => {
      const nextSection = sectionForMode(adminMode);
      if (!adminMode && sectionFromLocation() === "research") {
        window.history.replaceState(null, "", `${window.location.pathname}${window.location.search}#dashboard`);
      }
      setSection(nextSection);
      document.getElementById(sectionElementId(nextSection))?.scrollIntoView({ behavior: "smooth", block: "start" });
    };

    window.addEventListener("hashchange", handleLocationChange);
    window.addEventListener("popstate", handleLocationChange);
    return () => {
      window.removeEventListener("hashchange", handleLocationChange);
      window.removeEventListener("popstate", handleLocationChange);
    };
  }, [adminMode]);

  const refreshHealth = () => {
    return getHealth()
      .then((response) => {
        setHealth(response);
        setHasCheckedHealth(true);
        return response;
      })
      .catch(() => {
        setHealth(null);
        setHasCheckedHealth(true);
        return null;
      });
  };

  useEffect(() => {
    refreshHealth();
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("voxguard-theme", theme);
  }, [theme]);

  useEffect(() => {
    if (!servicePanelOpen) return;

    const handlePointerDown = (event: PointerEvent) => {
      if (!servicePanelRef.current?.contains(event.target as Node)) {
        setServicePanelOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setServicePanelOpen(false);
        serviceTriggerRef.current?.focus();
      }
    };

    document.addEventListener("pointerdown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("pointerdown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [servicePanelOpen]);

  useEffect(() => {
    if (!accountMenuOpen) return;

    const handlePointerDown = (event: PointerEvent) => {
      if (!accountMenuRef.current?.contains(event.target as Node)) {
        setAccountMenuOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setAccountMenuOpen(false);
        accountTriggerRef.current?.focus();
      }
    };

    document.addEventListener("pointerdown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("pointerdown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [accountMenuOpen]);

  useEffect(() => {
    if (servicePanelOpen) {
      window.requestAnimationFrame(() => serviceCloseRef.current?.focus());
    }
  }, [servicePanelOpen]);

  const closeServicePanel = () => {
    setServicePanelOpen(false);
    serviceTriggerRef.current?.focus();
  };

  const checkServiceAgain = async () => {
    setIsCheckingService(true);
    await refreshHealth();
    setIsCheckingService(false);
  };

  const navItems = sectionConfig.map((item) => ({ ...item, available: true }));
  const navGroups = [
    { label: "WORKSPACE", items: navItems.slice(0, 3) },
    { label: "INVESTIGATE", items: navItems.slice(3, 5) },
    { label: "EVIDENCE", items: navItems.slice(5) },
  ];

  const toggleTheme = () => {
    setTheme((current) => (current === "dark" ? "light" : "dark"));
  };

  const registerOnboardingReplay = useCallback((replay: () => void) => {
    setOnboardingReplay(() => replay);
  }, []);

  const handleLogout = async () => {
    setAccountMenuOpen(false);
    setIsLoggingOut(true);
    try {
      await logoutAccount();
      setAccount(null);
      navigate("/");
    } catch (error) {
      setIsLoggingOut(false);
      throw error;
    }
  };

  return (
    <div className={`vg-app ${adminMode ? "vg-admin-experience" : "vg-standard-experience"}`}>
      <aside className="vg-sidebar">
        <div className="vg-sidebar-header">
          <button
            type="button"
            className="vg-brand"
            onClick={() => scrollToSection("dashboard")}
            aria-label="Go to VoiceGuard dashboard"
            title="Go to dashboard"
          >
            <div className="vg-brand-mark" aria-hidden="true">V</div>
            <div className="vg-brand-copy">
              <strong>VOICEGUARD</strong>
              <span>Voice security</span>
            </div>
          </button>
        </div>

        <nav className="vg-nav" aria-label={adminMode ? "Administrator navigation" : "Your VoiceGuard navigation"}>
          {(adminMode ? navGroups : [{ label: "YOUR VOICEGUARD", items: standardSectionConfig.map((item) => ({ ...item, available: true })) }]).map((group) => (
            <div className="vg-nav-group" key={group.label}>
              <p className="vg-nav-group-label">{group.label}</p>
              {group.items.map((item) => (
                <button
                  key={item.id}
                  className={`vg-nav-item ${section === item.id ? "is-active" : ""}`}
                  onClick={() => {
                    if (!item.available) return;
                    scrollToSection(item.id);
                  }}
                  disabled={!item.available}
                  aria-label={item.label}
                  aria-current={section === item.id ? "page" : undefined}
                  title={item.available ? item.label : `${item.label} is coming soon`}
                  data-onboarding-target={item.id === "dashboard" || item.id === "protect" || item.id === "verification" || item.id === "history" ? item.id : undefined}
                >
                  <span className="vg-nav-icon"><SidebarIcon name={item.icon} /></span>
                  <span>{item.label}</span>
                  {!item.available ? <small>SOON</small> : null}
                </button>
              ))}
            </div>
          ))}
        </nav>

        <div className="vg-sidebar-bottom">
          <button
            className={`vg-sidebar-service ${health?.model_ready ? "is-ready" : hasCheckedHealth ? "is-attention" : "is-checking"}`}
            type="button"
            onClick={() => setServicePanelOpen(true)}
            aria-label={health?.model_ready ? "Open service status: ready" : hasCheckedHealth ? "Open service status: needs attention" : "Open service status: checking"}
            aria-controls="vg-service-status-panel"
            aria-expanded={servicePanelOpen}
            title="Open service status"
          >
            <span className={`vg-mini-orb ${health?.model_ready ? "" : "is-offline"}`}>
              {health?.model_ready ? "\u2713" : "!"}
            </span>
            <span className="vg-visually-hidden">Service status</span>
          </button>
          {account ? (
            <div className="vg-account-menu-wrap" ref={accountMenuRef}>
              {accountMenuOpen ? (
                <div className="vg-account-menu" id="vg-account-menu" role="menu" aria-label="Account menu">
                  <p className="vg-account-menu-email">{account.email}</p>
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      setAccountMenuOpen(false);
                      scrollToSection("profile");
                    }}
                  >
                    <span aria-hidden="true">◆</span> Account
                  </button>
                  {!adminMode && onboardingReplay ? (
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        setAccountMenuOpen(false);
                        onboardingReplay();
                      }}
                    >
                      <span aria-hidden="true">?</span> Replay workspace tour
                    </button>
                  ) : null}
                  <button
                    type="button"
                    role="menuitem"
                    onClick={async () => {
                      setAccountMenuOpen(false);
                      try {
                        await handleLogout();
                      } catch (error) {
                        setLogoutError(
                          error instanceof Error
                            ? error.message
                            : "We could not sign you out. Please check your connection and try again.",
                        );
                      }
                    }}
                    disabled={isLoggingOut}
                  >
                    <span aria-hidden="true">↪</span> {isLoggingOut ? "Signing out..." : "Sign out"}
                  </button>
                </div>
              ) : null}
              <button
                ref={accountTriggerRef}
                className="vg-account-trigger"
                type="button"
                onClick={() => setAccountMenuOpen((open) => !open)}
                aria-label="Manage account"
                aria-controls="vg-account-menu"
                aria-expanded={accountMenuOpen}
                title="Manage account"
              >
                <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
                  <circle cx="12" cy="8" r="3.2" />
                  <path d="M5.5 20c.7-3.1 2.8-4.8 6.5-4.8s5.8 1.7 6.5 4.8" />
                </svg>
                <span>Manage account</span>
              </button>
            </div>
          ) : null}
          <span className="vg-sidebar-foot">Voice screening workspace</span>
        </div>
      </aside>

      <main className="vg-main">
        <header className="vg-topbar">
          <div className="vg-topbar-heading">
            <div>
              <p className="vg-topbar-label">VOICEGUARD</p>
              <span className="vg-topbar-title">
                {section === "dashboard"
                  ? "Overview"
                  : section === "protect"
                    ? "Analyze audio"
                    : section === "verification"
                      ? "Speaker verification"
                    : section === "how-it-works"
                      ? "How it works"
                      : section === "history"
                        ? "Analysis history"
                        : section === "research"
                          ? "Research Lab"
                          : section === "profile"
                            ? "Account"
                            : "VoiceGuard"}
              </span>
            </div>
          </div>

          <div className="vg-topbar-actions">
            <div className="vg-notification-wrap" ref={servicePanelRef}>
              <button
                ref={serviceTriggerRef}
                className={`vg-notification-button ${health?.model_ready ? "is-ready" : hasCheckedHealth ? "is-attention" : "is-checking"} ${servicePanelOpen ? "is-open" : ""}`}
                type="button"
                onClick={() => setServicePanelOpen((open) => !open)}
                aria-label={health?.model_ready ? "Service status: ready" : hasCheckedHealth ? "Service status: needs attention" : "Service status: checking"}
                aria-haspopup="dialog"
                aria-expanded={servicePanelOpen}
                aria-controls="vg-service-status-panel"
                title="Service status"
              >
                <svg aria-hidden="true" viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M18 8a6 6 0 0 0-12 0c0 7-3 7-3 9h18c0-2-3-2-3-9" />
                  <path d="M10 21h4" />
                </svg>
                {hasCheckedHealth && !health?.model_ready ? <span className="vg-notification-dot" aria-hidden="true" /> : null}
              </button>
              {servicePanelOpen ? (
                <section
                  className="vg-notification-panel"
                  id="vg-service-status-panel"
                  role="dialog"
                  aria-label="VoiceGuard service status"
                  aria-modal="false"
                >
                  <div className="vg-notification-heading">
                    <div>
                      <p className="vg-eyebrow">SERVICE STATUS</p>
                      <h2>Connection check</h2>
                    </div>
                    <button
                      ref={serviceCloseRef}
                      className="vg-notification-close"
                      type="button"
                      onClick={closeServicePanel}
                      aria-label="Close service status"
                    >
                      ×
                    </button>
                  </div>
                  <div className={`vg-notification-state ${health?.model_ready ? "is-ready" : "is-unavailable"}`}>
                    <span className="vg-notification-state-dot" />
                    <strong>
                      {health?.model_ready ? "Ready for voice checks" : hasCheckedHealth ? "Service needs attention" : "Checking connection"}
                    </strong>
                  </div>
                  <p className="vg-notification-copy">
                    {health?.model_ready
                      ? "The VoiceGuard analysis service is responding and the B0 screening model is ready."
                      : hasCheckedHealth
                        ? "The app cannot currently reach the analysis service. Check that the backend is running, then try again."
                        : "VoiceGuard is checking the connection to its analysis service."}
                  </p>
                  <div className="vg-notification-detail">
                    <span>Screening model</span>
                    <strong>AASIST-L / B0</strong>
                  </div>
                  {health?.model_manifest_version ? (
                    <div className="vg-notification-detail">
                      <span>Model manifest</span>
                      <strong>{health.model_manifest_version}</strong>
                    </div>
                  ) : null}
                  <button
                    className="vg-notification-check"
                    type="button"
                    onClick={checkServiceAgain}
                    disabled={isCheckingService}
                  >
                    {isCheckingService ? "Checking connection…" : "Check connection again"}
                  </button>
                </section>
              ) : null}
            </div>
            <button
              className="vg-theme-toggle"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
              title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
            >
              <svg aria-hidden="true" viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">{theme === "dark" ? <><circle cx="12" cy="12" r="3.5" /><path d="M12 2v2M12 20v2M4.93 4.93l1.42 1.42M17.65 17.65l1.42 1.42M2 12h2M20 12h2M4.93 19.07l1.42-1.42M17.65 6.35l1.42-1.42" /></> : <path d="M20.9 13.1A8.5 8.5 0 0 1 10.9 3.1 8.5 8.5 0 1 0 20.9 13.1Z" />}</svg>
            </button>
            {!account ? (
              <Link className="vg-signin-link" to="/login">Sign in</Link>
            ) : null}
          </div>
        </header>

        {logoutError ? (
          <div className="vg-account-logout-error" role="alert">
            {logoutError}
            <button type="button" onClick={() => setLogoutError(null)}>
              Dismiss
            </button>
          </div>
        ) : null}

        <div className="vg-continuous-content">
          <section id="workspace-dashboard" data-workspace-section="dashboard" data-onboarding-target="overview" className="vg-continuous-section">
            {adminMode ? (
              <Dashboard
                health={health}
                onProtect={() => scrollToSection("protect")}
                onHowItWorks={() => scrollToSection("how-it-works")}
              />
            ) : (
              <StandardDashboard
                onProtect={() => scrollToSection("protect")}
                onVerification={() => scrollToSection("verification")}
                onHistory={() => scrollToSection("history")}
                onHowItWorks={() => scrollToSection("how-it-works")}
              />
            )}
          </section>
          <section id="workspace-how-it-works" data-workspace-section="how-it-works" className="vg-continuous-section">
            <HowItWorks />
          </section>
          <section id="workspace-protect" data-workspace-section="protect" className="vg-continuous-section">
            <div className="vg-protect-wrap">
              <div className="vg-breadcrumb">
                <button onClick={() => scrollToSection("dashboard")}>Overview</button>
                <span>/</span>
                <strong>Analyze audio</strong>
              </div>
              <CoreDetectionPage health={health} onRetryHealth={refreshHealth} standardMode={!adminMode} />
            </div>
          </section>
          {adminMode ? <section id="workspace-research" data-workspace-section="research" className="vg-continuous-section"><ResearchLabPage /></section> : null}
          <section id="workspace-verification" data-workspace-section="verification" data-onboarding-target="verification" className="vg-continuous-section"><SpeakerVerificationPage standardMode={!adminMode} /></section>
          <section id="workspace-history" data-workspace-section="history" data-onboarding-target="history" className="vg-continuous-section"><HistoryPage standardMode={!adminMode} /></section>
          <section id="workspace-profile" data-workspace-section="profile" className="vg-continuous-section vg-workspace-profile">
            {account ? (
              <AccountProfilePage
                account={account}
                usage={usage}
                usageError={usageError}
                theme={theme}
                toggleTheme={toggleTheme}
                onboardingReplay={onboardingReplay}
                onSignOut={handleLogout}
                onOpenHistory={() => scrollToSection("history")}
              />
            ) : null}
          </section>
        </div>
      </main>
      {!adminMode && account ? (
        <OnboardingTour accountId={account.account_id} onReplayReady={registerOnboardingReplay} />
      ) : null}
    </div>
  );
}

function LoadingRoute() {
  return (
    <main className="vg-route-loading" aria-live="polite">
      <p className="vg-kicker">VOICEGUARD</p>
      <h1>Checking your session…</h1>
    </main>
  );
}

function modePath(role: "user" | "admin", destination?: string): string {
  const expectedPrefix = role === "admin" ? "/admin" : "/app";
  return destination?.startsWith(expectedPrefix) ? destination : expectedPrefix;
}

function ProtectedRoute({ children }: { children: ReactElement }) {
  const location = useLocation();
  const { account, status } = useAuth();

  if (status === "loading") return <LoadingRoute />;
  if (!account) {
    return <Navigate to="/login" replace state={{ from: `${location.pathname}${location.search}${location.hash}` }} />;
  }
  return children;
}

function UserModeRoute({ children }: { children: ReactElement }) {
  const { account, status } = useAuth();
  if (status === "loading") return <LoadingRoute />;
  if (!account) return <Navigate to="/login" replace />;
  if (account.role === "admin") return <Navigate to="/admin" replace />;
  return children;
}

function AdminModeRoute({ children }: { children: ReactElement }) {
  const { account, status } = useAuth();
  if (status === "loading") return <LoadingRoute />;
  if (!account) return <Navigate to="/login" replace />;
  if (account.role !== "admin") return <Navigate to="/app" replace />;
  return children;
}

function AuthenticatedExperience() {
  const { account } = useAuth();
  return (
    <UsageProvider>
      <ProductApp adminMode={account?.role === "admin"} />
    </UsageProvider>
  );
}

function RootExperience() {
  const { account, status } = useAuth();
  if (status === "loading") return <LoadingRoute />;
  if (!account) return <LandingPage />;
  return <Navigate to={account.role === "admin" ? "/admin" : "/app"} replace />;
}


export default function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <Routes>
          <Route path="/" element={<RootExperience />} />
          <Route path="/login" element={<LoginPage />} />
          <Route path="/register" element={<RegisterPage />} />
          <Route path="/forgot-password" element={<RecoveryRequestPage />} />
          <Route path="/reset-password" element={<RecoveryResetPage />} />
          <Route path="/profile" element={<ProfilePage />} />
          <Route
            path="/app/*"
            element={
              <ProtectedRoute>
                <UserModeRoute>
                  <AuthenticatedExperience />
                </UserModeRoute>
              </ProtectedRoute>
            }
          />
          <Route
            path="/admin/*"
            element={
              <ProtectedRoute>
                <AdminModeRoute>
                  <AuthenticatedExperience />
                </AdminModeRoute>
              </ProtectedRoute>
            }
          />
          <Route path="*" element={<LandingPage />} />
        </Routes>
      </AuthProvider>
    </BrowserRouter>
  );
}

