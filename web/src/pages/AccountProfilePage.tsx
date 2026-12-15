import { useEffect, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import type { Account, AccountPlan, UsageResponse } from "../api/client";

const PLAN_LABELS: Record<AccountPlan, string> = {
  free: "Free",
  plus: "Plus",
  pro: "Pro",
};

const ACCOUNT_REFERENCE_LENGTH = 8;
const SIGN_OUT_FAILURE_MESSAGE = "We could not sign you out. Check your connection and try again.";

type SignOutStep = "idle" | "confirming" | "signing-out";

function formatDate(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat(undefined, { dateStyle: "medium" }).format(date);
}

function formatDateTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

function profileSectionTitle(title: string): string {
  return title;
}

function ProfileSection({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="vg-account-section" aria-label={profileSectionTitle(title)}>
      <h2 className="vg-account-section-title">{title}</h2>
      <div className="vg-account-section-body">{children}</div>
    </section>
  );
}

function SignOutControl({ onSignOut }: { onSignOut: () => Promise<void> }) {
  const [step, setStep] = useState<SignOutStep>("idle");
  const [error, setError] = useState<string | null>(null);
  const confirmRef = useRef<HTMLButtonElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);

  const isBusy = step === "signing-out";

  useEffect(() => {
    if (step === "confirming") confirmRef.current?.focus();
  }, [step]);

  useEffect(() => {
    if (step === "idle") return;

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || isBusy) return;
      event.preventDefault();
      setStep("idle");
      setError(null);
      triggerRef.current?.focus();
    };

    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [isBusy, step]);

  const cancelSignOut = () => {
    setStep("idle");
    setError(null);
    triggerRef.current?.focus();
  };

  const confirmSignOut = async () => {
    setStep("signing-out");
    setError(null);
    try {
      await onSignOut();
    } catch (signOutError) {
      setError(
        signOutError instanceof Error && signOutError.message
          ? signOutError.message
          : SIGN_OUT_FAILURE_MESSAGE,
      );
      setStep("confirming");
    }
  };

  if (step === "idle") {
    return (
      <div className="vg-account-signout-start">
        <button
          ref={triggerRef}
          type="button"
          className="vg-account-signout"
          onClick={() => {
            setError(null);
            setStep("confirming");
          }}
        >
          Sign out
        </button>
        <p className="vg-account-note">Signing out ends your session on this browser.</p>
      </div>
    );
  }

  return (
    <div className="vg-account-signout-confirm" role="group" aria-labelledby="vg-account-signout-question">
      <p className="vg-account-signout-question" id="vg-account-signout-question">
        Sign out of this browser?
      </p>
      <p className="vg-account-note">
        You will need your email address and password to sign in again. This action cannot be undone.
      </p>
      <div className="vg-account-signout-actions">
        <button
          type="button"
          className="vg-account-signout-cancel"
          onClick={cancelSignOut}
          disabled={isBusy}
        >
          Cancel
        </button>
        <button
          ref={confirmRef}
          type="button"
          className="vg-account-signout"
          onClick={confirmSignOut}
          disabled={isBusy}
          aria-busy={isBusy}
        >
          {isBusy ? "Signing out…" : "Sign out"}
        </button>
      </div>
      <p className="vg-visually-hidden" role="status">
        {isBusy ? "Signing out of VoiceGuard." : ""}
      </p>
      {error ? (
        <p className="vg-account-error" role="alert">
          {error}
        </p>
      ) : null}
    </div>
  );
}

export function AccountProfilePage({
  account,
  usage,
  usageError,
  theme,
  toggleTheme,
  onboardingReplay,
  onSignOut,
  onOpenHistory,
}: {
  account: Account;
  usage: UsageResponse | null;
  usageError: string | null;
  theme: "light" | "dark";
  toggleTheme: () => void;
  onboardingReplay: (() => void) | null;
  onSignOut: () => Promise<void>;
  onOpenHistory: () => void;
}) {
  const usagePercent =
    usage && usage.monthly_limit > 0
      ? Math.min(100, (usage.used_checks / usage.monthly_limit) * 100)
      : 0;

  return (
    <div className="vg-page vg-account-page">
      <header className="vg-page-heading vg-account-header">
        <p className="vg-kicker">ACCOUNT</p>
        <h1>Your account</h1>
        <p>
          This page shows what VoiceGuard knows about the account you are signed into, how many voice
          checks you have left, and how to sign out safely.
        </p>
      </header>

      <ProfileSection title="Account">
        <div className="vg-account-identity">
          <p className="vg-eyebrow">SIGNED IN AS</p>
          <p className="vg-account-email">{account.email}</p>
          <p className="vg-account-session">
            <span className="vg-account-session-dot" aria-hidden="true" />
            Active session on this browser
          </p>
        </div>
        <dl className="vg-account-meta">
          <div>
            <dt>Member since</dt>
            <dd>{formatDate(account.created_at)}</dd>
          </div>
          <div>
            <dt>Plan</dt>
            <dd>{PLAN_LABELS[account.plan]}</dd>
          </div>
          {account.role === "admin" ? (
            <div>
              <dt>Role</dt>
              <dd>Administrator</dd>
            </div>
          ) : null}
          <div>
            <dt>Account reference</dt>
            <dd className="vg-account-reference">{account.account_id.slice(0, ACCOUNT_REFERENCE_LENGTH)}</dd>
          </div>
        </dl>
        <p className="vg-account-note">
          VoiceGuard identifies your account by this email address. There is no display name or profile
          picture in this beta.
        </p>
      </ProfileSection>

      <ProfileSection title="Check allowance">
        {!usage && !usageError ? (
          <p className="vg-account-note" role="status">
            Loading your check allowance…
          </p>
        ) : null}

        {usageError ? (
          <p className="vg-account-error" role="alert">
            {usageError}
          </p>
        ) : null}

        {usage ? (
          <>
            <dl className="vg-account-meta vg-account-allowance">
              <div>
                <dt>Checks used</dt>
                <dd>{usage.used_checks}</dd>
              </div>
              <div>
                <dt>Total available checks</dt>
                <dd>{usage.monthly_limit}</dd>
              </div>
              <div>
                <dt>Checks remaining</dt>
                <dd>{usage.remaining_checks}</dd>
              </div>
            </dl>
            <div
              className="vg-account-allowance-rule"
              role="progressbar"
              aria-label="Voice checks used"
              aria-valuemin={0}
              aria-valuemax={usage.monthly_limit}
              aria-valuenow={usage.used_checks}
            >
              <span style={{ width: `${usagePercent}%` }} />
            </div>
            {usage.remaining_checks === 0 ? (
              <p className="vg-account-note">
                You have used every check available in this allowance window.
              </p>
            ) : null}
            {usage.reset_at ? (
              <p className="vg-account-note">Your allowance resets on {formatDateTime(usage.reset_at)}.</p>
            ) : null}
          </>
        ) : null}

        <button type="button" className="vg-text-link" onClick={onOpenHistory}>
          View analysis history <span aria-hidden="true">→</span>
        </button>
      </ProfileSection>

      <ProfileSection title="Session and security">
        <p>
          You are signed in on this browser. VoiceGuard keeps this session in a browser cookie that page
          scripts cannot read, and signing out ends the session on the server.
        </p>
        <p>
          To set a new password, use the password reset flow: <Link to="/forgot-password">reset your password</Link>.
        </p>
        <p className="vg-account-limitation">
          Not available in this beta: two-factor authentication, device or session management, changing your
          email address, and changing your password from inside the workspace.
        </p>
      </ProfileSection>

      <ProfileSection title="Preferences">
        <div className="vg-account-preferences">
          <div className="vg-account-preference">
            <p className="vg-account-preference-label">Theme</p>
            <button
              type="button"
              className="vg-text-link"
              onClick={toggleTheme}
            >
              Switch to {theme === "dark" ? "light" : "dark"} theme
            </button>
            <p className="vg-account-note">Your theme choice is saved on this device.</p>
          </div>
          {onboardingReplay ? (
            <div className="vg-account-preference">
              <p className="vg-account-preference-label">Workspace tour</p>
              <button type="button" className="vg-text-link" onClick={onboardingReplay}>
                Replay workspace tour
              </button>
              <p className="vg-account-note">Replay the guided tour of the workspace.</p>
            </div>
          ) : null}
        </div>
        <p className="vg-account-note vg-account-local-note">
          Local preferences (such as your theme) are saved on this device only, not to your account.
        </p>
      </ProfileSection>

      <ProfileSection title="Sign out">
        <SignOutControl onSignOut={onSignOut} />
      </ProfileSection>
    </div>
  );
}
