import { FormEvent, useState, type ReactNode } from "react";
import { Link, useLocation, useSearchParams } from "react-router-dom";
import { ApiError, confirmPasswordReset, requestPasswordReset } from "../api/client";

const emailPattern = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

function PasswordToggle({
  visible,
  onClick,
  disabled,
}: {
  visible: boolean;
  onClick: () => void;
  disabled: boolean;
}) {
  return (
    <button
      className="auth-password-toggle"
      type="button"
      onClick={onClick}
      aria-label={visible ? "Hide password" : "Show password"}
      disabled={disabled}
    >
      <svg viewBox="0 0 24 24" aria-hidden="true">
        {visible ? (
          <>
            <path d="m3 3 18 18" />
            <path d="M10.6 10.6a2 2 0 0 0 2.8 2.8" />
            <path d="M9.9 5.2A10.7 10.7 0 0 1 12 5c5.2 0 8.7 4.3 9.8 7a15.7 15.7 0 0 1-3.1 4.2" />
            <path d="M6.2 6.2C3.9 7.7 2.6 10.2 2.2 12c.5 2.2 3.9 7 9.8 7 1 0 1.9-.1 2.7-.4" />
          </>
        ) : (
          <>
            <path d="M2.2 12S5.7 5 12 5s9.8 7 9.8 7-3.5 7-9.8 7-9.8-7-9.8-7Z" />
            <circle cx="12" cy="12" r="2.5" />
          </>
        )}
      </svg>
      <span>{visible ? "Hide" : "Show"}</span>
    </button>
  );
}

function RecoveryShell({ children, title, description }: {
  children: ReactNode;
  title: string;
  description: string;
}) {
  return (
    <div className="auth-shell recovery-shell">
      <header className="auth-nav">
        <Link className="lp-brand" to="/" aria-label="VoiceGuard home">
          <span className="lp-brand-mark" aria-hidden="true">
            <svg viewBox="0 0 40 40" fill="none">
              <path d="M5 21h5l4-10 7 19 5-15 4 9h5" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </span>
          <span className="lp-brand-copy"><strong>VOICE SECURITY</strong><small>RESEARCH-LED PROTECTION</small></span>
        </Link>
      </header>
      <main className="recovery-main">
        <section className="recovery-card">
          <p className="auth-aside-index">VOICEGUARD / ACCOUNT RECOVERY</p>
          <h1>{title}</h1>
          <p className="recovery-description">{description}</p>
          {children}
          <p className="auth-switch"><Link to="/login">Back to sign in</Link></p>
        </section>
      </main>
    </div>
  );
}

export function RecoveryRequestPage() {
  const location = useLocation();
  const initialEmail = (location.state as { email?: string } | null)?.email ?? "";
  const [email, setEmail] = useState(initialEmail);
  const [submitted, setSubmitted] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!emailPattern.test(email)) {
      setError("Enter a valid email address.");
      return;
    }
    setError(null);
    setIsSubmitting(true);
    try {
      await requestPasswordReset(email);
      setSubmitted(true);
    } catch (requestError) {
      setError(requestError instanceof ApiError ? requestError.message : "Password recovery is temporarily unavailable.");
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <RecoveryShell
      title="Recover your account."
      description="Enter your email and, if an account exists, we will send a secure reset link."
    >
      {submitted ? (
        <p className="recovery-success" role="status">Check your inbox for a reset link. The link expires in 15 minutes.</p>
      ) : (
        <form className="auth-form" onSubmit={handleSubmit} noValidate>
          <div className="auth-field">
            <label htmlFor="recovery-email">Email address</label>
            <input id="recovery-email" type="email" autoComplete="email" value={email} onChange={(event) => setEmail(event.target.value)} required disabled={isSubmitting} />
          </div>
          {error ? <p className="auth-error" role="alert">{error}</p> : null}
          <button className="lp-button lp-button-primary auth-submit" type="submit" disabled={isSubmitting}>
            {isSubmitting ? "Sending..." : "Send reset link"} <span className="lp-button-arrow" aria-hidden="true">→</span>
          </button>
        </form>
      )}
    </RecoveryShell>
  );
}

export function RecoveryResetPage() {
  const [params] = useSearchParams();
  const token = params.get("token") ?? "";
  const [password, setPassword] = useState("");
  const [confirmation, setConfirmation] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirmation, setShowConfirmation] = useState(false);
  const [status, setStatus] = useState<"form" | "success" | "error">(token ? "form" : "error");
  const [error, setError] = useState(token ? null : "This password reset link is invalid or has expired.");
  const [isSubmitting, setIsSubmitting] = useState(false);

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (password.length < 12 || password.length > 256) {
      setError("Use a password between 12 and 256 characters.");
      return;
    }
    if (password !== confirmation) {
      setError("Passwords do not match.");
      return;
    }
    setError(null);
    setIsSubmitting(true);
    try {
      await confirmPasswordReset(token, password);
      setStatus("success");
    } catch (resetError) {
      setStatus("error");
      setError(resetError instanceof ApiError ? resetError.message : "This password reset link is invalid or has expired.");
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <RecoveryShell
      title={status === "success" ? "Password updated." : "Choose a new password."}
      description={status === "success" ? "Your existing sessions were revoked. Sign in again with your new password." : "Use 12 to 256 characters. This reset link can only be used once."}
    >
      {status === "success" ? (
        <Link className="lp-button lp-button-primary auth-submit recovery-action" to="/login">Continue to sign in <span className="lp-button-arrow" aria-hidden="true">→</span></Link>
      ) : status === "error" && !token ? (
        <p className="auth-error" role="alert">{error}</p>
      ) : (
        <form className="auth-form" onSubmit={handleSubmit} noValidate>
          <div className="auth-field">
            <label htmlFor="reset-password">New password</label>
            <div className="auth-password-wrap">
              <input id="reset-password" type={showPassword ? "text" : "password"} autoComplete="new-password" value={password} onChange={(event) => setPassword(event.target.value)} minLength={12} maxLength={256} required disabled={isSubmitting} />
              <PasswordToggle visible={showPassword} onClick={() => setShowPassword((value) => !value)} disabled={isSubmitting} />
            </div>
          </div>
          <div className="auth-field">
            <label htmlFor="reset-confirmation">Confirm new password</label>
            <div className="auth-password-wrap">
              <input id="reset-confirmation" type={showConfirmation ? "text" : "password"} autoComplete="new-password" value={confirmation} onChange={(event) => setConfirmation(event.target.value)} required disabled={isSubmitting} />
              <PasswordToggle visible={showConfirmation} onClick={() => setShowConfirmation((value) => !value)} disabled={isSubmitting} />
            </div>
          </div>
          {error ? <p className="auth-error" role="alert">{error}</p> : null}
          <button className="lp-button lp-button-primary auth-submit" type="submit" disabled={isSubmitting}>
            {isSubmitting ? "Updating..." : "Update password"} <span className="lp-button-arrow" aria-hidden="true">→</span>
          </button>
        </form>
      )}
    </RecoveryShell>
  );
}
