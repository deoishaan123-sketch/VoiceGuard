import { FormEvent, useEffect, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { ApiError, loginAccount, registerAccount } from "../api/client";
import { useAuth } from "../auth/AuthContext";

type Theme = "light" | "dark";
type AuthMode = "login" | "register";

function modePath(role: "user" | "admin", destination?: string): string {
  const expectedPrefix = role === "admin" ? "/admin" : "/app";
  return destination?.startsWith(expectedPrefix) ? destination : expectedPrefix;
}

function getInitialTheme(): Theme {
  const stored = localStorage.getItem("voxguard-theme");
  if (stored === "light" || stored === "dark") return stored;
  return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

export function AuthPage({ mode }: { mode: AuthMode }) {
  const navigate = useNavigate();
  const location = useLocation();
  const { account, status, setAccount } = useAuth();
  const isRegister = mode === "register";
  const [theme, setTheme] = useState<Theme>(getInitialTheme);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [touched, setTouched] = useState({ email: false, password: false });
  const [isSubmitting, setIsSubmitting] = useState(false);

  useEffect(() => {
    if (status === "authenticated" && account) navigate(modePath(account.role, (location.state as { from?: string } | null)?.from), { replace: true });
  }, [account, navigate, status]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("voxguard-theme", theme);
  }, [theme]);

  const toggleTheme = () => {
    setTheme((current) => (current === "dark" ? "light" : "dark"));
  };

  const emailError = touched.email && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)
    ? "Enter a valid email address."
    : null;
  const passwordError = touched.password && (
    password.length === 0
      ? "Enter your password."
      : isRegister && password.length < 12
        ? "Use at least 12 characters."
        : null
  );

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setTouched({ email: true, password: true });
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email) || password.length === 0 || (isRegister && password.length < 12)) {
      setError("Check the highlighted fields before continuing.");
      return;
    }
    setError(null);
    setIsSubmitting(true);

    try {
      const credentials = { email, password };
      const authenticatedAccount = isRegister
        ? await registerAccount(credentials)
        : await loginAccount(credentials);
      setAccount(authenticatedAccount);

      const destination = (location.state as { from?: string } | null)?.from;
      navigate(modePath(authenticatedAccount.role, destination), { replace: true });
    } catch (submissionError) {
      setError(
        submissionError instanceof ApiError
          ? submissionError.message
          : "Something went wrong. Please try again.",
      );
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className={`auth-shell ${isRegister ? "is-register" : "is-login"}`}>
      <header className="auth-nav">
        <Link className="lp-brand" to="/" aria-label="VoiceGuard home">
          <span className="lp-brand-mark" aria-hidden="true">
            <svg viewBox="0 0 40 40" fill="none">
              <path
                d="M5 21h5l4-10 7 19 5-15 4 9h5"
                stroke="currentColor"
                strokeWidth="2.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </span>
          <span className="lp-brand-copy">
            <strong>VOICEGUARD</strong>
            <small>VOICE SECURITY</small>
          </span>
        </Link>

        <div className="auth-nav-actions">
          <Link className="auth-home-link" to="/">Back to home</Link>
          <button
            className="lp-theme-toggle"
            onClick={toggleTheme}
            type="button"
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
            title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
          >
            <span aria-hidden="true">{theme === "dark" ? "☼" : "☾"}</span>
          </button>
        </div>
      </header>

      <main className="auth-main">
        <section className="auth-card" aria-label="VoiceGuard authentication">
          <div className="auth-panel auth-form-panel" aria-labelledby="auth-title">
          <div className="auth-panel-intro">
            <span className="lp-eyebrow">
              <span className="lp-eyebrow-dot" />
              {isRegister ? "A calm place to begin" : "Welcome back"}
            </span>
            <h1 id="auth-title">{isRegister ? "Create your account." : "Sign in to VoiceGuard."}</h1>
            <p>
              {isRegister
                ? "Keep your voice checks close and return to a clearer next step."
                : "Continue to the voice protection workspace."}
            </p>
          </div>

          <form className="auth-form" onSubmit={handleSubmit} noValidate>
            <div className="auth-field">
              <label htmlFor="auth-email">Email address</label>
              <input
                id="auth-email"
                name="email"
                type="email"
                autoComplete="email"
                value={email}
                onChange={(event) => {
                  setEmail(event.target.value);
                  if (error) setError(null);
                }}
                onBlur={() => setTouched((current) => ({ ...current, email: true }))}
                aria-invalid={Boolean(emailError)}
                aria-describedby={emailError ? "auth-email-error" : undefined}
                required
                disabled={isSubmitting}
              />
              {emailError ? <small className="auth-field-error" id="auth-email-error">{emailError}</small> : null}
            </div>

            <div className="auth-field">
              <div className="auth-label-row">
                <label htmlFor="auth-password">Password</label>
                {isRegister ? (
                  <span>12 to 256 characters</span>
                ) : (
                  <Link
                    className={`auth-recovery-quick-link ${email.trim() ? "is-visible" : ""}`}
                    to="/forgot-password"
                    state={{ email: email.trim() }}
                    tabIndex={email.trim() ? 0 : -1}
                    aria-hidden={!email.trim()}
                  >
                    Forgot password?
                  </Link>
                )}
              </div>
              <div className="auth-password-wrap">
                <input
                  id="auth-password"
                name="password"
                type={showPassword ? "text" : "password"}
                autoComplete={isRegister ? "new-password" : "current-password"}
                value={password}
                onChange={(event) => {
                  setPassword(event.target.value);
                  if (error) setError(null);
                }}
                onBlur={() => setTouched((current) => ({ ...current, password: true }))}
                minLength={isRegister ? 12 : undefined}
                maxLength={isRegister ? 256 : undefined}
                aria-invalid={Boolean(passwordError)}
                aria-describedby={passwordError ? "auth-password-error" : undefined}
                required
                disabled={isSubmitting}
                />
                <button
                  className="auth-password-toggle"
                  type="button"
                  onClick={() => setShowPassword((current) => !current)}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  aria-pressed={showPassword}
                  disabled={isSubmitting}
                >
                  <svg viewBox="0 0 24 24" aria-hidden="true">
                    {showPassword ? (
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
                </button>
              </div>
              {passwordError ? <small className="auth-field-error" id="auth-password-error">{passwordError}</small> : null}
            </div>

            {error ? (
              <p className="auth-error" role="alert">
                {error}
              </p>
            ) : null}

            <button className="lp-button lp-button-primary auth-submit" type="submit" disabled={isSubmitting}>
              {isSubmitting ? "Working..." : isRegister ? "Create account" : "Sign in"}
              <span className="lp-button-arrow" aria-hidden="true">→</span>
            </button>
          </form>

          <p className="auth-switch">
            {isRegister ? "Already have an account?" : "New to VoiceGuard?"}{" "}
            <Link to={isRegister ? "/login" : "/register"}>
              {isRegister ? "Sign in" : "Create an account"}
            </Link>
          </p>
          {!isRegister ? (
            <p className="auth-recovery-link">
              <Link to="/forgot-password">Forgot your password?</Link>
            </p>
          ) : null}
          </div>
          <div className="auth-switch-panel" aria-hidden="true">
            <span className="auth-aside-index">VOICEGUARD / {isRegister ? "01" : "02"}</span>
            <div className="auth-aside-signal">
              <span /><span /><span /><span /><span /><span /><span /><span /><span />
            </div>
            <h2>{isRegister ? "A clearer place to begin." : "Evidence before certainty."}</h2>
            <p>{isRegister ? "Create a private workspace for voice checks and calmer next steps." : "Start with a voice sample. Leave with a clearer view of what the evidence can tell you."}</p>
            <span className="auth-aside-note"><span aria-hidden="true">✳</span> Privacy-first workspace</span>
          </div>
        </section>
        <p className="auth-security-note">Session protected by VoiceGuard's existing secure cookie.</p>
      </main>
    </div>
  );
}
