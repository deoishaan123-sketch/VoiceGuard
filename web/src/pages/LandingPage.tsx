import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { ProfileExperience } from "./ProfilePage";

type Theme = "light" | "dark";

function getInitialTheme(): Theme {
  const stored = localStorage.getItem("voxguard-theme");
  if (stored === "light" || stored === "dark") return stored;

  return window.matchMedia("(prefers-color-scheme: light)").matches
    ? "light"
    : "dark";
}

const waveformBars = [
  18, 28, 42, 26, 54, 72, 43, 31, 64, 88, 57, 37,
  22, 48, 76, 61, 32, 51, 83, 46, 24, 39, 67, 92,
  58, 34, 48, 72, 41, 25, 54, 79, 47, 30, 18, 38,
];

export function LandingPage() {
  const [theme, setTheme] = useState<Theme>(getInitialTheme);
  const shellRef = useRef<HTMLDivElement>(null);

  useLayoutEffect(() => {
    const shell = shellRef.current;
    if (!shell || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    const revealTargets = Array.from(shell.querySelectorAll<HTMLElement>("[data-lp-reveal]"));
    if (!revealTargets.length || !("IntersectionObserver" in window)) return;

    revealTargets.forEach((target) => target.classList.add("is-reveal-ready"));
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          entry.target.classList.add("is-revealed");
          observer.unobserve(entry.target);
        });
      },
      { threshold: 0.12, rootMargin: "0px 0px -5%" },
    );

    revealTargets.forEach((target) => observer.observe(target));
    return () => {
      observer.disconnect();
      revealTargets.forEach((target) => target.classList.remove("is-reveal-ready", "is-revealed"));
    };
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("voxguard-theme", theme);
  }, [theme]);

  const toggleTheme = () => {
    setTheme((current) => (current === "dark" ? "light" : "dark"));
  };


  return (
    <div className="lp-shell" ref={shellRef}>
      <header className="lp-nav">
        <Link className="lp-brand" to="/" aria-label="Voice Security home">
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
            <small>RESEARCH-LED PROTECTION</small>
          </span>
        </Link>

        <nav className="lp-nav-links" aria-label="Main navigation">
          <a href="#how-it-works">How it works</a>
          <a href="#our-approach">Our approach</a>
          <Link className="lp-auth-link" to="/login">Sign in</Link>
          <Link className="lp-auth-cta" to="/register">Create account</Link>
          <button
            className="lp-theme-toggle"
            onClick={toggleTheme}
            type="button"
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
            title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
          >
            <span aria-hidden="true">{theme === "dark" ? "☼" : "☾"}</span>
          </button>
          <Link className="lp-nav-cta" to="/app?section=protect">
            Check a voice <span aria-hidden="true">↗</span>
          </Link>
        </nav>
      </header>

      <main>
        <section className="lp-hero">
          <div className="lp-hero-copy">
            <div className="lp-eyebrow">
              <span className="lp-eyebrow-dot" />
              A clearer way to check a voice
            </div>

            <h1>
              Check before
              <span>you act.</span>
            </h1>

            <p className="lp-hero-description">
              A familiar voice isn't proof. Check a sample for suspicious
              signals and get a clearer next step.
            </p>

            <div className="lp-hero-actions">
              <Link className="lp-button lp-button-primary" to="/app?section=protect">
                Check a voice
                <span className="lp-button-arrow" aria-hidden="true">→</span>
              </Link>
              <a className="lp-button lp-button-secondary" href="#how-it-works">
                See how it works
              </a>
              <Link className="lp-button lp-button-secondary lp-mobile-auth-link" to="/register">
                Create account
              </Link>
            </div>

            <div className="lp-hero-note">
              <span aria-hidden="true">✳</span>
              Evidence-led analysis. Honest about uncertainty.
            </div>
          </div>

          {/* Forensic evidence demonstration panel */}
          <div className="lp-evidence-demo" aria-label="Illustrative voice analysis preview">
            {/* Signal panel */}
            <div className="lp-signal-panel">
              <div className="lp-signal-top">
                <div>
                  <span className="lp-mini-label">SIGNAL VIEW</span>
                  <strong>Voice sample</strong>
                </div>
                <span className="lp-visual-index">01 / 03</span>
              </div>

              <div className="lp-waveform" aria-hidden="true">
                {waveformBars.map((height, index) => (
                  <i
                    key={index}
                    style={{ height: `${height}%` }}
                    className={index % 7 === 0 ? "is-highlighted" : ""}
                  />
                ))}
              </div>

              <div className="lp-signal-bottom">
                <span><i /> Sample signal</span>
                <span>Illustrative preview</span>
              </div>
            </div>

            {/* Evidence result card */}
            <div className="lp-evidence-card">
              <div className="lp-evidence-top">
                <span className="lp-mini-label">EXAMPLE RESULT</span>
                <span className="lp-review-tag">Review</span>
              </div>

              <h2>More evidence needed</h2>
              <p>
                One signal may deserve another check. A single score cannot
                establish identity or prove fraud.
              </p>

              <div className="lp-evidence-list">
                <div>
                  <span className="lp-evidence-symbol lp-evidence-blue">01</span>
                  <span>Voice authenticity</span>
                  <span className="lp-evidence-muted">Check</span>
                </div>
                <div>
                  <span className="lp-evidence-symbol lp-evidence-amber">02</span>
                  <span>Replay evidence</span>
                  <span className="lp-evidence-muted">Review</span>
                </div>
                <div>
                  <span className="lp-evidence-symbol lp-evidence-violet">03</span>
                  <span>Speaker identity</span>
                  <span className="lp-evidence-muted">Optional</span>
                </div>
              </div>

              <div className="lp-example-disclaimer">
                Illustrative interface — not a live analysis result.
              </div>
            </div>
          </div>
        </section>

        <section className="lp-principle-strip" id="our-approach" data-lp-reveal>
          <div>
            <span className="lp-strip-mark">01</span>
            <div>
              <strong>Signals, not assumptions.</strong>
              <p>Examine evidence instead of guessing from appearances.</p>
            </div>
          </div>
          <div>
            <span className="lp-strip-mark">02</span>
            <div>
              <strong>Uncertainty is an answer.</strong>
              <p>When evidence is insufficient, say so clearly.</p>
            </div>
          </div>
          <div>
            <span className="lp-strip-mark">03</span>
            <div>
              <strong>Clarity over complexity.</strong>
              <p>Explain the result and the recommended next step.</p>
            </div>
          </div>
        </section>

        <section className="lp-how" id="how-it-works" data-lp-reveal>
          <div className="lp-how-heading">
            <span className="lp-eyebrow">A simple process</span>
            <h2>
              From voice
              <span> to evidence.</span>
            </h2>
            <p>
              Three perspectives help build a more useful picture. Each check
              contributes different evidence and may not always be available.
            </p>
          </div>

          <div className="lp-steps">
            <article className="lp-step" data-lp-reveal>
              <div className="lp-step-top">
                <span>01</span>
                <svg viewBox="0 0 48 48" fill="none" aria-hidden="true">
                  <path d="M5 24h6l5-12 8 25 7-20 5 12h7" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
                </svg>
              </div>
              <h3>Check the voice</h3>
              <p>
                Look for signals associated with synthetic or manipulated
                speech.
              </p>
            </article>

            <article className="lp-step" data-lp-reveal>
              <div className="lp-step-top">
                <span>02</span>
                <svg viewBox="0 0 48 48" fill="none" aria-hidden="true">
                  <circle cx="24" cy="16" r="7" stroke="currentColor" strokeWidth="2"/>
                  <path d="M10 39c1-8 6-12 14-12s13 4 14 12" stroke="currentColor" strokeWidth="2" strokeLinecap="round"/>
                  <path d="M7 8v7m0 0-3-3m3 3 3-3M41 8v7m0 0-3-3m3 3 3-3" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
                </svg>
              </div>
              <h3>Check identity</h3>
              <p>
                When a voice profile exists, compare the sample with the
                enrolled speaker.
              </p>
            </article>

            <article className="lp-step" data-lp-reveal>
              <div className="lp-step-top">
                <span>03</span>
                <svg viewBox="0 0 48 48" fill="none" aria-hidden="true">
                  <rect x="8" y="9" width="32" height="30" rx="7" stroke="currentColor" strokeWidth="2"/>
                  <path d="M15 24h6l4-7 5 14 4-7h1" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
                </svg>
              </div>
              <h3>Check for replay</h3>
              <p>
                Examine available evidence for audio that may have been
                physically played back and recorded.
              </p>
            </article>
          </div>

          <div className="lp-next-step" data-lp-reveal>
            <div className="lp-next-icon" aria-hidden="true">↘</div>
            <div>
              <span className="lp-mini-label">THE RESULT</span>
              <h3>Understand what to do next.</h3>
              <p>
                See the available evidence, its limitations, and whether
                another verification step is recommended.
              </p>
            </div>
            <Link className="lp-button lp-button-primary" to="/app?section=protect">
              Try a voice check <span className="lp-button-arrow" aria-hidden="true">→</span>
            </Link>
          </div>
        </section>

        <section className="lp-closing" data-lp-reveal>
          <div className="lp-closing-decoration" aria-hidden="true">
            <span /><span /><span /><span /><span /><span /><span />
          </div>
          <div>
            <span className="lp-eyebrow">Make a more informed decision</span>
            <h2>Start with a voice.<br /><span>Leave with clarity.</span></h2>
            <p>
              Explore the current voice-analysis experience and see what the
              available evidence can—and cannot—tell you.
            </p>
          </div>
          <Link className="lp-button lp-button-primary" to="/app?section=protect">
            Check a voice <span className="lp-button-arrow" aria-hidden="true">→</span>
          </Link>
        </section>
      </main>

      <section id="profile" className="lp-profile-section">
        <ProfileExperience />
      </section>

      <footer className="lp-footer">
        <Link className="lp-footer-brand" to="/">VOICEGUARD</Link>
        <span>Built around evidence. Designed for clarity.</span>
        <a href="#our-approach">Our approach ↑</a>
      </footer>
    </div>
  );
}
