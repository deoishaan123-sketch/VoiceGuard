import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { DeferredProfileScene } from "../components/DeferredProfileScene";

type Theme = "light" | "dark";

const PUBLIC_CONTACT_URL = (import.meta.env.VITE_PUBLIC_CONTACT_URL ?? "").trim();

function getSafePublicContactUrl(): string {
  if (!PUBLIC_CONTACT_URL) return "";

  try {
    const url = new URL(PUBLIC_CONTACT_URL);

    if (
      url.protocol !== "https:" ||
      !url.hostname ||
      url.username ||
      url.password
    ) {
      return "";
    }

    return url.toString();
  } catch {
    return "";
  }
}

function getTheme(): Theme {
  const stored = localStorage.getItem("voxguard-theme");
  return stored === "light" || stored === "dark" ? stored : "dark";
}

const chapters = [
  {
    number: "01",
    eyebrow: "THE SIGNAL",
    title: "Building trust in a world of synthetic voices.",
    body: "I’m Ishaan Deo, a developer interested in the systems behind trustworthy voice experiences. VoiceGuard began with a simple question: how can a useful check help someone pause before a high-stakes decision?",
    tag: "Personal developer story",
  },
  {
    number: "02",
    eyebrow: "VOICEGUARD / THE JOURNEY",
    title: "From waveform to a clearer next step.",
    body: "The product connects audio intake, evidence-led analysis, and understandable guidance. The journey is deliberately transparent: inspect a sample, acknowledge uncertainty, and choose a safer route when the signal is not enough.",
    tag: "Sticky project journey",
  },
  {
    number: "03",
    eyebrow: "THE TECHNOLOGY UNIVERSE",
    title: "A small constellation of focused tools.",
    body: "React and TypeScript shape the interface, while the analysis service and model pipeline handle the work behind it. The experience is designed as a calm bridge between complex detection systems and everyday decisions.",
    tag: "React · TypeScript · Python",
  },
  {
    number: "04",
    eyebrow: "MY CONTRIBUTION",
    title: "Turning technical evidence into usable product decisions.",
    body: "My focus is the connective tissue: interaction design, frontend architecture, clear states, and the product language that makes uncertainty useful. Team-built systems are represented honestly; individual contributions are kept distinct.",
    tag: "Individual work + shared systems",
  },
  {
    number: "05",
    eyebrow: "BEYOND VOICEGUARD",
    title: "Still curious. Still collecting signals.",
    body: "Beyond this project, I’m exploring thoughtful interfaces, applied machine learning, and the space between a technical result and a human response. This is a living profile, so future work belongs here as it becomes real.",
    tag: "More chapters to come",
  },
];

export function ProfileExperience() {
  const contactUrl = getSafePublicContactUrl();

  return (
    <div className="profile-page profile-embedded">
        <section className="profile-intro">
          <div className="profile-intro-copy">
            <p className="profile-kicker">PROFILE / 2026</p>
            <h1 className="profile-title"><span className="profile-title-line">Ishaan</span><span className="profile-title-line">Deo</span></h1>
            <p className="profile-lede">Developer shaping calm, evidence-led experiences for a noisier digital world.</p>
            <a className="profile-scroll-cue" href="#journey"><span>Scroll to explore</span><i aria-hidden="true">↓</i></a>
          </div>
          <div className="profile-intro-orbit" aria-hidden="true"><div className="profile-orbit-dot" /><span>01 — INTRODUCTION</span></div>
        </section>

        <section className="profile-journey" id="journey">
          <DeferredProfileScene />
          <div className="profile-progress" aria-hidden="true"><span>THE JOURNEY</span><i /></div>
          {chapters.map((chapter) => (
            <article className={`profile-chapter ${chapter.number === "03" ? "profile-technology" : ""}`} key={chapter.number}>
              <div className="profile-chapter-card profile-reveal-card">
                <span className="profile-chapter-number">{chapter.number}</span>
                <p className="profile-kicker">{chapter.eyebrow}</p>
                <h2 className="profile-reveal-heading">{chapter.title}</h2>
                <p className="profile-chapter-body profile-reveal-copy">{chapter.body}</p>
                {chapter.number === "03" ? (
                  <div className="profile-technology-list" aria-label="Technology used in VoiceGuard">
                    {["React", "TypeScript", "Python"].map((technology) => <span key={technology}>{technology}</span>)}
                  </div>
                ) : <span className="profile-chapter-tag">{chapter.tag}</span>}
              </div>
            </article>
          ))}
        </section>

        {contactUrl && (
  <section className="profile-contact" id="contact">
    <p className="profile-kicker">CONTACT FINALE</p>

    <h2 className="profile-contact-heading">
      Let’s make the signal<br />
      <span>worth following.</span>
    </h2>

    <a
      className="profile-back-link profile-contact-copy"
      href={contactUrl}
      target="_blank"
      rel="noopener noreferrer"
    >
      Connect with me <span aria-hidden="true">↗</span>
    </a>

    <Link className="profile-back-link profile-contact-copy" to="/">
      Return to VoiceGuard <span aria-hidden="true">↗</span>
    </Link>
  </section>
)}
    </div>
  );
}

export function ProfilePage() {
  const [theme, setTheme] = useState<Theme>(getTheme);
    const contactUrl = getSafePublicContactUrl();

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("voxguard-theme", theme);
  }, [theme]);

  return (
    <div className="profile-page">
      <header className="profile-nav">
        <Link className="profile-brand" to="/" aria-label="Back to VoiceGuard home">
          <span className="profile-brand-mark">V</span>
          <span><strong>ISHAAN DEO</strong><small>DEVELOPER / VOICEGUARD</small></span>
        </Link>
        <nav aria-label="Profile navigation">
          <a href="#journey">Journey</a>
         {contactUrl && <a href="#contact">Contact</a>}
          <button type="button" className="profile-theme-toggle" onClick={() => setTheme((value) => value === "dark" ? "light" : "dark")} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}>
            {theme === "dark" ? "☼" : "☾"}
          </button>
          <Link className="profile-back-link" to="/app">Open workspace <span aria-hidden="true">↗</span></Link>
        </nav>
      </header>
      <main><ProfileExperience /></main>
    </div>
  );
}
