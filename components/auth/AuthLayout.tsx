import type { ReactNode } from "react";
import { Link } from "react-router";
import { ArrowLeft, Box, Check, Sparkles } from "lucide-react";

type AuthLayoutProps = {
  mode: "login" | "signup";
  children: ReactNode;
};

const highlights = [
  "Upload a floor plan and explore it in 3D",
  "Save projects to your browser workspace",
  "Share your designs with a single link",
];

export default function AuthLayout({ mode, children }: AuthLayoutProps) {
  const isLogin = mode === "login";

  return (
    <div className="auth-page">
      <header className="auth-topbar">
        <Link to="/" className="auth-brand" aria-label="Homeify home">
          <span className="auth-brand-icon">
            <Box size={19} aria-hidden="true" />
          </span>
          <span className="auth-brand-name">Homeify</span>
        </Link>
        <Link to="/" className="auth-back">
          <ArrowLeft size={15} aria-hidden="true" />
          Back to home
        </Link>
      </header>

      <div className="auth-shell">
        <aside className="auth-showcase" aria-hidden="true">
          <div className="showcase-grid" />
          <div className="showcase-glow" />

          <div className="showcase-copy">
            <span className="showcase-eyebrow">Design · Visualize · Validate</span>
            <h2>
              A better way to see <em>what could be.</em>
            </h2>
            <p>
              Turn a simple floor plan into a space you can walk through — and make
              confident design decisions before the first wall goes up.
            </p>
            <ul className="showcase-list">
              {highlights.map((highlight) => (
                <li key={highlight}>
                  <span className="showcase-check">
                    <Check size={13} strokeWidth={3} />
                  </span>
                  {highlight}
                </li>
              ))}
            </ul>
          </div>

          <div className="showcase-card">
            <div className="showcase-card-head">
              <span className="showcase-dots">
                <i />
                <i />
                <i />
              </span>
              <span>studio.homeify</span>
            </div>
            <div className="showcase-plan">
              <div className="plan-room plan-room--a" />
              <div className="plan-room plan-room--b" />
              <div className="plan-room plan-room--c" />
              <div className="plan-room plan-room--d" />
              <span className="plan-marker plan-marker--one" />
              <span className="plan-marker plan-marker--two" />
            </div>
            <div className="showcase-card-foot">
              <span className="showcase-live">
                <i /> Live preview
              </span>
              <span>Residence 204</span>
            </div>
          </div>
        </aside>

        <main className="auth-panel">
          <div className="auth-card">
            <div className="auth-card-head">
              <span className="auth-badge">
                <Sparkles size={18} aria-hidden="true" />
              </span>
              <p className="auth-eyebrow">
                {isLogin ? "Welcome back" : "Start creating"}
              </p>
              <h1>{isLogin ? "Sign in to Homeify" : "Create your account"}</h1>
              <p className="auth-intro">
                {isLogin
                  ? "Pick up right where you left off. Your projects are waiting."
                  : "Set up your workspace in under a minute. No credit card needed."}
              </p>
            </div>

            {children}
          </div>

          <p className="auth-note">
            Accounts and projects are stored in this browser only.
          </p>
        </main>
      </div>
    </div>
  );
}
