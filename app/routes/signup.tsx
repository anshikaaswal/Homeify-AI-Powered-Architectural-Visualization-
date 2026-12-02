import { useEffect, useRef, useState, type FormEvent } from "react";
import { Link, useNavigate, useOutletContext, useSearchParams } from "react-router";
import { AlertCircle, ArrowRight, Check, Loader2, Mail, UserRound } from "lucide-react";

import AuthLayout from "../../components/auth/AuthLayout";
import { PasswordField, TextField } from "../../components/auth/AuthFields";
import Button from "../../components/ui/Button";
import {
  getPasswordStrength,
  getSafeRedirect,
  validateSignup,
  type AuthField,
  type AuthFieldErrors,
} from "../../lib/auth.validation";

export function meta() {
  return [
    { title: "Create an account | Homeify" },
    { name: "description", content: "Create a Homeify account and start designing." },
  ];
}

const FIELD_ORDER: AuthField[] = ["name", "email", "password", "confirmPassword"];

export default function Signup() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const redirectTo = getSafeRedirect(searchParams.get("redirectTo"));
  const { isSignedIn, authReady, signUp } = useOutletContext<AuthContext>();

  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [remember, setRemember] = useState(true);
  const [errors, setErrors] = useState<AuthFieldErrors>({});
  const [formError, setFormError] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const fieldRefs = useRef<Partial<Record<AuthField, HTMLInputElement | null>>>({});

  useEffect(() => {
    if (authReady && isSignedIn) {
      navigate(redirectTo, { replace: true });
    }
  }, [authReady, isSignedIn, navigate, redirectTo]);

  const strength = getPasswordStrength(password);

  const focusFirstError = (nextErrors: AuthFieldErrors) => {
    const field = FIELD_ORDER.find((item) => nextErrors[item]);
    if (field) fieldRefs.current[field]?.focus();
  };

  const clearFieldError = (field: AuthField) => {
    setErrors((current) => ({ ...current, [field]: undefined }));
    setFormError("");
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (isSubmitting) return;

    const nextErrors = validateSignup({ name, email, password, confirmPassword });
    setErrors(nextErrors);
    setFormError("");

    if (Object.keys(nextErrors).length > 0) {
      focusFirstError(nextErrors);
      return;
    }

    setIsSubmitting(true);
    try {
      const result = await signUp({ name, email, password, confirmPassword }, remember);
      if (!result.ok) {
        setFormError(result.error ?? "We couldn't create your account. Please try again.");
        if (result.fieldErrors) {
          setErrors(result.fieldErrors);
          focusFirstError(result.fieldErrors);
        }
        return;
      }
      navigate(redirectTo, { replace: true });
    } catch (error) {
      console.error("Sign up failed:", error);
      setFormError("Something went wrong while creating your account. Please try again.");
    } finally {
      setIsSubmitting(false);
    }
  };

  const loginHref =
    redirectTo === "/" ? "/login" : `/login?redirectTo=${encodeURIComponent(redirectTo)}`;

  if (authReady && isSignedIn) {
    return (
      <AuthLayout mode="signup">
        <div className="auth-redirect">
          <Loader2 className="spin" size={20} aria-hidden="true" />
          <p>You're already signed in. Taking you to your workspace…</p>
          <Link to="/">Go to workspace</Link>
        </div>
      </AuthLayout>
    );
  }

  return (
    <AuthLayout mode="signup">
      <form className="auth-form" onSubmit={handleSubmit} noValidate>
        {formError ? (
          <div className="auth-alert" role="alert">
            <AlertCircle size={17} aria-hidden="true" />
            <p>{formError}</p>
          </div>
        ) : null}

        <TextField
          id="signup-name"
          label="Full name"
          autoComplete="name"
          placeholder="Alex Morgan"
          icon={<UserRound size={17} aria-hidden="true" />}
          value={name}
          onChange={(event) => {
            setName(event.target.value);
            clearFieldError("name");
          }}
          error={errors.name}
          inputRef={(element) => {
            fieldRefs.current.name = element;
          }}
          disabled={isSubmitting}
        />

        <TextField
          id="signup-email"
          label="Email address"
          type="email"
          inputMode="email"
          autoComplete="email"
          placeholder="you@example.com"
          icon={<Mail size={17} aria-hidden="true" />}
          value={email}
          onChange={(event) => {
            setEmail(event.target.value);
            clearFieldError("email");
          }}
          error={errors.email}
          inputRef={(element) => {
            fieldRefs.current.email = element;
          }}
          disabled={isSubmitting}
        />

        <div className="field-group">
          <PasswordField
            id="signup-password"
            label="Password"
            autoComplete="new-password"
            placeholder="At least 8 characters"
            value={password}
            onChange={(event) => {
              setPassword(event.target.value);
              clearFieldError("password");
              setErrors((current) => ({ ...current, confirmPassword: undefined }));
            }}
            error={errors.password}
            inputRef={(element) => {
              fieldRefs.current.password = element;
            }}
            disabled={isSubmitting}
          />

          {password.length > 0 ? (
            <div className="password-strength" aria-live="polite">
              <div className="strength-track">
                <span
                  className={`strength-fill strength--${strength.score}`}
                  style={{ width: `${(strength.score / 3) * 100}%` }}
                />
              </div>
              <div className="strength-meta">
                <span>Password strength</span>
                <strong>{strength.label}</strong>
              </div>
              <ul className="strength-checks">
                {strength.checks.map((check) => (
                  <li key={check.label} className={check.valid ? "is-valid" : ""}>
                    <Check size={12} strokeWidth={3} aria-hidden="true" />
                    {check.label}
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </div>

        <PasswordField
          id="signup-confirm-password"
          label="Confirm password"
          autoComplete="new-password"
          placeholder="Re-enter your password"
          value={confirmPassword}
          onChange={(event) => {
            setConfirmPassword(event.target.value);
            clearFieldError("confirmPassword");
          }}
          error={errors.confirmPassword}
          inputRef={(element) => {
            fieldRefs.current.confirmPassword = element;
          }}
          disabled={isSubmitting}
        />

        <label className="auth-checkbox" htmlFor="signup-remember">
          <input
            id="signup-remember"
            type="checkbox"
            checked={remember}
            onChange={(event) => setRemember(event.target.checked)}
            disabled={isSubmitting}
          />
          <span>Keep me signed in on this device</span>
        </label>

        <Button
          type="submit"
          variant="primary"
          size="lg"
          fullWidth
          className="auth-submit"
          disabled={isSubmitting}
        >
          {isSubmitting ? (
            <>
              <Loader2 className="spin" size={18} aria-hidden="true" />
              Creating account…
            </>
          ) : (
            <>
              Create account
              <ArrowRight size={17} aria-hidden="true" />
            </>
          )}
        </Button>
      </form>

      <p className="auth-switch">
        Already have an account? <Link to={loginHref}>Sign in</Link>
      </p>

      <div className="auth-divider">
        <span>or</span>
      </div>

      <Link to="/" className="auth-guest">
        Continue as guest
      </Link>
    </AuthLayout>
  );
}
