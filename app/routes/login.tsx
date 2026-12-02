import { useEffect, useRef, useState, type FormEvent } from "react";
import { Link, useNavigate, useOutletContext, useSearchParams } from "react-router";
import { AlertCircle, ArrowRight, Loader2, Mail } from "lucide-react";

import AuthLayout from "../../components/auth/AuthLayout";
import { PasswordField, TextField } from "../../components/auth/AuthFields";
import Button from "../../components/ui/Button";
import {
  getSafeRedirect,
  validateLogin,
  type AuthField,
  type AuthFieldErrors,
} from "../../lib/auth.validation";

export function meta() {
  return [
    { title: "Sign in | Homeify" },
    { name: "description", content: "Sign in to your Homeify workspace." },
  ];
}

const FIELD_ORDER: AuthField[] = ["email", "password"];

export default function Login() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const redirectTo = getSafeRedirect(searchParams.get("redirectTo"));
  const { isSignedIn, authReady, signIn } = useOutletContext<AuthContext>();

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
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

    const nextErrors = validateLogin({ email, password });
    setErrors(nextErrors);
    setFormError("");

    if (Object.keys(nextErrors).length > 0) {
      focusFirstError(nextErrors);
      return;
    }

    setIsSubmitting(true);
    try {
      const result = await signIn({ email, password }, remember);
      if (!result.ok) {
        setFormError(result.error ?? "We couldn't sign you in. Please try again.");
        if (result.fieldErrors) {
          setErrors(result.fieldErrors);
          focusFirstError(result.fieldErrors);
        }
        return;
      }
      navigate(redirectTo, { replace: true });
    } catch (error) {
      console.error("Sign in failed:", error);
      setFormError("Something went wrong while signing in. Please try again.");
    } finally {
      setIsSubmitting(false);
    }
  };

  const signupHref =
    redirectTo === "/"
      ? "/signup"
      : `/signup?redirectTo=${encodeURIComponent(redirectTo)}`;

  if (authReady && isSignedIn) {
    return (
      <AuthLayout mode="login">
        <div className="auth-redirect">
          <Loader2 className="spin" size={20} aria-hidden="true" />
          <p>You're already signed in. Taking you to your workspace…</p>
          <Link to="/">Go to workspace</Link>
        </div>
      </AuthLayout>
    );
  }

  return (
    <AuthLayout mode="login">
      <form className="auth-form" onSubmit={handleSubmit} noValidate>
        {formError ? (
          <div className="auth-alert" role="alert">
            <AlertCircle size={17} aria-hidden="true" />
            <p>{formError}</p>
          </div>
        ) : null}

        <TextField
          id="login-email"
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

        <PasswordField
          id="login-password"
          label="Password"
          value={password}
          onChange={(event) => {
            setPassword(event.target.value);
            clearFieldError("password");
          }}
          error={errors.password}
          inputRef={(element) => {
            fieldRefs.current.password = element;
          }}
          disabled={isSubmitting}
        />

        <label className="auth-checkbox" htmlFor="login-remember">
          <input
            id="login-remember"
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
              Signing in…
            </>
          ) : (
            <>
              Sign in
              <ArrowRight size={17} aria-hidden="true" />
            </>
          )}
        </Button>
      </form>

      <p className="auth-switch">
        New to Homeify? <Link to={signupHref}>Create an account</Link>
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
