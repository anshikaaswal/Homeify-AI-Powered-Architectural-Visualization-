export type LoginCredentials = {
  email: string;
  password: string;
};

export type SignupCredentials = {
  name: string;
  email: string;
  password: string;
  confirmPassword: string;
};

export type AuthField = keyof SignupCredentials;
export type AuthFieldErrors = Partial<Record<AuthField, string>>;

export type AuthResult = {
  ok: boolean;
  user?: AuthState;
  error?: string;
  fieldErrors?: AuthFieldErrors;
};

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

export const normalizeEmail = (value: string): string => value.trim().toLowerCase();

export const validateLogin = (values: LoginCredentials): AuthFieldErrors => {
  const errors: AuthFieldErrors = {};
  const email = normalizeEmail(values.email);

  if (!email) {
    errors.email = "Enter your email address.";
  } else if (!EMAIL_PATTERN.test(email)) {
    errors.email = "Enter a valid email address, like name@example.com.";
  }

  if (!values.password) {
    errors.password = "Enter your password.";
  }

  return errors;
};

export const validateSignup = (values: SignupCredentials): AuthFieldErrors => {
  const errors: AuthFieldErrors = {};
  const name = values.name.trim();
  const email = normalizeEmail(values.email);

  if (!name) {
    errors.name = "Enter your name.";
  } else if (name.length < 2) {
    errors.name = "Use at least 2 characters.";
  } else if (name.length > 50) {
    errors.name = "Keep your name under 50 characters.";
  }

  if (!email) {
    errors.email = "Enter your email address.";
  } else if (!EMAIL_PATTERN.test(email)) {
    errors.email = "Enter a valid email address, like name@example.com.";
  } else if (email.length > 254) {
    errors.email = "That email address is too long.";
  }

  if (!values.password) {
    errors.password = "Create a password.";
  } else if (
    values.password.length < 8 ||
    !/[A-Za-z]/.test(values.password) ||
    !/\d/.test(values.password)
  ) {
    errors.password = "Use at least 8 characters with a letter and a number.";
  }

  if (!values.confirmPassword) {
    errors.confirmPassword = "Confirm your password.";
  } else if (values.confirmPassword !== values.password) {
    errors.confirmPassword = "The passwords don't match.";
  }

  return errors;
};

export const getPasswordStrength = (password: string) => {
  const checks = [
    { label: "8+ characters", valid: password.length >= 8 },
    { label: "A letter", valid: /[A-Za-z]/.test(password) },
    { label: "A number", valid: /\d/.test(password) },
  ];
  const score = checks.filter((check) => check.valid).length;

  const labels = ["Too short", "Weak", "Fair", "Strong"] as const;

  return { checks, score, label: labels[score] };
};

/** Only allow relative paths so query strings cannot redirect off-site. */
export const getSafeRedirect = (value: string | null | undefined): string => {
  if (!value || !value.startsWith("/") || value.startsWith("//")) return "/";
  if (/[\r\n\\]/.test(value)) return "/";
  return value;
};
