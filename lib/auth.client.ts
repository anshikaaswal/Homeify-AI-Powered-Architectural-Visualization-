import {
  normalizeEmail,
  validateLogin,
  validateSignup,
  type AuthResult,
  type LoginCredentials,
  type SignupCredentials,
} from "./auth.validation";

const ACCOUNTS_KEY = "homeify.accounts.v1";
const SESSION_KEY = "homeify.session.v1";

type StoredAccount = {
  id: string;
  name: string;
  email: string;
  salt: string;
  passwordHash: string;
  createdAt: number;
};

type StoredSession = {
  userId: string;
  createdAt: number;
};

const isBrowser = () => typeof window !== "undefined";

const getStorage = (remember: boolean): Storage | null => {
  if (!isBrowser()) return null;
  try {
    return remember ? window.localStorage : window.sessionStorage;
  } catch {
    return null;
  }
};

const isStoredAccount = (value: unknown): value is StoredAccount => {
  if (typeof value !== "object" || value === null) return false;
  const account = value as Partial<StoredAccount>;
  return (
    typeof account.id === "string" &&
    typeof account.name === "string" &&
    typeof account.email === "string" &&
    typeof account.salt === "string" &&
    typeof account.passwordHash === "string" &&
    typeof account.createdAt === "number"
  );
};

const readAccounts = (): StoredAccount[] => {
  const storage = getStorage(true);
  if (!storage) return [];

  try {
    const parsed: unknown = JSON.parse(storage.getItem(ACCOUNTS_KEY) ?? "[]");
    return Array.isArray(parsed) ? parsed.filter(isStoredAccount) : [];
  } catch {
    return [];
  }
};

const writeAccounts = (accounts: StoredAccount[]): boolean => {
  const storage = getStorage(true);
  if (!storage) return false;

  try {
    storage.setItem(ACCOUNTS_KEY, JSON.stringify(accounts));
    return true;
  } catch {
    return false;
  }
};

const clearSession = () => {
  for (const remember of [true, false]) {
    try {
      getStorage(remember)?.removeItem(SESSION_KEY);
    } catch {
      // Ignore unavailable storage; the session cannot exist there anyway.
    }
  }
};

const saveSession = (userId: string, remember: boolean): boolean => {
  clearSession();
  try {
    const session: StoredSession = { userId, createdAt: Date.now() };
    getStorage(remember)?.setItem(SESSION_KEY, JSON.stringify(session));
    return true;
  } catch {
    return false;
  }
};

const readSession = (): StoredSession | null => {
  for (const remember of [true, false]) {
    try {
      const raw = getStorage(remember)?.getItem(SESSION_KEY);
      if (!raw) continue;
      const parsed: unknown = JSON.parse(raw);
      if (
        typeof parsed === "object" &&
        parsed !== null &&
        typeof (parsed as StoredSession).userId === "string"
      ) {
        return parsed as StoredSession;
      }
    } catch {
      // A malformed session is treated as signed out.
    }
  }
  return null;
};

const makeSalt = (): string => {
  if (typeof crypto !== "undefined") {
    if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
    if (typeof crypto.getRandomValues === "function") {
      const bytes = crypto.getRandomValues(new Uint8Array(16));
      return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
    }
  }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
};

/** Local-only fallback for browsers without the Secure Context Web Crypto API. */
const fallbackHash = (value: string): string => {
  let first = 0x811c9dc5;
  let second = 0x1000193;

  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index);
    first = Math.imul(first ^ code, 0x01000193) >>> 0;
    second = Math.imul(second + code + index, 0x85ebca6b) >>> 0;
  }

  return `${first.toString(16).padStart(8, "0")}${second.toString(16).padStart(8, "0")}`;
};

const hashPassword = async (password: string, salt: string): Promise<string> => {
  const value = `${salt}:${password}`;

  try {
    if (typeof crypto !== "undefined" && crypto.subtle) {
      const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
      return Array.from(new Uint8Array(digest), (byte) =>
        byte.toString(16).padStart(2, "0"),
      ).join("");
    }
  } catch {
    // Fall through to the deterministic local hash.
  }

  return fallbackHash(value);
};

const toAuthState = (account: StoredAccount): AuthState => ({
  isSignedIn: true,
  userName: account.name,
  userId: account.id,
  email: account.email,
});

const STORAGE_ERROR =
  "Browser storage is unavailable. Enable site storage or check your privacy settings, then try again.";

export const getCurrentUser = (): AuthState | null => {
  if (!isBrowser()) return null;

  const session = readSession();
  if (!session) return null;

  const account = readAccounts().find((item) => item.id === session.userId);
  if (!account) {
    clearSession();
    return null;
  }

  return toAuthState(account);
};

export const signUp = async (
  credentials: SignupCredentials,
  remember = true,
): Promise<AuthResult> => {
  const fieldErrors = validateSignup(credentials);
  if (Object.keys(fieldErrors).length > 0) {
    return {
      ok: false,
      error: "Please fix the highlighted fields and try again.",
      fieldErrors,
    };
  }

  const email = normalizeEmail(credentials.email);
  const accounts = readAccounts();

  if (accounts.some((account) => account.email === email)) {
    return {
      ok: false,
      error: "An account with this email already exists. Try signing in instead.",
      fieldErrors: { email: "This email is already registered." },
    };
  }

  const salt = makeSalt();
  const account: StoredAccount = {
    id: makeSalt(),
    name: credentials.name.trim(),
    email,
    salt,
    passwordHash: await hashPassword(credentials.password, salt),
    createdAt: Date.now(),
  };

  if (!writeAccounts([...accounts, account])) {
    return { ok: false, error: STORAGE_ERROR };
  }

  if (!saveSession(account.id, remember)) {
    return { ok: false, error: STORAGE_ERROR };
  }

  return { ok: true, user: toAuthState(account) };
};

export const signIn = async (
  credentials: LoginCredentials,
  remember = true,
): Promise<AuthResult> => {
  const fieldErrors = validateLogin(credentials);
  if (Object.keys(fieldErrors).length > 0) {
    return {
      ok: false,
      error: "Please fix the highlighted fields and try again.",
      fieldErrors,
    };
  }

  const email = normalizeEmail(credentials.email);
  const account = readAccounts().find((item) => item.email === email);

  if (!account) {
    return {
      ok: false,
      error: "We couldn't find an account for that email. Create one to get started.",
      fieldErrors: { email: "No account found for this email." },
    };
  }

  const passwordHash = await hashPassword(credentials.password, account.salt);
  if (passwordHash !== account.passwordHash) {
    return {
      ok: false,
      error: "That password doesn't match our records. Please try again.",
      fieldErrors: { password: "Incorrect password." },
    };
  }

  if (!saveSession(account.id, remember)) {
    return { ok: false, error: STORAGE_ERROR };
  }

  return { ok: true, user: toAuthState(account) };
};

export const signOut = (): boolean => {
  clearSession();
  return true;
};
