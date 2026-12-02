import { useCallback, useEffect, useState } from "react";
import {
  isRouteErrorResponse,
  Links,
  Meta,
  Outlet,
  Scripts,
  ScrollRestoration,
} from "react-router";

import type { Route } from "./+types/root";
import {
  getCurrentUser,
  signIn as signInClient,
  signOut as signOutClient,
  signUp as signUpClient,
} from "../lib/auth.client";
import type { AuthResult, LoginCredentials, SignupCredentials } from "../lib/auth.validation";
import "./app.css";

export const links: Route.LinksFunction = () => [
  { rel: "preconnect", href: "https://fonts.googleapis.com" },
  {
    rel: "preconnect",
    href: "https://fonts.gstatic.com",
    crossOrigin: "anonymous",
  },
  {
    rel: "stylesheet",
    href: "https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:ital,opsz,wght@0,14..32,100..900;1,14..32,100..900&display=swap",
  },
];

export function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <head>
        <meta charSet="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <Meta />
        <Links />
      </head>
      <body>
        {children}
        <ScrollRestoration />
        <Scripts />
      </body>
    </html>
  );
}

const SIGNED_OUT_STATE: AuthState = {
  isSignedIn: false,
  userName: null,
  userId: null,
  email: null,
};

export default function App() {
  const [auth, setAuth] = useState<AuthState>(SIGNED_OUT_STATE);
  const [authReady, setAuthReady] = useState(false);

  // Session data lives in the browser, so hydrate it after the SSR pass.
  useEffect(() => {
    setAuth(getCurrentUser() ?? SIGNED_OUT_STATE);
    setAuthReady(true);
  }, []);

  const refreshAuth = useCallback(async () => {
    const user = getCurrentUser();
    setAuth(user ?? SIGNED_OUT_STATE);
    setAuthReady(true);
    return Boolean(user);
  }, []);

  const signIn = useCallback(
    async (credentials: LoginCredentials, remember = true): Promise<AuthResult> => {
      const result = await signInClient(credentials, remember);
      if (result.ok && result.user) setAuth(result.user);
      return result;
    },
    [],
  );

  const signUp = useCallback(
    async (credentials: SignupCredentials, remember = true): Promise<AuthResult> => {
      const result = await signUpClient(credentials, remember);
      if (result.ok && result.user) setAuth(result.user);
      return result;
    },
    [],
  );

  const signOut = useCallback(async () => {
    signOutClient();
    setAuth(SIGNED_OUT_STATE);
    return true;
  }, []);

  return (
      <main className="min-h-screen bg-background text-foreground relative z-10">
        <Outlet
          context={{
            ...auth,
            authReady,
            refreshAuth,
            signIn,
            signUp,
            signOut,
          }}
        />
      </main>
  )
}

export function ErrorBoundary({ error }: Route.ErrorBoundaryProps) {
  let message = "Oops!";
  let details = "An unexpected error occurred.";
  let stack: string | undefined;

  if (isRouteErrorResponse(error)) {
    message = error.status === 404 ? "404" : "Error";
    details =
      error.status === 404
        ? "The requested page could not be found."
        : error.statusText || details;
  } else if (import.meta.env.DEV && error && error instanceof Error) {
    details = error.message;
    stack = error.stack;
  }

  return (
    <main className="pt-16 p-4 container mx-auto">
      <h1>{message}</h1>
      <p>{details}</p>
      {stack && (
        <pre className="w-full p-4 overflow-x-auto">
          <code>{stack}</code>
        </pre>
      )}
    </main>
  );
}