import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { getCurrentAccount, type Account } from "../api/client";

type AuthStatus = "loading" | "authenticated" | "unauthenticated";

type AuthContextValue = {
  account: Account | null;
  status: AuthStatus;
  refresh: () => Promise<Account | null>;
  setAccount: (account: Account | null) => void;
};

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [account, setAccount] = useState<Account | null>(null);
  const [status, setStatus] = useState<AuthStatus>("loading");
  const authRequestVersion = useRef(0);

  const updateAccount = useCallback((nextAccount: Account | null) => {
    setAccount(nextAccount);
    setStatus(nextAccount ? "authenticated" : "unauthenticated");
  }, []);

  const refresh = useCallback(async () => {
    const requestVersion = ++authRequestVersion.current;
    try {
      const currentAccount = await getCurrentAccount();
      if (requestVersion === authRequestVersion.current) updateAccount(currentAccount);
      return currentAccount;
    } catch {
      if (requestVersion === authRequestVersion.current) updateAccount(null);
      return null;
    }
  }, [updateAccount]);

  const setAccountFromAuthentication = useCallback((nextAccount: Account | null) => {
    authRequestVersion.current += 1;
    updateAccount(nextAccount);
  }, [updateAccount]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const value = useMemo(
    () => ({ account, status, refresh, setAccount: setAccountFromAuthentication }),
    [account, refresh, setAccountFromAuthentication, status],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const context = useContext(AuthContext);
  if (!context) throw new Error("useAuth must be used within AuthProvider");
  return context;
}
