import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { getUsage, type UsageResponse } from "../api/client";

type UsageContextValue = {
  usage: UsageResponse | null;
  error: string | null;
  refresh: () => Promise<void>;
};

const UsageContext = createContext<UsageContextValue | null>(null);

export function UsageProvider({ children }: { children: ReactNode }) {
  const [usage, setUsage] = useState<UsageResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setUsage(await getUsage());
      setError(null);
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Usage information is temporarily unavailable.");
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const value = useMemo(() => ({ usage, error, refresh }), [error, refresh, usage]);
  return <UsageContext.Provider value={value}>{children}</UsageContext.Provider>;
}

export function useUsage(): UsageContextValue {
  const context = useContext(UsageContext);
  if (!context) throw new Error("useUsage must be used within UsageProvider");
  return context;
}
