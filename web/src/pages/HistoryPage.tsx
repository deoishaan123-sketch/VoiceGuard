import { useCallback, useEffect, useState, type ReactNode } from "react";
import {
  ApiError,
  getAnalysisHistory,
  getAnalysisHistoryDetail,
  type AnalysisHistoryDetail,
  type AnalysisHistorySummary,
  type AnalysisResponse,
  type AnalysisStatus,
  type RiskLevel,
} from "../api/client";

const PAGE_SIZE = 20;

function formatDate(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

function formatNumber(value: number | null | undefined, digits = 3): string {
  return typeof value === "number" ? value.toFixed(digits) : "Unavailable";
}

function formatMilliseconds(value: number | null | undefined): string {
  return typeof value === "number" ? `${value.toFixed(value < 10 ? 2 : 0)} ms` : "Unavailable";
}

function formatLabel(value: string): string {
  return value.replaceAll("_", " ").toLowerCase().replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function outcome(summary: Pick<AnalysisHistorySummary, "status" | "risk_level">): {
  label: string;
  className: string;
} {
  if (summary.status === "MODEL_UNAVAILABLE") return { label: "Model unavailable", className: "is-inconclusive" };
  if (summary.status === "INSUFFICIENT_EVIDENCE" || summary.risk_level === "INSUFFICIENT_EVIDENCE") {
    return { label: "Insufficient evidence", className: "is-inconclusive" };
  }
  if (summary.risk_level === "HIGH") return { label: "High risk", className: "is-high" };
  if (summary.risk_level === "SUSPICIOUS") return { label: "Suspicious", className: "is-suspicious" };
  return { label: "Low risk", className: "is-low" };
}

function statusLabel(status: AnalysisStatus): string {
  return status === "SUFFICIENT_EVIDENCE" ? "Evidence available" : formatLabel(status);
}

function DetailField({ label, value }: { label: string; value: string | number | null | undefined }) {
  if (value === null || value === undefined || value === "") return null;
  return <div><dt>{label}</dt><dd>{value}</dd></div>;
}

function DetailList({ title, children }: { title: string; children: ReactNode }) {
  return <section className="vg-history-detail-card"><h2>{title}</h2><dl>{children}</dl></section>;
}

function HistoryDetailView({ detail, onBack }: { detail: AnalysisHistoryDetail; onBack: () => void }) {
  const response = detail.response;
  const classification = outcome(detail);
  const model = response.anti_spoof;
  const timings = Object.entries(response.latency_ms ?? {});
  const flags = response.quality?.flags ?? [];
  const totalLatency = response.processing_time_ms ?? response.latency_ms?.end_to_end;

  return (
    <div className="vg-page vg-history-page">
      <button type="button" className="vg-history-back" onClick={onBack}>
        <span aria-hidden="true">←</span> Back to history
      </button>
      <header className="vg-history-detail-hero">
        <div>
          <p className="vg-kicker">SAVED ANALYSIS</p>
          <h1>Analysis details</h1>
          <p>Saved {formatDate(detail.created_at)} · <code>{detail.analysis_id}</code></p>
        </div>
        <span className={`vg-history-risk-badge ${classification.className}`}>{classification.label}</span>
      </header>

      <section className="vg-history-summary-card">
        <div><span>Analysis status</span><strong>{statusLabel(response.status)}</strong></div>
        <div><span>Risk classification</span><strong>{classification.label}</strong></div>
        <div><span>Policy action</span><strong>{formatLabel(response.risk?.action ?? response.risk_action)}</strong></div>
        <div><span>Raw AASIST-L spoof score</span><strong>{formatNumber(detail.raw_spoof_score ?? response.antispoof_score, 6)}</strong></div>
        <p>Raw model output only — it is not a calibrated fraud probability.</p>
      </section>

      <div className="vg-history-detail-grid">
        <DetailList title="Audio quality">
          <DetailField label="Voiced duration" value={response.quality ? `${response.quality.voiced_duration_seconds.toFixed(2)} s` : null} />
          <DetailField label="Silence ratio" value={response.quality ? formatNumber(response.quality.silence_ratio, 3) : null} />
          <DetailField label="SNR proxy" value={response.quality?.snr_proxy_db == null ? null : `${response.quality.snr_proxy_db.toFixed(2)} dB`} />
          <DetailField label="Peak" value={response.quality ? formatNumber(response.quality.peak, 4) : null} />
          <DetailField label="Clipping ratio" value={response.quality ? formatNumber(response.quality.clipping_ratio, 4) : null} />
        </DetailList>

        <DetailList title="Policy and guidance">
          <DetailField label="Policy version" value={response.risk?.policy_version} />
          <DetailField label="Risk band" value={response.risk?.band ?? response.risk_band} />
          <DetailField label="Prevention decision" value={response.prevention_decision} />
          <DetailField label="Recommended action" value={response.recommended_action} />
        </DetailList>

        <DetailList title="Model evidence">
          <DetailField label="Model" value={model?.model_id ?? response.model_name} />
          <DetailField label="Version" value={model?.model_version ?? response.model_version} />
          <DetailField label="Model SHA-256" value={model?.model_sha256} />
          <DetailField label="Execution device" value={model?.execution_device ?? response.inference_device} />
          <DetailField label="Inference precision" value={model?.inference_precision} />
          <DetailField label="Windows analysed" value={model?.windows_analysed} />
        </DetailList>

        <DetailList title="Processing timings">
          <DetailField label="Total latency" value={formatMilliseconds(totalLatency)} />
          {timings.map(([stage, value]) => <DetailField key={stage} label={formatLabel(stage)} value={formatMilliseconds(value)} />)}
        </DetailList>
      </div>

      <section className="vg-history-detail-card vg-history-vad-card">
        <div className="vg-history-card-heading"><div><p className="vg-eyebrow">VOICE ACTIVITY</p><h2>VAD segments</h2></div><span>{response.vad_segments?.length ?? 0} detected</span></div>
        {response.vad_model ? <p className="vg-history-vad-model">{response.vad_model.model_id} · {response.vad_model.model_version} · {response.vad_model.execution_device}</p> : null}
        {response.vad_segments?.length ? (
          <div className="vg-history-segments" aria-label="Voice activity segments">
            {response.vad_segments.map((segment, index) => (
              <div key={`${segment.start_seconds}-${segment.end_seconds}-${index}`}>
                <strong>Segment {index + 1}</strong>
                <span>{segment.start_seconds.toFixed(2)}–{segment.end_seconds.toFixed(2)} s</span>
                {segment.confidence != null ? <small>Confidence {formatNumber(segment.confidence, 3)}</small> : null}
              </div>
            ))}
          </div>
        ) : <p className="vg-history-muted">No VAD segment information was stored for this analysis.</p>}
      </section>

      {(flags.length > 0 || response.reasons?.length > 0 || response.warnings?.length > 0) ? (
        <section className="vg-history-detail-card vg-history-notes">
          <h2>Quality flags and reasons</h2>
          {flags.length > 0 ? <><h3>Quality flags</h3><ul>{flags.map((flag) => <li key={flag}>{formatLabel(flag)}</li>)}</ul></> : null}
          {response.reasons?.length > 0 ? <><h3>Reasons</h3><ul>{response.reasons.map((reason) => <li key={reason}>{reason}</li>)}</ul></> : null}
          {response.warnings?.length > 0 ? <><h3>Warnings</h3><ul>{response.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul></> : null}
        </section>
      ) : null}
    </div>
  );
}

export function HistoryPage({ standardMode = false }: { standardMode?: boolean }) {
  const [page, setPage] = useState(1);
  const [history, setHistory] = useState<{ items: AnalysisHistorySummary[]; total: number; page: number; page_size: number } | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [detail, setDetail] = useState<AnalysisHistoryDetail | null>(null);
  const [isLoadingDetail, setIsLoadingDetail] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  const loadHistory = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      setHistory(await getAnalysisHistory(page, PAGE_SIZE));
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : "Your saved analysis history could not be loaded.");
    } finally {
      setIsLoading(false);
    }
  }, [page]);

  useEffect(() => { void loadHistory(); }, [loadHistory]);

  const openDetail = async (analysisId: string) => {
    setIsLoadingDetail(true);
    setDetailError(null);
    try {
      setDetail(await getAnalysisHistoryDetail(analysisId));
    } catch (loadError) {
      setDetailError(loadError instanceof ApiError && loadError.status === 404
        ? "This saved analysis is no longer available. Refresh the timeline and try again."
        : loadError instanceof Error ? loadError.message : "This saved analysis could not be loaded.");
    } finally {
      setIsLoadingDetail(false);
    }
  };

  if (detail) return <HistoryDetailView detail={detail} onBack={() => { setDetail(null); setDetailError(null); }} />;

  const totalPages = history ? Math.max(1, Math.ceil(history.total / history.page_size)) : 1;
  const pageLabel = history ? `Page ${history.page} of ${totalPages}` : `Page ${page}`;

  return (
    <div className={`vg-page vg-history-page ${standardMode ? "vg-standard-history" : ""}`}>
      <header className="vg-page-heading vg-history-heading">
        <p className="vg-kicker">ACCOUNT HISTORY</p>
        <h1>Your saved voice checks.</h1>
        <p>Review analyses saved to this account. Checks made before History was enabled are not available retroactively.</p>
      </header>

      <section className="vg-history-toolbar" aria-label="History controls">
        <div><strong>{history ? history.total : "—"}</strong><span>saved {history?.total === 1 ? "analysis" : "analyses"}</span></div>
        <button type="button" className="vg-button vg-button-quiet" onClick={() => void loadHistory()} disabled={isLoading}>
          {isLoading ? "Refreshing…" : "Refresh"}
        </button>
      </section>

      {isLoading ? <section className="vg-history-state" role="status"><span className="vg-history-spinner" aria-hidden="true" /> Loading your saved analyses…</section> : null}
      {!isLoading && error ? <section className="vg-history-state is-error" role="alert"><strong>History could not be loaded.</strong><span>{error}</span><button type="button" className="vg-button vg-button-primary" onClick={() => void loadHistory()}>Try again</button></section> : null}
      {!isLoading && !error && history?.items.length === 0 ? <section className="vg-history-state"><strong>No saved analyses yet.</strong><span>Run an analysis while signed in and its result will appear here.</span></section> : null}

      {!isLoading && !error && history && history.items.length > 0 ? (
        <>
          <section className="vg-history-timeline" aria-label="Saved analysis timeline">
            {history.items.map((item) => {
              const classification = outcome(item);
              return (
                <button key={item.analysis_id} type="button" className="vg-history-entry" onClick={() => void openDetail(item.analysis_id)} disabled={isLoadingDetail}>
                  <span className={`vg-history-timeline-dot ${classification.className}`} aria-hidden="true" />
                  <div className="vg-history-entry-main"><div className="vg-history-entry-title"><span className={`vg-history-risk-badge ${classification.className}`}>{classification.label}</span><strong>{statusLabel(item.status)}</strong></div>{standardMode ? null : <code>{item.analysis_id}</code>}</div>
                  <div className="vg-history-entry-meta"><span>{formatDate(item.created_at)}</span>{standardMode ? null : <span>Raw score: {formatNumber(item.raw_spoof_score, 6)}</span>}</div>
                  <span className="vg-history-entry-arrow" aria-hidden="true">→</span>
                </button>
              );
            })}
          </section>
          {detailError ? <p className="vg-history-inline-error" role="alert">{detailError}</p> : null}
          {isLoadingDetail ? <p className="vg-history-detail-loading" role="status">Loading saved analysis details…</p> : null}
          <nav className="vg-history-pagination" aria-label="History pages"><span>{pageLabel}</span><div><button type="button" className="vg-button vg-button-quiet" onClick={() => setPage((current) => current - 1)} disabled={page <= 1 || isLoadingDetail}>Previous</button><button type="button" className="vg-button vg-button-primary" onClick={() => setPage((current) => current + 1)} disabled={page >= totalPages || isLoadingDetail}>Next</button></div></nav>
        </>
      ) : null}
    </div>
  );
}
