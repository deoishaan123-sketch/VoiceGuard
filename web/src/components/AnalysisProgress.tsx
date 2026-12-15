interface AnalysisProgressProps {
  active: boolean;
}

export function AnalysisProgress({ active }: AnalysisProgressProps) {
  if (!active) return null;

  return (
    <section
      className="panel progress-panel vg-friendly-progress"
      role="status"
      aria-live="polite"
      aria-atomic="true"
      aria-busy="true"
    >
      <div className="spinner vg-chasing-squares" aria-hidden="true">
        <span />
        <span />
        <span />
        <span />
      </div>

      <div>
        <p className="eyebrow">ANALYSIS IN PROGRESS</p>

        <h2>VoiceGuard is analysing your recording.</h2>

        <p>
          Your recording has been sent to the analysis service.
          The checks are running now. Keep this page open.
          Your findings and available evidence will appear here
          when the analysis is complete.
        </p>
      </div>
    </section>
  );
}