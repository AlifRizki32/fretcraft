import React from 'react';
import { useI18n } from '../i18n/I18nContext';

interface LiveTunerBadgeProps {
  cents: number;
  confidence: number;
  active: boolean;
}

export const LiveTunerBadge: React.FC<LiveTunerBadgeProps> = ({
  cents,
  confidence,
  active,
}) => {
  const { t } = useI18n();
  const clampedCents = Math.max(-50, Math.min(50, cents));
  const needlePercent = 50 + (clampedCents / 50) * 46;
  const inTune = Math.abs(clampedCents) <= 6;

  const tunerBadge = (() => {
    if (!active) return { cls: 'badge-neutral', text: t('live.tunerHold') };
    if (inTune) return { cls: 'badge-teal', text: t('live.tunerInTune') };
    return {
      cls: 'badge-amber',
      text: clampedCents < 0 ? t('live.tunerFlat') : t('live.tunerSharp'),
    };
  })();

  return (
    <div
      className="console-bay-compact"
      title={active ? `${clampedCents.toFixed(1)} cents (|z|=${confidence.toFixed(2)})` : undefined}
    >
      <div className="conf-row">
        <span className="micro-label">{t('live.tunerTitle')}</span>
        <span className={`badge ${tunerBadge.cls}`}>{tunerBadge.text}</span>
      </div>

      <div className="tuner-scale" aria-label="Guitar tuning gauge">
        <div className="tuner-center-line" />
        <div className="tuner-needle" style={{ left: `${needlePercent}%` }} />
      </div>

      <div className="conf-row" style={{ marginBottom: 0, fontSize: '0.7rem' }}>
        <span className="mono" style={{ color: 'var(--ivory-muted)' }}>♭</span>
        <strong
          className="mono"
          style={{ color: active && inTune ? 'var(--accent-emerald)' : 'var(--ivory-soft)' }}
        >
          {active ? `${clampedCents >= 0 ? '+' : ''}${clampedCents.toFixed(1)}¢` : '0.0¢'}
        </strong>
        <span className="mono" style={{ color: 'var(--ivory-muted)' }}>♯</span>
      </div>
    </div>
  );
};
