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

  return (
    <div className="console-bay-compact">
      <div className="conf-row">
        <span className="micro-label-brass">{t('live.tunerTitle')}</span>
        <span className={`badge ${active ? (inTune ? 'badge-teal' : 'badge-amber') : 'badge-neutral'}`}>
          {active ? t('live.tunerActive') : t('live.tunerHold')}
        </span>
      </div>

      <div className="tuner-scale" aria-label="Detune gauge ±50 cents">
        <div className="tuner-center-line" />
        <div className="tuner-needle" style={{ left: `${needlePercent}%` }} />
      </div>

      <div className="conf-row" style={{ marginBottom: 0 }}>
        <span className="mono" style={{ color: 'var(--brass-muted)' }}>-50¢</span>
        <strong
          className="mono"
          style={{ color: inTune ? 'var(--accent-emerald)' : 'var(--ivory)' }}
        >
          {clampedCents >= 0 ? '+' : ''}
          {clampedCents.toFixed(1)} {t('common.cents')} (|z|={confidence.toFixed(2)})
        </strong>
        <span className="mono" style={{ color: 'var(--brass-muted)' }}>+50¢</span>
      </div>
    </div>
  );
};
