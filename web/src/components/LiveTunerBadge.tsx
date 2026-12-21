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

  const tunerStatus = (() => {
    if (!active) return { cls: 'tone-muted', text: t('live.tunerHold') };
    if (inTune) return { cls: 'tone-sage', text: t('live.tunerInTune') };
    return {
      cls: 'tone-amber',
      text: clampedCents < 0 ? t('live.tunerFlat') : t('live.tunerSharp'),
    };
  })();

  return (
    <div
      className="instrument-meter-row"
      title={active ? `${clampedCents.toFixed(1)} cents (|z|=${confidence.toFixed(2)})` : undefined}
    >
      <div className="meter-head">
        <span className="meter-label">{t('live.tunerTitle')}</span>
        <div className="meter-status-group">
          <span className={`meter-status-text ${tunerStatus.cls}`}>{tunerStatus.text}</span>
          <strong
            className="mono tuner-cents-value"
            style={{ color: active && inTune ? 'var(--accent-emerald)' : 'var(--ivory-soft)' }}
          >
            {active ? `${clampedCents >= 0 ? '+' : ''}${clampedCents.toFixed(1)}¢` : '0.0¢'}
          </strong>
        </div>
      </div>

      <div className="tuner-scale-row">
        <span className="mono tuner-end-glyph">♭</span>
        <div className="tuner-scale" aria-label="Guitar tuning gauge">
          <div className="tuner-center-line" />
          <div className="tuner-needle" style={{ left: `${needlePercent}%` }} />
        </div>
        <span className="mono tuner-end-glyph">♯</span>
      </div>
    </div>
  );
};
