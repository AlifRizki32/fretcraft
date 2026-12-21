import React from 'react';
import { useI18n } from '../i18n/I18nContext';

interface VuMeterProps {
  dbfs: number;
  clipped: boolean;
  active: boolean;
  gateOpen?: boolean;
  gateEnabled?: boolean;
}

export const VuMeter: React.FC<VuMeterProps> = ({
  dbfs,
  clipped,
  active,
  gateOpen = false,
  gateEnabled = true,
}) => {
  const { t } = useI18n();
  const segments = 20;
  const normalized = active ? Math.max(0, Math.min(1, (dbfs + 60) / 60)) : 0;
  const litCount = Math.round(normalized * segments);

  const statusInfo = (() => {
    if (!active) return { cls: 'tone-muted', text: t('live.vuIdle') };
    if (clipped || dbfs >= -1.5) return { cls: 'tone-brick', text: t('live.vuClipping') };
    if (dbfs < -45) return { cls: 'tone-amber', text: t('live.vuTooQuiet') };
    return { cls: 'tone-sage', text: t('live.vuOptimal') };
  })();

  return (
    <div className="instrument-meter-row" title={active ? `${dbfs.toFixed(1)} dBFS` : undefined}>
      <div className="meter-head">
        <span className="meter-label">{t('live.vuTitle')}</span>
        <div className="meter-status-group">
          <span className={`meter-status-text ${statusInfo.cls}`}>{statusInfo.text}</span>
          {active && (
            <span
              className={`meter-status-text ${!gateEnabled || gateOpen ? 'tone-sage' : 'tone-amber'}`}
              data-testid="gate-status-badge"
            >
              {!gateEnabled || gateOpen ? t('live.gateOpen') : t('live.gateClosed')}
            </span>
          )}
        </div>
      </div>
      <div
        className="vu-meter-segments"
        role="meter"
        aria-label={t('live.vuTitle')}
        aria-valuemin={-60}
        aria-valuemax={0}
        aria-valuenow={Math.round(dbfs)}
      >
        {Array.from({ length: segments }, (_, i) => {
          const isLit = i < litCount;
          let cls = 'vu-seg';
          if (isLit) {
            if (i >= 17) cls += ' on-clip';
            else if (i >= 14) cls += ' on-warn';
            else if (i >= 6) cls += ' on-mid';
            else cls += ' on-low';
          }
          return <div key={i} className={cls} />;
        })}
      </div>
    </div>
  );
};
