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
  const segments = 24;
  const normalized = active ? Math.max(0, Math.min(1, (dbfs + 60) / 60)) : 0;
  const litCount = Math.round(normalized * segments);

  const statusInfo = (() => {
    if (!active) return { cls: 'badge-neutral', text: 'Idle' };
    if (clipped || dbfs >= -1.5) return { cls: 'badge-red', text: t('live.vuClipping') };
    if (dbfs < -45) return { cls: 'badge-amber', text: t('live.vuTooQuiet') };
    return { cls: 'badge-teal', text: t('live.vuOptimal') };
  })();

  return (
    <div className="console-bay-compact">
      <div className="conf-row" style={{ flexWrap: 'wrap', gap: 6 }}>
        <span className="micro-label-brass">{t('live.vuTitle')}</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--ivory)' }}>
            {active ? `${dbfs.toFixed(1)} dBFS` : '— dBFS'}
          </span>
          <span className={`badge ${statusInfo.cls}`}>{statusInfo.text}</span>
          {active && (
            <span
              className={`badge ${!gateEnabled || gateOpen ? 'badge-teal' : 'badge-amber'}`}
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
        aria-valuemin={-60}
        aria-valuemax={0}
        aria-valuenow={Math.round(dbfs)}
      >
        {Array.from({ length: segments }, (_, i) => {
          const isLit = i < litCount;
          let cls = 'vu-seg';
          if (isLit) {
            if (i >= 21) cls += ' on-clip';
            else if (i >= 17) cls += ' on-warn';
            else if (i >= 8) cls += ' on-mid';
            else cls += ' on-low';
          }
          return <div key={i} className={cls} />;
        })}
      </div>
    </div>
  );
};
