import React from 'react';
import { useI18n } from '../i18n/I18nContext';

interface AdvancedSettingsDrawerProps {
  open: boolean;
  onToggle: () => void;
  onClose: () => void;
  toggleLabel: string;
  caption?: string;
  detectionEngineSection?: React.ReactNode;
  roomAudioSection?: React.ReactNode;
  modelAndExportsSection?: React.ReactNode;
  diagnosticsSection?: React.ReactNode;
}

/**
 * Unified, collapsed-by-default Advanced Settings drawer consolidating expert DSP,
 * room calibration overrides, AI engine/offline cache status, data exports, and telemetry.
 */
export const AdvancedSettingsDrawer: React.FC<AdvancedSettingsDrawerProps> = ({
  open,
  onToggle,
  onClose,
  toggleLabel,
  caption,
  detectionEngineSection,
  roomAudioSection,
  modelAndExportsSection,
  diagnosticsSection,
}) => {
  const { t } = useI18n();

  return (
    <div className="advanced-drawer-shell">
      <div className="advanced-trigger-bar">
        <button
          type="button"
          className={`advanced-trigger-btn ${open ? 'open' : ''}`}
          onClick={onToggle}
          aria-expanded={open}
          data-testid="advanced-settings-toggle"
        >
          <span aria-hidden="true">⚙</span>
          <span>{toggleLabel}</span>
          <span style={{ opacity: 0.7, fontSize: '0.72rem' }} aria-hidden="true">
            {open ? '▴' : '▾'}
          </span>
        </button>
        {caption && <span className="advanced-privacy-caption">{caption}</span>}
      </div>

      {open && (
        <section
          className="advanced-drawer-panel"
          aria-label={t('adv.title')}
          data-testid="advanced-settings-panel"
        >
          <div className="advanced-drawer-head">
            <span className="micro-label">{t('adv.title')}</span>
            <button
              type="button"
              className="dark-btn"
              onClick={onClose}
              data-testid="advanced-settings-close"
            >
              {t('common.dismiss')}
            </button>
          </div>

          {detectionEngineSection && (
            <div className="advanced-subsection">
              <span className="micro-label advanced-subsection-title">
                {t('adv.sectionEngine')}
              </span>
              {detectionEngineSection}
            </div>
          )}

          {roomAudioSection && (
            <div className="advanced-subsection">
              <span className="micro-label advanced-subsection-title">
                {t('adv.sectionRoom')}
              </span>
              {roomAudioSection}
            </div>
          )}

          {modelAndExportsSection && (
            <div className="advanced-subsection">
              <span className="micro-label advanced-subsection-title">
                {t('adv.sectionModel')}
              </span>
              {modelAndExportsSection}
            </div>
          )}

          {diagnosticsSection && (
            <div className="advanced-subsection">
              <span className="micro-label advanced-subsection-title">
                {t('adv.sectionDiag')}
              </span>
              {diagnosticsSection}
            </div>
          )}
        </section>
      )}
    </div>
  );
};
