import React from 'react';
import { useI18n } from '../i18n/I18nContext';
import type { AppMode, LoadedModelStatus } from '../types/fretcraft';

interface NavbarProps {
  mode: AppMode;
  onNavigate: (mode: AppMode) => void;
  modelStatus: LoadedModelStatus;
  aiDrawerOpen: boolean;
  onToggleAiDrawer: () => void;
}

export const Navbar: React.FC<NavbarProps> = ({
  mode,
  onNavigate,
  modelStatus,
  aiDrawerOpen,
  onToggleAiDrawer,
}) => {
  const { locale, toggleLocale, t } = useI18n();

  const activeSlotReady =
    mode === 'studio'
      ? (modelStatus.studioReady ?? modelStatus.ready)
      : mode === 'live'
        ? (modelStatus.liveReady ?? modelStatus.ready)
        : modelStatus.ready;
  const activeSlotLoading =
    mode === 'studio'
      ? (modelStatus.studioLoading ?? modelStatus.loading)
      : mode === 'live'
        ? (modelStatus.liveLoading ?? modelStatus.loading)
        : modelStatus.loading;

  const pct = Math.max(0, Math.min(100, Math.round(modelStatus.progress.percent)));
  const statusText = modelStatus.error
    ? t('app.aiError')
    : activeSlotReady
      ? t('app.aiReady')
      : activeSlotLoading && pct > 0 && pct < 100
        ? `${t('app.aiLoading')} ${pct}%`
        : t('app.aiLoading');

  const dotClass = modelStatus.error ? 'error' : activeSlotReady ? '' : 'loading';

  return (
    <header className="studio-navbar">
      <button
        type="button"
        className="brand-lockup"
        onClick={() => onNavigate('live')}
        aria-label={t('app.brand')}
      >
        <span className="brand-eyebrow">{t('app.eyebrow')}</span>
        <div className="brand-title-row">
          <img src="/favicon.svg" alt="FretCraft" className="brand-logo" />
          <h1 className="brand-serif-title">{t('app.brand')}</h1>
        </div>
      </button>

      <nav className="navbar-pills" aria-label="Primary Navigation">
        <div className="nav-mode-group" role="tablist" aria-label="Studio Mode">
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'live'}
            className={`console-pill-btn ${mode === 'live' ? 'active' : ''}`}
            onClick={() => onNavigate('live')}
            data-testid="nav-tab-live"
          >
            {t('nav.live')}
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={mode === 'studio'}
            className={`console-pill-btn ${mode === 'studio' ? 'active' : ''}`}
            onClick={() => onNavigate('studio')}
            data-testid="nav-tab-studio"
          >
            {t('nav.studio')}
          </button>
        </div>

        <button
          type="button"
          className={`ai-status-pill ${aiDrawerOpen ? 'open' : ''}`}
          onClick={onToggleAiDrawer}
          aria-expanded={aiDrawerOpen}
          title={t('app.aiSettings')}
          data-testid="ai-settings-toggle"
        >
          <span className={`status-dot ${dotClass}`} aria-hidden="true" />
          <span>{statusText}</span>
          {activeSlotReady && modelStatus.sha256Verified && (
            <span
              className="status-chip-mini"
              data-testid="model-sha-badge"
              title={t('model.shaVerified')}
            >
              ✓
            </span>
          )}
          <span style={{ opacity: 0.6, fontSize: '0.68rem' }} aria-hidden="true">
            {aiDrawerOpen ? '▴' : '▾'}
          </span>
        </button>

        <button
          type="button"
          className="locale-coin-btn"
          onClick={toggleLocale}
          title={locale === 'id' ? 'Switch to English' : 'Ganti ke Bahasa Indonesia'}
          data-testid="locale-toggle"
        >
          <span className={`locale-coin-item ${locale === 'id' ? 'active' : ''}`}>ID</span>
          <span className={`locale-coin-item ${locale === 'en' ? 'active' : ''}`}>EN</span>
        </button>
      </nav>
    </header>
  );
};
