import React from 'react';
import { useI18n } from '../i18n/I18nContext';
import type { AppMode, LoadedModelStatus } from '../types/fretcraft';

interface NavbarProps {
  mode: AppMode;
  onNavigate: (mode: AppMode) => void;
  modelStatus: LoadedModelStatus;
}

export const Navbar: React.FC<NavbarProps> = ({ mode, onNavigate, modelStatus }) => {
  const { locale, toggleLocale, t } = useI18n();

  const statusText = modelStatus.error
    ? t('app.aiError')
    : modelStatus.ready
      ? t('app.aiReady')
      : t('app.aiLoading');

  const dotClass = modelStatus.error ? 'error' : modelStatus.ready ? '' : 'loading';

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
        <button
          type="button"
          className={`console-pill-btn ${mode === 'live' ? 'active' : ''}`}
          onClick={() => onNavigate('live')}
          data-testid="nav-tab-live"
        >
          {t('nav.live')}
        </button>

        <button
          type="button"
          className={`console-pill-btn ${mode === 'studio' ? 'active' : ''}`}
          onClick={() => onNavigate('studio')}
          data-testid="nav-tab-studio"
        >
          {t('nav.studio')}
        </button>

        <span className="ai-status-pill" title={modelStatus.repoId}>
          <span className={`status-dot ${dotClass}`} aria-hidden="true" />
          <span>{statusText}</span>
        </span>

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

        <button
          type="button"
          className={`console-pill-btn ${mode === 'credits' ? 'active' : ''}`}
          onClick={() => onNavigate('credits')}
          data-testid="nav-tab-credits"
        >
          {t('nav.credits')}
        </button>
      </nav>
    </header>
  );
};
