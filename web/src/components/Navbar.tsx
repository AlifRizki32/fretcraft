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

  return (
    <header className="glass-card-compact navbar">
      <button
        type="button"
        className="brand-group"
        onClick={() => onNavigate('live')}
        aria-label={t('app.brand')}
      >
        <img src="/favicon.svg" alt="FretCraft" className="brand-logo" />
        <div>
          <h1 className="brand-title">{t('app.brand')}</h1>
          <p className="brand-sub">{t('app.tagline')}</p>
        </div>
      </button>

      <nav className="nav-tabs" aria-label="Primary Navigation">
        <button
          type="button"
          className={`nav-tab ${mode === 'live' ? 'active' : ''}`}
          onClick={() => onNavigate('live')}
          data-testid="nav-tab-live"
        >
          {t('nav.live')}
        </button>
        <button
          type="button"
          className={`nav-tab ${mode === 'studio' ? 'active' : ''}`}
          onClick={() => onNavigate('studio')}
          data-testid="nav-tab-studio"
        >
          {t('nav.studio')}
        </button>
        <button
          type="button"
          className={`nav-tab ${mode === 'credits' ? 'active' : ''}`}
          onClick={() => onNavigate('credits')}
          data-testid="nav-tab-credits"
        >
          {t('nav.credits')}
        </button>
      </nav>

      <div className="nav-actions">
        <span className={`badge ${modelStatus.btcFree ? 'badge-teal' : 'badge-purple'}`}>
          {modelStatus.track === 'B' ? 'Track B · MIT' : 'Track A · CC BY-NC-SA'}
        </span>
        <button
          type="button"
          className="clay-btn clay-btn-sm"
          onClick={toggleLocale}
          title={locale === 'id' ? 'Switch to English' : 'Ganti ke Bahasa Indonesia'}
          data-testid="locale-toggle"
        >
          {locale.toUpperCase()} → {t('nav.langToggle')}
        </button>
      </div>
    </header>
  );
};
