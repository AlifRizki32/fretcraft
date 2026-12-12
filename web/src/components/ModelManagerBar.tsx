import React from 'react';
import { useI18n } from '../i18n/I18nContext';
import type { LoadedModelStatus, ModelPrecision, TrackId } from '../types/fretcraft';

interface ModelManagerBarProps {
  status: LoadedModelStatus;
  onSelectTrack: (track: TrackId) => void;
  onSelectPrecision: (precision: ModelPrecision) => void;
  onRetry: () => void;
  onClearCache: () => void;
}

function formatMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export const ModelManagerBar: React.FC<ModelManagerBarProps> = ({
  status,
  onSelectTrack,
  onSelectPrecision,
  onRetry,
  onClearCache,
}) => {
  const { t } = useI18n();

  const stageLabel = (() => {
    switch (status.progress.stage) {
      case 'wasm':
        return t('model.stageWasm');
      case 'manifest':
        return t('model.stageManifest');
      case 'onnx':
        return t('model.stageOnnx');
      case 'session':
        return t('model.stageSession');
      case 'ready':
        return t('model.statusReady');
      case 'error':
        return t('model.statusError');
    }
  })();

  return (
    <section className="glass-card-compact model-bar" aria-label={t('model.title')}>
      <div className="model-bar-top">
        <div className="model-selectors">
          <div className="track-toggle" role="group" aria-label="Model Track">
            <button
              type="button"
              className={`track-option ${status.track === 'B' ? 'active-b' : ''}`}
              onClick={() => onSelectTrack('B')}
              disabled={status.loading}
              title={t('model.trackBHint')}
            >
              {t('model.trackB')}
            </button>
            <button
              type="button"
              className={`track-option ${status.track === 'A' ? 'active-a' : ''}`}
              onClick={() => onSelectTrack('A')}
              disabled={status.loading}
              title={t('model.trackAHint')}
            >
              {t('model.trackA')}
            </button>
          </div>

          <div className="pill-group" role="group" aria-label={t('model.precision')}>
            <button
              type="button"
              className={`clay-btn clay-btn-sm ${status.precision === 'int8' ? 'selected' : ''}`}
              onClick={() => onSelectPrecision('int8')}
              disabled={status.loading}
            >
              {t('model.int8Label')}
            </button>
            <button
              type="button"
              className={`clay-btn clay-btn-sm ${status.precision === 'fp16' ? 'selected' : ''}`}
              onClick={() => onSelectPrecision('fp16')}
              disabled={status.loading}
            >
              {t('model.fp16Label')}
            </button>
          </div>
        </div>

        <div className="pill-group">
          {status.ready && status.sha256Verified && (
            <span className="badge badge-teal" data-testid="model-sha-badge">
              {t('model.shaVerified')}
            </span>
          )}
          {status.source === 'cache' && (
            <span className="badge badge-blue" data-testid="model-cache-badge">
              {t('model.cacheHit')}
            </span>
          )}
          {status.source === 'network' && status.ready && (
            <span className="badge badge-neutral" data-testid="model-network-badge">
              {t('model.cacheNet')}
            </span>
          )}
          <span className="badge badge-neutral mono">{t('model.runtimeBadge')}</span>
          <button
            type="button"
            className="clay-btn clay-btn-sm"
            onClick={onClearCache}
            disabled={status.loading}
          >
            {t('model.clearCache')}
          </button>
        </div>
      </div>

      {status.loading && (
        <div>
          <div className="conf-row">
            <span>{stageLabel}</span>
            <span className="mono">
              {status.progress.percent}%
              {status.progress.totalBytes > 1024
                ? ` (${formatMb(status.progress.loadedBytes)} / ${formatMb(status.progress.totalBytes)})`
                : ''}
            </span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${status.progress.percent}%` }} />
          </div>
        </div>
      )}

      {status.error && (
        <div className="error-banner" role="alert">
          <span>{status.error}</span>
          <button type="button" className="clay-btn clay-btn-sm" onClick={onRetry}>
            {t('model.retry')}
          </button>
        </div>
      )}

      <div className="model-meta-row">
        <span>
          <strong>{status.track === 'B' ? t('model.trackBHint') : t('model.trackAHint')}</strong>
        </span>
        <span className="mono">
          {status.repoId} @ {status.commitSha.slice(0, 12)} · COOP/COEP:{' '}
          {status.ortConfig.crossOriginIsolated ? 'ON' : 'OFF'}
        </span>
      </div>
    </section>
  );
};
