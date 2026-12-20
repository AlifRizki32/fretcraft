import React from 'react';
import { useI18n } from '../i18n/I18nContext';
import type {
  LoadedModelStatus,
  ModelGeneration,
  ModelPrecision,
  TrackId,
} from '../types/fretcraft';

interface ModelManagerBarProps {
  status: LoadedModelStatus;
  onSelectGeneration?: (generation: ModelGeneration) => void;
  onSelectTrack: (track: TrackId) => void;
  onSelectPrecision: (precision: ModelPrecision) => void;
  onRetry: () => void;
  onClearCache: () => void;
  onClose: () => void;
}

function formatMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export const ModelManagerBar: React.FC<ModelManagerBarProps> = ({
  status,
  onSelectGeneration,
  onSelectTrack,
  onSelectPrecision,
  onRetry,
  onClearCache,
  onClose,
}) => {
  const { t } = useI18n();
  const generation: ModelGeneration = status.generation ?? 'v1.2';
  const liveVariant = status.liveVariant ?? (status.track === 'A' ? 'v1.2-track-a' : 'v1.2-track-b');
  const studioVariant =
    status.studioVariant ?? (status.track === 'A' ? 'v1.2-track-a' : 'v1.2-track-b');
  const liveLookahead = status.liveLookahead ?? 2;
  const studioLookahead = status.studioLookahead ?? 2;
  const showPendingFallback = generation === 'v1.3-dual' && Boolean(status.fallbackReason);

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
    <section className="model-drawer" aria-label={t('model.title')}>
      <div className="model-bar-top">
        <div className="model-selectors">
          <span className="micro-label">{t('model.title')}</span>

          {onSelectGeneration && (
            <div className="seg-group" role="group" aria-label={t('model.generation')}>
              <button
                type="button"
                className={`seg-btn ${generation === 'v1.2' ? 'selected' : ''}`}
                onClick={() => onSelectGeneration('v1.2')}
                disabled={status.loading}
                title={t('model.genV12Hint')}
                data-testid="model-gen-v12"
              >
                {t('model.genV12')}
              </button>
              <button
                type="button"
                className={`seg-btn ${generation === 'v1.3-dual' ? 'selected' : ''}`}
                onClick={() => onSelectGeneration('v1.3-dual')}
                disabled={status.loading}
                title={t('model.genV13Hint')}
                data-testid="model-gen-v13-dual"
              >
                {t('model.genV13Dual')}
              </button>
            </div>
          )}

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

          <div className="seg-group" role="group" aria-label={t('model.precision')}>
            <button
              type="button"
              className={`seg-btn ${status.precision === 'int8' ? 'selected' : ''}`}
              onClick={() => onSelectPrecision('int8')}
              disabled={status.loading}
            >
              {t('model.int8Label')}
            </button>
            <button
              type="button"
              className={`seg-btn ${status.precision === 'fp16' ? 'selected' : ''}`}
              onClick={() => onSelectPrecision('fp16')}
              disabled={status.loading}
            >
              {t('model.fp16Label')}
            </button>
          </div>
        </div>

        <div className="pill-group">
          <button
            type="button"
            className="dark-btn"
            onClick={onClearCache}
            disabled={status.loading}
          >
            {t('model.clearCache')}
          </button>
          {status.ready && !status.loading && (
            <button type="button" className="dark-btn" onClick={onClose}>
              {t('common.dismiss')}
            </button>
          )}
        </div>
      </div>

      {status.loading && (
        <div>
          <div className="conf-row">
            <span style={{ color: 'var(--ivory-soft)' }}>{stageLabel}</span>
            <span className="mono" style={{ color: 'var(--brass-light)' }}>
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
          <button type="button" className="dark-btn" onClick={onRetry}>
            {t('model.retry')}
          </button>
        </div>
      )}

      <div className="pill-group" style={{ flexWrap: 'wrap' }}>
        <span className="badge badge-teal mono" data-testid="model-live-slot-badge">
          {t('model.slotLiveBadge')}: {liveVariant} (L_a={liveLookahead})
        </span>
        <span className="badge badge-blue mono" data-testid="model-studio-slot-badge">
          {t('model.slotStudioBadge')}: {studioVariant} (L_a={studioLookahead})
        </span>
        {showPendingFallback && (
          <span className="badge badge-amber" data-testid="model-v13-fallback-badge">
            {t('model.pendingV13Fallback')}
          </span>
        )}
      </div>

      <div className="model-meta-row">
        <span>
          {generation === 'v1.3-dual'
            ? t('model.genV13Hint')
            : status.track === 'B'
              ? t('model.trackBHint')
              : t('model.trackAHint')}
        </span>
        <span className="mono">
          {status.repoId} @ {status.commitSha.slice(0, 10)} · {t('model.runtimeBadge')}
        </span>
      </div>
    </section>
  );
};
