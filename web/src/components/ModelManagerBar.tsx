import React from 'react';
import { useI18n } from '../i18n/I18nContext';
import { DEFAULT_MODEL_GENERATION, resolveModelPinForMode } from '../lib/cdnPins';
import type { LoadedModelStatus, ModelGeneration } from '../types/fretcraft';

interface ModelManagerBarProps {
  status: LoadedModelStatus;
  onRetry: () => void;
  onClearCache: () => void;
  onClose?: () => void;
}

function formatMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/**
 * Clean read-only "AI Engine & Offline Cache" status panel housed inside Advanced Settings.
 * Retires legacy v1.2 / Track A (CC BY-NC-SA) / FP16 / Pending-07C selectors from production UI
 * while preserving full SHA-256 provenance, dual-slot readiness, offline cache visibility, and recovery.
 */
export const ModelManagerBar: React.FC<ModelManagerBarProps> = ({
  status,
  onRetry,
  onClearCache,
  onClose,
}) => {
  const { t } = useI18n();
  const generation: ModelGeneration = status.generation ?? DEFAULT_MODEL_GENERATION;
  const livePin = resolveModelPinForMode('live', generation, status.track, status.precision);
  const studioPin = resolveModelPinForMode('studio', generation, status.track, status.precision);

  const liveVariant = status.liveVariant ?? livePin.variant;
  const studioVariant = status.studioVariant ?? studioPin.variant;
  const liveLookahead = status.liveLookahead ?? livePin.lookahead;
  const studioLookahead = status.studioLookahead ?? studioPin.lookahead;
  const liveCommitShort = (status.commitSha || livePin.commitSha).slice(0, 10);
  const studioCommitShort = (status.studioCommitSha || studioPin.commitSha).slice(0, 10);

  const liveReady = status.liveReady ?? status.ready;
  const studioReady = status.studioReady ?? status.ready;
  const isCacheHit =
    status.source === 'cache' || status.liveSource === 'cache' || status.studioSource === 'cache';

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
    <div className="model-engine-card" aria-label={t('model.engineTitle')}>
      <div className="model-bar-top">
        <div className="pill-group" style={{ flexWrap: 'wrap' }}>
          <span
            className={`badge ${liveReady ? 'badge-teal' : 'badge-neutral'} mono`}
            data-testid="model-live-slot-badge"
          >
            {t('model.slotLiveBadge')}: {liveVariant} (L_a={liveLookahead}) ·{' '}
            {liveReady ? t('model.slotLoaded') : t('model.slotOnDemand')}
          </span>
          <span
            className={`badge ${studioReady ? 'badge-blue' : 'badge-neutral'} mono`}
            data-testid="model-studio-slot-badge"
          >
            {t('model.slotStudioBadge')}: {studioVariant} (L_a={studioLookahead}) ·{' '}
            {studioReady ? t('model.slotLoaded') : t('model.slotOnDemand')}
          </span>
          {status.sha256Verified && (liveReady || studioReady) && (
            <span className="badge badge-teal">{t('model.shaVerified')} ✓</span>
          )}
          {isCacheHit && (
            <span className="badge badge-teal" data-testid="model-cache-badge">
              {t('model.cacheHit')}
            </span>
          )}
        </div>

        <div className="pill-group">
          <button
            type="button"
            className="dark-btn"
            onClick={onClearCache}
            disabled={status.loading}
            data-testid="model-clear-cache-btn"
          >
            {t('model.clearCache')}
          </button>
          {onClose && (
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

      <div className="model-meta-row">
        <span>{t('model.genV13Hint')}</span>
        <span className="mono">
          {status.repoId} · Live@{liveCommitShort} · Studio@{studioCommitShort} ·{' '}
          {t('model.runtimeBadge')}
        </span>
      </div>
    </div>
  );
};
