import React from 'react';
import { useI18n } from '../i18n/I18nContext';
import { MODEL_CDN_PINS, TRACK_PINS } from '../lib/cdnPins';

interface CreditsViewProps {
  onBack: () => void;
}

const CORPUS_CREDITS = [
  {
    name: 'GuitarSet (Xi et al., ISMIR 2018)',
    license: 'CC BY 4.0',
    track: 'Track A & B',
    notes: 'DOI:10.5281/zenodo.3371780 (v1.1.0) — 360 acoustic guitar performances with JAMS chord & fret annotations.',
  },
  {
    name: 'severyn-k/isolated-guitar-chords',
    license: 'CC BY 4.0 (Filtered)',
    track: 'Track A & B (P3 Zero-Shot)',
    notes: 'HF SHA 873968c249... — 774 Fender FA-15 isolated chord clips; Noise/ folder strictly excluded per AUDIT.md.',
  },
  {
    name: 'Guitar-TECHS (ICASSP 2025)',
    license: 'CC BY 4.0',
    track: 'Track A & B',
    notes: 'DOI:10.1109/ICASSP49660.2025.10887996 (Zenodo 14963133) — Electric guitar multi-hardware DI/amp recordings.',
  },
  {
    name: 'EGSet12 & EGFxSet',
    license: 'CC BY 4.0',
    track: 'Track A & B',
    notes: 'Zenodo 11406378 & 7044411 — Clean electric guitar solos & pedal effects reference audits.',
  },
  {
    name: 'LibriSpeech & MUSAN (OpenSLR SLR17)',
    license: 'CC BY 4.0',
    track: 'Track A & B',
    notes: 'Permissive speech & background interference corpus replacing blacklisted DEMAND (CC BY-SA 3.0).',
  },
  {
    name: 'PaRIRset (d1 / d2 / d3 / test)',
    license: 'CC0-1.0 (Whitelisted)',
    track: 'Track A & B',
    notes: 'HF SHA bb65010f3a... — Strictly whitelisted native CC0 tags (d1_*, d2_*, d3_*, test/*_test.wav); GP_MIT/GP_ACE blocked.',
  },
  {
    name: '4 CC0 Guitar SFZ Instruments',
    license: 'CC0-1.0',
    track: 'Track A & B',
    notes: 'karoryfer.emilyguitar, karoryfer.shinyguitar, karoryfer.black-and-green-guitars, freepats (spanish-classical & electric-FSBS-clean).',
  },
  {
    name: 'MuseScore_General.sf3 (v0.2)',
    license: 'MIT',
    track: 'Track A & B',
    notes: 'FluidR3/MuseScore MIT General MIDI SoundFont used for cleanroom synthetic guitar chord accompaniment.',
  },
  {
    name: 'AIR v1.4 (RWTH Aachen)',
    license: 'MIT',
    track: 'Track A & B',
    notes: 'Aachen Impulse Response Database v1.4 real room acoustic impulse responses.',
  },
  {
    name: 'OpenSLR SLR28 (RIRS_NOISES)',
    license: 'Apache-2.0 (+ 18 RWCP_* Disclosure)',
    track: 'Track A & B',
    notes: 'Simulated RIRs & pointsource noises (Apache-2.0); Stage 02B real RIR subsample includes 18/360 RWCP_* (5.00%) disclosed below.',
  },
  {
    name: 'tombatossals/chords-db',
    license: 'MIT',
    track: 'Track A & B (Runtime)',
    notes: 'Commit df06fa7b42... — EADGBE open-chord anchor schema inside crates/fretcraft-core/src/voicing.rs.',
  },
  {
    name: 'jayg996/BTC-ISMIR19 (Teacher)',
    license: 'Code MIT · Weights Non-Cleanroom',
    track: 'Track A ONLY (CC BY-NC-SA 4.0)',
    notes: 'Park et al. (ISMIR 2019). Used strictly as Cross-Grid KD teacher for Track A research; 100% isolated from Track B.',
  },
];

const LIBRARY_CREDITS = [
  {
    name: 'rubato (Rust Crate v5.x)',
    license: 'MIT OR Apache-2.0',
    track: 'Runtime WASM Core',
    notes: 'Deterministic SincFixedIn (sinc_len=64) audio resampling inside crates/fretcraft-core/src/resample.rs.',
  },
  {
    name: 'rustfft (Rust Crate)',
    license: 'MIT OR Apache-2.0',
    track: 'Runtime WASM Core',
    notes: 'High-speed 512-point FFT kernel bank for 6-octave D2–C#8 Hybrid Asym-VQT.',
  },
  {
    name: 'onnxruntime-web (Microsoft)',
    license: 'MIT',
    track: 'Browser Module Worker',
    notes: 'Client-side ONNX Opset 17 MatMul-INT8/FP16 WASM runtime (numThreads=1, proxy=false, COOP/COEP off).',
  },
  {
    name: 'React, Vite & wasm-bindgen',
    license: 'MIT / Apache-2.0',
    track: 'Web Frontend',
    notes: 'Zero-server Analog Brass & Obsidian Studio SPA compiled cleanly for Cloudflare Pages (< 25 MiB per file).',
  },
];

export const CreditsView: React.FC<CreditsViewProps> = ({ onBack }) => {
  const { t } = useI18n();

  return (
    <section className="console-bay" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="model-bar-top" style={{ marginBottom: 0 }}>
        <div>
          <h2 className="brand-serif-title" style={{ fontSize: '1.45rem' }}>{t('credits.title')}</h2>
          <p style={{ margin: '4px 0 0', fontSize: '0.84rem', color: 'var(--brass-muted)' }}>{t('credits.subtitle')}</p>
        </div>
        <button type="button" className="dark-btn" onClick={onBack}>
          ← {t('credits.backToStudio')}
        </button>
      </div>

      {/* Dual-Track License Separation */}
      <div className="sub-grid-2">
        <div className="console-bay-compact">
          <span className="badge badge-teal" style={{ marginBottom: 8 }}>
            Track B · {TRACK_PINS.B.license} (Default Web Production)
          </span>
          <p style={{ margin: '4px 0', fontSize: '0.86rem' }}>
            <strong>{TRACK_PINS.B.repoId}</strong>
          </p>
          <p className="mono" style={{ margin: '0 0 8px', fontSize: '0.75rem', color: 'var(--brass-muted)' }}>
            v1.2 Root: {TRACK_PINS.B.commitSha}
            {MODEL_CDN_PINS.v13_dual_models?.variants['v1.3-acousticpro']?.hf_commit_sha && (
              <>
                <br />
                v1.3-AcousticPro (Live):{' '}
                {MODEL_CDN_PINS.v13_dual_models.variants['v1.3-acousticpro'].hf_commit_sha}
              </>
            )}
            {MODEL_CDN_PINS.v13_dual_models?.variants['v1.3-studiosym']?.hf_commit_sha && (
              <>
                <br />
                v1.3-StudioSym (Studio):{' '}
                {MODEL_CDN_PINS.v13_dual_models.variants['v1.3-studiosym'].hf_commit_sha}
              </>
            )}
          </p>
          <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--ivory-muted)' }}>
            {TRACK_PINS.B.role}. Trained strictly from scratch on permissive audio corpora &amp; CC0/MIT
            SoundFonts without BTC-ISMIR19 teacher logits.
          </p>
        </div>

        <div className="console-bay-compact">
          <span className="badge badge-purple" style={{ marginBottom: 8 }}>
            Track A · {TRACK_PINS.A.license} (Research / Non-Commercial Demo)
          </span>
          <p style={{ margin: '4px 0', fontSize: '0.86rem' }}>
            <strong>{TRACK_PINS.A.repoId}</strong>
          </p>
          <p className="mono" style={{ margin: '0 0 8px', fontSize: '0.75rem', color: 'var(--brass-muted)' }}>
            Commit: {TRACK_PINS.A.commitSha}
          </p>
          <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--ivory-muted)' }}>
            {TRACK_PINS.A.role}. Distributed strictly under CC BY-NC-SA 4.0 with explicit attribution to
            jayg996/BTC-ISMIR19 and isolated on a separate HF CDN repository.
          </p>
        </div>
      </div>

      {/* Transparent RWCP_* RIR Notice */}
      <div className="notice-box" role="note">
        <strong>{t('credits.rwcpNoticeTitle')}</strong>
        <p style={{ margin: '6px 0 0' }}>{t('credits.rwcpNoticeBody')}</p>
      </div>

      {/* Datasets & SoundFonts Table */}
      <div className="console-bay-compact">
        <h3 style={{ margin: '0 0 10px', fontSize: '0.96rem', color: 'var(--brass-light)' }}>{t('credits.datasetsTitle')}</h3>
        <div className="credits-table-wrap">
          <table className="credits-table">
            <thead>
              <tr>
                <th>{t('credits.colAsset')}</th>
                <th>{t('credits.colLicense')}</th>
                <th>{t('credits.colTrack')}</th>
                <th>{t('credits.colNotes')}</th>
              </tr>
            </thead>
            <tbody>
              {CORPUS_CREDITS.map((row) => (
                <tr key={row.name}>
                  <td>
                    <strong>{row.name}</strong>
                  </td>
                  <td>
                    <span className="badge badge-neutral">{row.license}</span>
                  </td>
                  <td>{row.track}</td>
                  <td style={{ color: 'var(--ivory-muted)' }}>{row.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Runtime Libraries Table */}
      <div className="console-bay-compact">
        <h3 style={{ margin: '0 0 10px', fontSize: '0.96rem', color: 'var(--brass-light)' }}>{t('credits.librariesTitle')}</h3>
        <div className="credits-table-wrap">
          <table className="credits-table">
            <thead>
              <tr>
                <th>{t('credits.colAsset')}</th>
                <th>{t('credits.colLicense')}</th>
                <th>{t('credits.colTrack')}</th>
                <th>{t('credits.colNotes')}</th>
              </tr>
            </thead>
            <tbody>
              {LIBRARY_CREDITS.map((row) => (
                <tr key={row.name}>
                  <td>
                    <strong>{row.name}</strong>
                  </td>
                  <td>
                    <span className="badge badge-blue">{row.license}</span>
                  </td>
                  <td>{row.track}</td>
                  <td style={{ color: 'var(--ivory-muted)' }}>{row.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
};
