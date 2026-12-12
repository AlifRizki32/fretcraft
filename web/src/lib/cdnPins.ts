import rawPins from '@shared/model_cdn_pins.json';
import type {
  DspContractSpec,
  ModelPrecision,
  PinnedFileSpec,
  TrackId,
  TrackPinSpec,
  ViterbiLag,
} from '../types/fretcraft';

interface RawPinsJson {
  schema_version: string;
  rfc: string;
  locked_stage2_unchanged: boolean;
  default_production_track: TrackId;
  winning_dsp_contract: {
    window_name: string;
    sample_rate_hz: number;
    hop_size_samples: number;
    hop_ms: number;
    num_cqt_bins: number;
    bins_per_octave: number;
    fmin_hz: number;
    vqt_gamma: number;
    asymmetry_rho: number;
    window_len: number;
    lookahead: number;
    live_viterbi_lag_default: number;
    group_delay_ms: number;
    algorithmic_latency_lv2_ms: number;
  };
  tracks: Record<
    TrackId,
    {
      role: string;
      license: string;
      btc_free: boolean;
      repo_id: string;
      hf_commit_sha: string;
      rir_disclosure?: string;
      calibrated_temperatures: {
        root: number;
        quality: number;
        bass: number;
        boundary: number;
      };
      files: {
        'model-manifest.json': PinnedFileSpec;
        'chord_vocab.json': PinnedFileSpec;
        'fretnet-int8.onnx': PinnedFileSpec;
        'fretnet-fp16.onnx': PinnedFileSpec;
        'fretnet-fp32.onnx': PinnedFileSpec;
      };
    }
  >;
}

const pins = rawPins as RawPinsJson;

export const PIN_SCHEMA_VERSION = pins.schema_version;
export const PIN_RFC = pins.rfc;
export const DEFAULT_PRODUCTION_TRACK: TrackId = pins.default_production_track;
export const DEFAULT_MODEL_PRECISION: ModelPrecision = 'int8';

export const DSP_CONTRACT: DspContractSpec = {
  windowName: pins.winning_dsp_contract.window_name,
  sampleRateHz: pins.winning_dsp_contract.sample_rate_hz,
  hopSizeSamples: pins.winning_dsp_contract.hop_size_samples,
  hopMs: pins.winning_dsp_contract.hop_ms,
  numCqtBins: pins.winning_dsp_contract.num_cqt_bins,
  binsPerOctave: pins.winning_dsp_contract.bins_per_octave,
  fminHz: pins.winning_dsp_contract.fmin_hz,
  vqtGamma: pins.winning_dsp_contract.vqt_gamma,
  asymmetryRho: pins.winning_dsp_contract.asymmetry_rho,
  windowLen: pins.winning_dsp_contract.window_len,
  lookahead: pins.winning_dsp_contract.lookahead,
  liveViterbiLagDefault: pins.winning_dsp_contract.live_viterbi_lag_default as ViterbiLag,
  groupDelayMs: pins.winning_dsp_contract.group_delay_ms,
  algorithmicLatencyLv2Ms: pins.winning_dsp_contract.algorithmic_latency_lv2_ms,
};

function mapTrack(id: TrackId): TrackPinSpec {
  const t = pins.tracks[id];
  return {
    id,
    role: t.role,
    license: t.license,
    btcFree: t.btc_free,
    repoId: t.repo_id,
    commitSha: t.hf_commit_sha,
    rirDisclosure: t.rir_disclosure,
    calibratedTemperatures: { ...t.calibrated_temperatures },
    files: {
      manifest: t.files['model-manifest.json'],
      vocab: t.files['chord_vocab.json'],
      int8: t.files['fretnet-int8.onnx'],
      fp16: t.files['fretnet-fp16.onnx'],
      fp32: t.files['fretnet-fp32.onnx'],
    },
  };
}

export const TRACK_PINS: Record<TrackId, TrackPinSpec> = {
  B: mapTrack('B'),
  A: mapTrack('A'),
};

export interface ResolvedModelPin {
  track: TrackPinSpec;
  precision: ModelPrecision;
  modelFile: PinnedFileSpec;
  manifestFile: PinnedFileSpec;
  cacheName: string;
}

export function getPinnedModelSpec(
  trackId: TrackId = DEFAULT_PRODUCTION_TRACK,
  precision: ModelPrecision = DEFAULT_MODEL_PRECISION
): ResolvedModelPin {
  const track = TRACK_PINS[trackId];
  if (!track) {
    throw new Error(`Unsupported FretCraft track: ${trackId}`);
  }
  const modelFile = precision === 'fp16' ? track.files.fp16 : track.files.int8;
  return {
    track,
    precision,
    modelFile,
    manifestFile: track.files.manifest,
    cacheName: `fretcraft-cdn-v1-${track.commitSha}`,
  };
}

export function isFullCommitSha(sha: string): boolean {
  return /^[0-9a-f]{40}$/i.test(sha);
}
