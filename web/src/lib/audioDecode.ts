/**
 * Browser-side audio file decoder (`WAV`, `MP3`, `OGG`, `M4A`) producing mono PCM Float32Array
 * at a rubato-supported sample rate (`48_000`, `44_100`, or `22_050` Hz) plus waveform overview peaks.
 */

export interface DecodedStudioAudio {
  monoSamples: Float32Array;
  sampleRate: number;
  durationSec: number;
  audioBuffer: AudioBuffer;
  waveformPeaks: Float32Array;
}

const SUPPORTED_CORE_RATES = new Set([22050, 44100, 48000]);

export function mixAudioBufferToMono(audioBuffer: AudioBuffer): Float32Array {
  const numChannels = audioBuffer.numberOfChannels;
  const len = audioBuffer.length;
  if (numChannels <= 1) {
    return new Float32Array(audioBuffer.getChannelData(0));
  }
  const mono = new Float32Array(len);
  const scale = 1.0 / numChannels;
  for (let ch = 0; ch < numChannels; ch++) {
    const data = audioBuffer.getChannelData(ch);
    for (let i = 0; i < len; i++) {
      mono[i] += data[i] * scale;
    }
  }
  return mono;
}

export function computeWaveformPeaks(samples: Float32Array, numBars = 360): Float32Array {
  const peaks = new Float32Array(numBars);
  if (samples.length === 0) return peaks;
  const step = samples.length / numBars;
  for (let i = 0; i < numBars; i++) {
    const start = Math.floor(i * step);
    const end = Math.min(samples.length, Math.max(start + 1, Math.floor((i + 1) * step)));
    let maxAbs = 0;
    for (let j = start; j < end; j++) {
      const v = Math.abs(samples[j]);
      if (v > maxAbs) maxAbs = v;
    }
    peaks[i] = maxAbs;
  }
  return peaks;
}

export async function decodeAudioFileInBrowser(file: File): Promise<DecodedStudioAudio> {
  const arrayBuffer = await file.arrayBuffer();
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtx) {
    throw new Error('Web Audio API is unavailable in this browser.');
  }

  let ctx: AudioContext;
  try {
    ctx = new AudioCtx({ sampleRate: 48000 });
  } catch {
    ctx = new AudioCtx();
  }

  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    let mono = mixAudioBufferToMono(decoded);
    let sampleRate = decoded.sampleRate;

    // Fallback for exotic hardware rates (e.g. 96 kHz / 32 kHz) -> normalize to 48 kHz so
    // `crates/fretcraft-core::resample.rs` (`rubato SincFixedIn`, `sinc_len=64`) performs exact 48k -> 22.05k.
    if (!SUPPORTED_CORE_RATES.has(sampleRate)) {
      const targetSr = 48000;
      const targetLen = Math.max(1, Math.ceil(decoded.duration * targetSr));
      const offline = new OfflineAudioContext(1, targetLen, targetSr);
      const src = offline.createBufferSource();
      src.buffer = decoded;
      src.connect(offline.destination);
      src.start(0);
      const rendered = await offline.startRendering();
      mono = new Float32Array(rendered.getChannelData(0));
      sampleRate = targetSr;
    }

    const waveformPeaks = computeWaveformPeaks(mono, 360);
    return {
      monoSamples: mono,
      sampleRate,
      durationSec: decoded.duration,
      audioBuffer: decoded,
      waveformPeaks,
    };
  } finally {
    await ctx.close().catch(() => {});
  }
}
