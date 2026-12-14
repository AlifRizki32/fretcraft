/**
 * FretCraft v1.2 AudioWorkletProcessor — Raw Mono PCM Capture + Real-Time VU Meter.
 *
 * Captures uncolored microphone PCM (getUserMedia with AEC/NS/AGC=false) in low-latency
 * 512-sample chunks (~10.67 ms at 48 kHz, aligned with rubato SincFixedIn chunk_size=512)
 * and transfers the underlying ArrayBuffer to the main thread / Dedicated Module Worker.
 */
class FretCraftPcmCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.chunkSize = Math.max(128, Number(opts.chunkSize) || 512);
    this.buffer = new Float32Array(this.chunkSize);
    this.writeIndex = 0;
    this.sumSq = 0;
    this.peak = 0;
    this.clipped = false;
    this.active = true;

    this.port.onmessage = (event) => {
      if (event.data && event.data.type === 'stop') {
        this.active = false;
      }
    };
  }

  process(inputs) {
    if (!this.active) {
      return false;
    }
    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }

    const ch0 = input[0];
    if (!ch0 || ch0.length === 0) {
      return true;
    }
    const ch1 = input.length > 1 ? input[1] : null;
    const len = ch0.length;

    // Select dominant mono channel if secondary channel is silent (e.g., 1-input USB interface)
    // to prevent -6 dB SNR loss from averaging `0.5 * (ch0 + 0)` (`RFC-0009`).
    let mixMode = 0; // 0 = ch0 only, 1 = ch1 only, 2 = balanced average
    if (ch1 && ch1.length === len) {
      let e0 = 0;
      let e1 = 0;
      for (let i = 0; i < len; i++) {
        e0 += ch0[i] * ch0[i];
        e1 += ch1[i] * ch1[i];
      }
      if (e1 < 0.01 * e0) {
        mixMode = 0;
      } else if (e0 < 0.01 * e1) {
        mixMode = 1;
      } else {
        mixMode = 2;
      }
    }

    for (let i = 0; i < len; i++) {
      const sample =
        mixMode === 2 ? 0.5 * (ch0[i] + ch1[i]) : mixMode === 1 ? ch1[i] : ch0[i];
      this.buffer[this.writeIndex++] = sample;
      this.sumSq += sample * sample;
      const absVal = Math.abs(sample);
      if (absVal > this.peak) {
        this.peak = absVal;
      }
      if (absVal >= 0.99) {
        this.clipped = true;
      }

      if (this.writeIndex >= this.chunkSize) {
        const rms = Math.sqrt(this.sumSq / this.chunkSize);
        const dbfs = rms > 1e-7 ? 20 * Math.log10(rms) : -120;
        const out = this.buffer;
        this.port.postMessage(
          {
            type: 'pcm',
            samples: out,
            rms,
            peak: this.peak,
            dbfs,
            clipped: this.clipped,
            captureTimeSec: currentTime,
          },
          [out.buffer]
        );
        this.buffer = new Float32Array(this.chunkSize);
        this.writeIndex = 0;
        this.sumSq = 0;
        this.peak = 0;
        this.clipped = false;
      }
    }

    return true;
  }
}

registerProcessor('fretcraft-pcm-capture', FretCraftPcmCaptureProcessor);
