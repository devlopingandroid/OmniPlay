/* AudioWorkletProcessor that streams mono 16 kHz PCM16 LE chunks with continuity. */

class Pcm16CaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.targetSampleRate = opts.targetSampleRate || 16000;
    this.chunkSamples = opts.chunkSamples || 1024;
    this.sourceSampleRate = sampleRate;
    this.step = this.sourceSampleRate / this.targetSampleRate;

    this.muted = false;
    this.phase = 0;
    this.prevSample = 0;
    this.hasPrev = false;

    this.outBuffer = new Int16Array(this.chunkSamples);
    this.outIndex = 0;

    this.port.onmessage = (event) => {
      if (event.data && event.data.type === "set_muted") {
        this.muted = Boolean(event.data.muted);
        if (this.muted) {
          this.outIndex = 0;
        }
      }
    };
  }

  _emitChunk(rms) {
    const copy = new Int16Array(this.outIndex);
    copy.set(this.outBuffer.subarray(0, this.outIndex));
    this.port.postMessage(
      {
        type: "audio",
        pcmBuffer: copy.buffer,
        rms,
      },
      [copy.buffer]
    );
    this.outIndex = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || !input[0] || input[0].length === 0) {
      return true;
    }

    const channel = input[0];

    // Compute input RMS for lightweight activity visualization even when muted.
    let sumSq = 0;
    for (let i = 0; i < channel.length; i += 1) {
      const s = channel[i];
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / channel.length);

    if (this.muted) {
      this.prevSample = channel[channel.length - 1];
      this.hasPrev = true;
      this.port.postMessage({ type: "level", rms: 0 });
      return true;
    }

    if (this.sourceSampleRate === this.targetSampleRate) {
      for (let i = 0; i < channel.length; i += 1) {
        const clamped = Math.max(-1, Math.min(1, channel[i]));
        this.outBuffer[this.outIndex++] = clamped < 0 ? clamped * 32768 : clamped * 32767;
        if (this.outIndex >= this.chunkSamples) {
          this._emitChunk(rms);
        }
      }
      return true;
    }

    // Streaming anti-aliased resampling preserving phase continuity across quanta.
    if (!this.hasPrev) {
      this.prevSample = channel[0];
      this.hasPrev = true;
    }

    // Virtual signal index 0 = prevSample, indices 1..N = channel[0..N-1].
    const totalLen = channel.length + 1;
    const halfTap = this.step > 1.5 ? Math.floor(this.step * 0.5) : 0;
    while (this.phase < totalLen - 1) {
      const idx = Math.floor(this.phase);
      let sample;
      if (halfTap > 0) {
        const lo = Math.max(0, idx - halfTap);
        const hi = Math.min(totalLen - 1, idx + halfTap);
        let acc = 0;
        for (let k = lo; k <= hi; k += 1) {
          acc += k === 0 ? this.prevSample : channel[k - 1];
        }
        sample = acc / (hi - lo + 1);
      } else {
        const frac = this.phase - idx;
        const s0 = idx === 0 ? this.prevSample : channel[idx - 1];
        const s1 = channel[idx];
        sample = s0 + (s1 - s0) * frac;
      }
      const clamped = Math.max(-1, Math.min(1, sample));
      this.outBuffer[this.outIndex++] = clamped < 0 ? clamped * 32768 : clamped * 32767;

      if (this.outIndex >= this.chunkSamples) {
        this._emitChunk(rms);
      }
      this.phase += this.step;
    }

    this.phase -= channel.length;
    this.prevSample = channel[channel.length - 1];
    return true;
  }
}

registerProcessor("pcm16-capture-processor", Pcm16CaptureProcessor);
