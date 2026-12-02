class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.blockSize = Math.ceil(sampleRate / 50);
    this.block = new Float32Array(this.blockSize);
    this.written = 0;
    this.finished = false;
    this.port.onmessage = (event) => {
      if (event.data !== 'finish' || this.finished) return;
      this.finished = true;
      if (this.written !== 0) {
        this.port.postMessage(this.block.subarray(0, this.written), [this.block.buffer]);
      }
      this.port.postMessage(null);
    };
  }

  process(inputs) {
    if (this.finished) return false;
    const mono = inputs[0]?.[0];
    if (!mono) return true;
    for (let read = 0; read < mono.length;) {
      const count = Math.min(this.block.length - this.written, mono.length - read);
      this.block.set(mono.subarray(read, read + count), this.written);
      read += count;
      this.written += count;
      if (this.written === this.block.length) {
        this.port.postMessage(this.block, [this.block.buffer]);
        this.block = new Float32Array(this.blockSize);
        this.written = 0;
      }
    }
    return true;
  }
}

registerProcessor('assistvoxflow-capture', CaptureProcessor);
