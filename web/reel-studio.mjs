// 1-Click "Watercolor-to-Quantum" Reel Studio: exports WebM/MP4 videos via native MediaRecorder
// and animated GIF89a files via a zero-dependency pure-JS median-cut + LZW encoder (100% CSP-safe).

// ---- Pure-JS Median-Cut Quantizer + GIF89a LZW Encoder ----------------------------------------
export function quantizeMedianCut(frames, maxColors = 256) {
  // Sample RGBA pixels across all frames (keeping total samples <= ~48,000 for crisp, fast quantization)
  const totalPixels = frames.reduce((s, f) => s + (f.length >> 2), 0);
  const stride = Math.max(1, Math.floor(totalPixels / 48000));
  const samples = [];
  for (const rgba of frames) {
    for (let p = 0; p < rgba.length; p += 4 * stride) {
      samples.push((rgba[p] << 16) | (rgba[p + 1] << 8) | rgba[p + 2]);
    }
  }
  if (!samples.length) samples.push(0xffffff);

  const makeBox = (arr) => {
    let rMin = 255, rMax = 0, gMin = 255, gMax = 0, bMin = 255, bMax = 0;
    for (let i = 0; i < arr.length; i++) {
      const c = arr[i], r = (c >> 16) & 255, g = (c >> 8) & 255, b = c & 255;
      if (r < rMin) rMin = r; if (r > rMax) rMax = r;
      if (g < gMin) gMin = g; if (g > gMax) gMax = g;
      if (b < bMin) bMin = b; if (b > bMax) bMax = b;
    }
    return { arr, rMin, rMax, gMin, gMax, bMin, bMax, span: Math.max(rMax - rMin, gMax - gMin, bMax - bMin) };
  };

  const boxes = [makeBox(samples)];
  while (boxes.length < maxColors) {
    let bestIdx = -1, bestScore = 0;
    for (let i = 0; i < boxes.length; i++) {
      const b = boxes[i];
      if (b.arr.length < 2 || b.span === 0) continue;
      const score = b.span * Math.log2(b.arr.length + 1);
      if (score > bestScore) { bestScore = score; bestIdx = i; }
    }
    if (bestIdx < 0) break;
    const box = boxes.splice(bestIdx, 1)[0];
    const rSpan = box.rMax - box.rMin, gSpan = box.gMax - box.gMin, bSpan = box.bMax - box.bMin;
    const shift = rSpan >= gSpan && rSpan >= bSpan ? 16 : (gSpan >= bSpan ? 8 : 0);
    box.arr.sort((a, b) => ((a >> shift) & 255) - ((b >> shift) & 255));
    const mid = box.arr.length >> 1;
    boxes.push(makeBox(box.arr.slice(0, mid)), makeBox(box.arr.slice(mid)));
  }

  const palette = new Uint8Array(256 * 3);
  const used = Math.min(256, boxes.length);
  for (let i = 0; i < used; i++) {
    const arr = boxes[i].arr;
    let sr = 0, sg = 0, sb = 0;
    for (let k = 0; k < arr.length; k++) {
      sr += (arr[k] >> 16) & 255;
      sg += (arr[k] >> 8) & 255;
      sb += arr[k] & 255;
    }
    const inv = 1 / (arr.length || 1);
    palette[3 * i] = Math.round(sr * inv);
    palette[3 * i + 1] = Math.round(sg * inv);
    palette[3 * i + 2] = Math.round(sb * inv);
  }
  return { palette, used };
}

function buildRgb555Lut(palette, used) {
  const lut = new Uint8Array(32768);
  for (let r5 = 0; r5 < 32; r5++) {
    const r = (r5 << 3) | (r5 >> 2);
    for (let g5 = 0; g5 < 32; g5++) {
      const g = (g5 << 3) | (g5 >> 2);
      for (let b5 = 0; b5 < 32; b5++) {
        const b = (b5 << 3) | (b5 >> 2);
        let best = 0, bestD = 1e9;
        for (let i = 0; i < used; i++) {
          const dr = r - palette[3 * i], dg = g - palette[3 * i + 1], db = b - palette[3 * i + 2];
          const d = dr * dr + dg * dg + db * db;
          if (d < bestD) { bestD = d; best = i; if (d === 0) break; }
        }
        lut[(r5 << 10) | (g5 << 5) | b5] = best;
      }
    }
  }
  return lut;
}

export function lzwEncode(indices, minCodeSize = 8) {
  const clearCode = 1 << minCodeSize;
  const eoiCode = clearCode + 1;
  const maxCode = 4096;
  const out = [];
  let bitBuf = 0, bitCount = 0;
  const emit = (code, size) => {
    bitBuf |= code << bitCount;
    bitCount += size;
    while (bitCount >= 8) {
      out.push(bitBuf & 0xff);
      bitBuf >>>= 8;
      bitCount -= 8;
    }
  };

  let codeSize = minCodeSize + 1;
  let nextCode = eoiCode + 1;
  // Open-addressing hash table (8192 slots) for fast O(1) prefix+pixel lookup with zero string allocation
  const HASH_SIZE = 8192, HASH_MASK = HASH_SIZE - 1;
  const htKeys = new Int32Array(HASH_SIZE).fill(-1);
  const htVals = new Int16Array(HASH_SIZE);
  const resetTable = () => {
    htKeys.fill(-1);
    codeSize = minCodeSize + 1;
    nextCode = eoiCode + 1;
  };

  emit(clearCode, codeSize);
  if (indices.length === 0) {
    emit(eoiCode, codeSize);
    if (bitCount > 0) out.push(bitBuf & 0xff);
    return new Uint8Array(out);
  }

  let prefix = indices[0];
  for (let i = 1; i < indices.length; i++) {
    const k = indices[i];
    const key = (prefix << 8) | k;
    let h = ((key * 2654435761) >>> 19) & HASH_MASK;
    let found = -1;
    while (htKeys[h] !== -1) {
      if (htKeys[h] === key) { found = htVals[h]; break; }
      h = (h + 1) & HASH_MASK;
    }
    if (found >= 0) {
      prefix = found;
    } else {
      emit(prefix, codeSize);
      if (nextCode < maxCode) {
        htKeys[h] = key;
        htVals[h] = nextCode;
        if (nextCode === (1 << codeSize) && codeSize < 12) codeSize++;
        nextCode++;
      } else {
        emit(clearCode, codeSize);
        resetTable();
      }
      prefix = k;
    }
  }
  emit(prefix, codeSize);
  emit(eoiCode, codeSize);
  if (bitCount > 0) out.push(bitBuf & 0xff);
  return new Uint8Array(out);
}

export function encodeGif89a(rgbaFrames, width, height, delayCs = 5) {
  if (!rgbaFrames?.length || !(width > 0) || !(height > 0)) {
    throw new Error('Cannot encode an empty GIF.');
  }
  const { palette, used } = quantizeMedianCut(rgbaFrames, 256);
  const lut = buildRgb555Lut(palette, used);
  const chunks = [];
  const push = (arr) => chunks.push(arr instanceof Uint8Array ? arr : new Uint8Array(arr));
  const u16 = (v) => [v & 0xff, (v >> 8) & 0xff];

  // Header + Logical Screen Descriptor (256-entry Global Color Table)
  push([0x47, 0x49, 0x46, 0x38, 0x39, 0x61]); // "GIF89a"
  push([...u16(width), ...u16(height), 0xf7, 0x00, 0x00]);
  push(palette);
  // NETSCAPE2.0 infinite loop extension
  push([0x21, 0xff, 0x0b, 0x4e, 0x45, 0x54, 0x53, 0x43, 0x41, 0x50, 0x45, 0x32, 0x2e, 0x30, 0x03, 0x01, 0x00, 0x00, 0x00]);

  const delay = Math.max(2, Math.min(65535, Math.round(delayCs)));
  const nPix = width * height;
  const idxBuf = new Uint8Array(nPix);

  for (const rgba of rgbaFrames) {
    for (let p = 0, q = 0; p < nPix; p++, q += 4) {
      idxBuf[p] = lut[((rgba[q] & 0xf8) << 7) | ((rgba[q + 1] & 0xf8) << 2) | (rgba[q + 2] >> 3)];
    }
    // Graphic Control Extension
    push([0x21, 0xf9, 0x04, 0x00, ...u16(delay), 0x00, 0x00]);
    // Image Descriptor
    push([0x2c, 0x00, 0x00, 0x00, 0x00, ...u16(width), ...u16(height), 0x00]);
    // LZW Image Data
    push([0x08]); // minCodeSize = 8
    const lzw = lzwEncode(idxBuf, 8);
    for (let off = 0; off < lzw.length; off += 255) {
      const len = Math.min(255, lzw.length - off);
      push([len]);
      push(lzw.subarray(off, off + len));
    }
    push([0x00]); // block terminator
  }
  push([0x3b]); // GIF trailer

  const totalLen = chunks.reduce((s, c) => s + c.length, 0);
  const out = new Uint8Array(totalLen);
  let pos = 0;
  for (const c of chunks) { out.set(c, pos); pos += c.length; }
  return out;
}

// ---- Video MIME Selection & Offscreen Compositor ----------------------------------------------
export function pickVideoMime() {
  if (typeof MediaRecorder === 'undefined') return null;
  const candidates = [
    ['video/mp4;codecs=avc1.42E01E', 'mp4'],
    ['video/mp4;codecs=avc1', 'mp4'],
    ['video/mp4', 'mp4'],
    ['video/webm;codecs=vp9', 'webm'],
    ['video/webm;codecs=vp8', 'webm'],
    ['video/webm', 'webm'],
  ];
  for (const [mime, ext] of candidates) {
    try { if (MediaRecorder.isTypeSupported(mime)) return { mime, ext }; } catch {}
  }
  return { mime: '', ext: 'webm' };
}

function drawTelemetryPill(ctx, w, h, text, dark) {
  if (!text) return;
  const fontSize = Math.max(11, Math.round(w * 0.0145));
  ctx.save();
  ctx.font = `600 ${fontSize}px "SFMono-Regular",Consolas,"Liberation Mono",monospace`;
  const tw = ctx.measureText(text).width;
  const padX = 11, dotR = 3.5;
  const bw = tw + padX * 2 + dotR * 2 + 7;
  const bh = Math.round(fontSize * 1.95);
  const x = 14, y = h - bh - 14;
  ctx.fillStyle = dark ? 'rgba(18,22,30,0.84)' : 'rgba(255,255,255,0.90)';
  ctx.strokeStyle = dark ? 'rgba(255,174,104,0.45)' : 'rgba(174,78,24,0.28)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x, y, bw, bh, bh / 2);
  else ctx.rect(x, y, bw, bh);
  ctx.fill(); ctx.stroke();
  ctx.fillStyle = dark ? '#ffae68' : '#ae4e18';
  ctx.beginPath(); ctx.arc(x + padX + dotR, y + bh / 2, dotR, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = dark ? '#eef2f7' : '#232830';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x + padX + dotR * 2 + 7, y + bh / 2 + 0.5);
  ctx.restore();
}

function drawEnergySparkline(ctx, w, h, energies, frameIdx, dark) {
  if (!energies?.length || energies.length < 2) return;
  const cw = Math.min(200, Math.round(w * 0.25));
  const ch = 56;
  const x = w - cw - 14, y = h - ch - 14;
  let lo = Infinity, hi = -Infinity;
  for (const e of energies) if (Number.isFinite(e)) { if (e < lo) lo = e; if (e > hi) hi = e; }
  if (!Number.isFinite(lo)) return;
  const span = Math.max(1e-6, hi - lo);
  ctx.save();
  ctx.fillStyle = dark ? 'rgba(18,22,30,0.84)' : 'rgba(255,255,255,0.90)';
  ctx.strokeStyle = dark ? 'rgba(148,163,184,0.35)' : 'rgba(203,213,225,0.85)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x, y, cw, ch, 8);
  else ctx.rect(x, y, cw, ch);
  ctx.fill(); ctx.stroke();

  const px0 = x + 10, py0 = y + 18, pw = cw - 20, ph = ch - 26;
  ctx.font = '600 9.5px "SFMono-Regular",Consolas,monospace';
  ctx.fillStyle = dark ? '#cbd5e1' : '#475569';
  const curE = energies[Math.min(energies.length - 1, Math.max(0, frameIdx))];
  const relKcal = (curE - lo) * 23.06054783;
  ctx.fillText(`ΔE +${relKcal.toFixed(1)} kcal/mol`, px0, y + 12);

  ctx.strokeStyle = dark ? '#ffae68' : '#ae4e18';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let i = 0; i < energies.length; i++) {
    const sx = px0 + (i / (energies.length - 1)) * pw;
    const sy = py0 + ph - ((energies[i] - lo) / span) * ph;
    if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
  }
  ctx.stroke();

  const fi = Math.min(energies.length - 1, Math.max(0, frameIdx));
  const dotX = px0 + (fi / (energies.length - 1)) * pw;
  const dotY = py0 + ph - ((energies[fi] - lo) / span) * ph;
  ctx.fillStyle = dark ? '#fde68a' : '#9a3412';
  ctx.beginPath(); ctx.arc(dotX, dotY, 3.2, 0, Math.PI * 2); ctx.fill();
  ctx.restore();
}

export function compositeViewportFrame(compCtx, width, height, { scene, pillText = '', dark = false, energies = null, frameIdx = 0 }) {
  scene.paintToContext(compCtx, width, height);
  if (pillText) drawTelemetryPill(compCtx, width, height, pillText, dark);
  if (energies?.length > 1) drawEnergySparkline(compCtx, width, height, energies, frameIdx, dark);
}

// Compute crisp target export dimensions preserving canvas aspect ratio.
export function exportDimensions(canvas, format) {
  const srcW = canvas.width || canvas.clientWidth || 800;
  const srcH = canvas.height || canvas.clientHeight || 500;
  const maxW = format === 'gif' ? 600 : 1280;
  const scale = Math.min(1, maxW / srcW);
  const w = Math.max(160, Math.round((srcW * scale) / 2) * 2);
  const h = Math.max(120, Math.round((srcH * scale) / 2) * 2);
  return { width: w, height: h };
}

// Deterministic frame-by-frame exporter for presets: 'reveal', 'turntable', 'trajectory'.
// Supports both GIF89a and WebM/MP4 via MediaRecorder.
export async function exportDeterministicReel({
  preset,
  format,
  canvas,
  scene,
  frameCount = 0,
  setFrame = null,
  energies = null,
  ensureDrawStyle = null,
  pillText = '',
  dark = false,
  onProgress = () => {},
  signal = null,
}) {
  const { width, height } = exportDimensions(canvas, format);
  const comp = canvas.ownerDocument.createElement('canvas');
  comp.width = width;
  comp.height = height;
  const compCtx = comp.getContext('2d', { willReadFrequently: format === 'gif' });
  const fps = format === 'gif' ? 20 : 30;
  const savedCam = scene.getCameraState();

  const plan = [];
  if (preset === 'reveal') {
    ensureDrawStyle?.();
    const drawSteps = Math.round(fps * 1.8);
    const holdSteps = Math.round(fps * 0.35);
    const postSteps = frameCount > 1 ? Math.min(Math.round(fps * 3.0), Math.max(30, frameCount)) : Math.round(fps * 2.6);
    for (let i = 0; i < drawSteps; i++) {
      const t = i / Math.max(1, drawSteps - 1);
      plan.push({ phase: 'draw', sketch: Math.min(1, t / 0.55), wash: Math.max(0, Math.min(1, (t - 0.18) / 0.64)) });
    }
    for (let i = 0; i < holdSteps; i++) plan.push({ phase: 'hold' });
    if (frameCount > 1 && setFrame) {
      for (let i = 0; i < postSteps; i++) {
        const fi = Math.round((i / Math.max(1, postSteps - 1)) * (frameCount - 1));
        plan.push({ phase: 'traj', frameIdx: fi, dYaw: (2 * Math.PI * 0.25) / postSteps });
      }
    } else {
      for (let i = 0; i < postSteps; i++) {
        plan.push({ phase: 'orbit', dYaw: (2 * Math.PI) / postSteps });
      }
    }
  } else if (preset === 'turntable') {
    const steps = Math.round(fps * 4.0);
    for (let i = 0; i < steps; i++) plan.push({ phase: 'orbit', dYaw: (2 * Math.PI) / steps });
  } else if (preset === 'trajectory') {
    if (frameCount < 2 || !setFrame) throw new Error('Load or run a multi-frame trajectory first.');
    const steps = Math.min(format === 'gif' ? 90 : 120, Math.max(frameCount, 24));
    for (let i = 0; i < steps; i++) {
      const fi = Math.round((i / Math.max(1, steps - 1)) * (frameCount - 1));
      plan.push({ phase: 'traj', frameIdx: fi, dYaw: 0 });
    }
  } else {
    throw new Error('Unknown reel preset: ' + preset);
  }

  const checkAbort = () => {
    if (signal?.aborted) throw new DOMException('Export cancelled.', 'AbortError');
  };

  const applyStep = (st) => {
    if (st.phase === 'draw') {
      scene.setDrawProgress(st.sketch, st.wash);
    } else if (st.phase === 'hold') {
      scene.setDrawProgress(null);
    } else if (st.phase === 'orbit') {
      scene.setDrawProgress(null);
      scene.orbitBy(st.dYaw, 0, true);
    } else if (st.phase === 'traj') {
      scene.setDrawProgress(null);
      if (st.dYaw) scene.orbitBy(st.dYaw, 0, false);
      setFrame?.(st.frameIdx);
    }
  };

  try {
    if (format === 'gif') {
      const rgbaFrames = [];
      for (let i = 0; i < plan.length; i++) {
        checkAbort();
        applyStep(plan[i]);
        compositeViewportFrame(compCtx, width, height, {
          scene, pillText, dark,
          energies: preset === 'trajectory' ? energies : null,
          frameIdx: plan[i].frameIdx ?? 0,
        });
        rgbaFrames.push(new Uint8Array(compCtx.getImageData(0, 0, width, height).data));
        onProgress((i + 1) / (plan.length + 8), `Capturing frame ${i + 1} / ${plan.length}…`);
        if (i % 4 === 0) await new Promise(r => setTimeout(r, 0));
      }
      checkAbort();
      onProgress(0.92, 'Encoding GIF89a palette & LZW…');
      await new Promise(r => setTimeout(r, 10));
      const bytes = encodeGif89a(rgbaFrames, width, height, Math.round(100 / fps));
      onProgress(1, 'Done');
      return { blob: new Blob([bytes], { type: 'image/gif' }), ext: 'gif', mime: 'image/gif' };
    }

    const mimeInfo = pickVideoMime();
    if (!mimeInfo || typeof comp.captureStream !== 'function') {
      throw new Error('Video recording (MediaRecorder) is unavailable in this browser — export as Animated GIF instead.');
    }
    const stream = comp.captureStream(fps);
    const recorder = new MediaRecorder(stream, {
      ...(mimeInfo.mime ? { mimeType: mimeInfo.mime } : {}),
      videoBitsPerSecond: 6_000_000,
    });
    const chunks = [];
    recorder.ondataavailable = (e) => { if (e.data?.size) chunks.push(e.data); };
    const stopped = new Promise((resolve, reject) => {
      recorder.onstop = () => resolve();
      recorder.onerror = (e) => reject(e.error || new Error('Video recording failed.'));
    });
    stopped.catch(() => {});
    recorder.start(250);
    const frameMs = 1000 / fps;
    try {
      for (let i = 0; i < plan.length; i++) {
        checkAbort();
        const t0 = performance.now();
        applyStep(plan[i]);
        compositeViewportFrame(compCtx, width, height, {
          scene, pillText, dark,
          energies: preset === 'trajectory' ? energies : null,
          frameIdx: plan[i].frameIdx ?? 0,
        });
        onProgress((i + 1) / plan.length, `Recording frame ${i + 1} / ${plan.length}…`);
        const wait = Math.max(0, frameMs - (performance.now() - t0));
        await new Promise(r => setTimeout(r, wait));
      }
    } finally {
      if (recorder.state !== 'inactive') recorder.stop();
      stream.getTracks().forEach(t => t.stop());
    }
    await stopped;
    checkAbort();
    const mime = mimeInfo.mime || 'video/webm';
    return { blob: new Blob(chunks, { type: mime }), ext: mimeInfo.ext, mime };
  } finally {
    scene.setDrawProgress(null);
    scene.setCameraState(savedCam, true);
  }
}

// Real-time live action capture (while running MD, tugging atoms, or flipping dispersion/E-field).
export function startLiveReelCapture({ canvas, scene, format, pillText = '', getDark = () => false, onTick = () => {} }) {
  const { width, height } = exportDimensions(canvas, format);
  const comp = canvas.ownerDocument.createElement('canvas');
  comp.width = width;
  comp.height = height;
  const compCtx = comp.getContext('2d', { willReadFrequently: format === 'gif' });
  const fps = format === 'gif' ? 12 : 30;
  const startedAt = performance.now();
  let stopped = false;
  let rafId = 0;
  let timerId = 0;

  if (format === 'gif') {
    const frames = [];
    const maxFrames = 180; // up to 15 s at 12 fps
    const sample = () => {
      if (stopped) return;
      compositeViewportFrame(compCtx, width, height, { scene, pillText, dark: getDark() });
      frames.push(new Uint8Array(compCtx.getImageData(0, 0, width, height).data));
      onTick((performance.now() - startedAt) / 1000, frames.length);
      if (frames.length < maxFrames) timerId = setTimeout(sample, Math.round(1000 / fps));
    };
    sample();
    return {
      async stop() {
        stopped = true;
        clearTimeout(timerId);
        const bytes = encodeGif89a(frames, width, height, Math.round(100 / fps));
        return { blob: new Blob([bytes], { type: 'image/gif' }), ext: 'gif', mime: 'image/gif' };
      },
    };
  }

  const mimeInfo = pickVideoMime();
  if (!mimeInfo || typeof comp.captureStream !== 'function') {
    throw new Error('Video recording (MediaRecorder) is unavailable in this browser — choose Animated GIF instead.');
  }
  const stream = comp.captureStream(fps);
  let recorder;
  try {
    recorder = new MediaRecorder(stream, {
      ...(mimeInfo.mime ? { mimeType: mimeInfo.mime } : {}),
      videoBitsPerSecond: 6_000_000,
    });
  } catch (err) {
    stream.getTracks().forEach(t => t.stop());
    throw err;
  }
  const chunks = [];
  recorder.ondataavailable = (e) => { if (e.data?.size) chunks.push(e.data); };
  const donePromise = new Promise((resolve, reject) => {
    recorder.onstop = () => resolve();
    recorder.onerror = (e) => reject(e.error || new Error('Video recording failed.'));
  });
  donePromise.catch(() => {});
  try {
    recorder.start(250);
  } catch (err) {
    stream.getTracks().forEach(t => t.stop());
    throw err;
  }
  let frameCount = 0;
  const loop = () => {
    if (stopped) return;
    compositeViewportFrame(compCtx, width, height, { scene, pillText, dark: getDark() });
    frameCount++;
    onTick((performance.now() - startedAt) / 1000, frameCount);
    rafId = requestAnimationFrame(loop);
  };
  loop();

  return {
    async stop() {
      stopped = true;
      cancelAnimationFrame(rafId);
      if (recorder.state !== 'inactive') recorder.stop();
      stream.getTracks().forEach(t => t.stop());
      await donePromise;
      const mime = mimeInfo.mime || 'video/webm';
      return { blob: new Blob(chunks, { type: mime }), ext: mimeInfo.ext, mime };
    },
  };
}
