// SO3LR Speedtest (?bench=1): converged steady-state WebGPU (GPU) and WebAssembly SIMD (CPU)
// speedtest reporting s/atom/step (mean ± std & CV % across 3 adaptive blocks), ms/step, ns/day,
// hardware leaderboard, PNG export, and GitHub Issue submission.

export const BENCHMARK_SYSTEMS = [
  {
    id: 'ala15_folded',
    label: 'Ala15',
    subtitle: '162 atoms · Isolated · Tauri-M',
    atoms: 162,
    periodic: false,
    minWarmupSteps: 80,
  },
  {
    id: 'water-box-501',
    label: 'Water',
    subtitle: '501 atoms · Periodic PME · Tauri-M',
    atoms: 501,
    periodic: true,
    minWarmupSteps: 60,
  },
  {
    id: 'chignolin-water-1514',
    label: 'Chignolin in water',
    subtitle: '1,514 atoms · Periodic PME · Tauri-M',
    atoms: 1514,
    periodic: true,
    minWarmupSteps: 40,
  },
];

export const CPU_BENCHMARK_SYSTEMS = [
  {
    id: 'aspirin',
    label: 'Aspirin',
    subtitle: '21 atoms · Isolated · Tauri-M',
    atoms: 21,
    periodic: false,
    minWarmupSteps: 12,
  },
  {
    id: 'ala4',
    label: 'Ala4',
    subtitle: '42 atoms · Isolated · Tauri-M',
    atoms: 42,
    periodic: false,
    minWarmupSteps: 8,
  },
  {
    id: 'ala15_folded',
    label: 'Ala15',
    subtitle: '162 atoms · Isolated · Tauri-M',
    atoms: 162,
    periodic: false,
    minWarmupSteps: 4,
  },
];

export const BENCHMARK_CONFIG = {
  primeSteps: 8,
  warmupTargetMs: 250,
  blocks: 3,
  blockTargetMs: 900,
  minBlockSteps: 120,
  maxBlockSteps: 6000,
  convergedCvPct: 5.0,
};

export const CPU_BENCHMARK_CONFIG = {
  warmupMinSteps: 4,
  warmupTargetMs: 250,
  blocks: 3,
  blockTargetMs: 750,
  minBlockSteps: 4,
  maxBlockSteps: 2000,
  convergedCvPct: 5.0,
};

// Verified baselines in s/atom/step (lower = faster; 3-system average on each mode's own suite).
export const REFERENCE_HARDWARE = [
  { name: 'Apple M5 Pro (16-core · Chrome WebGPU · measured)', sPerAtomStep: 1.21e-6, kind: 'ref' },
];

export const CPU_REFERENCE_HARDWARE = [
  { name: 'Apple M5 Pro CPU (1 WASM thread · Chrome · measured)', sPerAtomStep: 8.17e-5, kind: 'ref' },
];

export function systemsForMode(mode = 'gpu') {
  return mode === 'cpu' ? CPU_BENCHMARK_SYSTEMS : BENCHMARK_SYSTEMS;
}

export function detectCpuLabel(fallbackRenderer = null) {
  const cores = typeof navigator !== 'undefined' && Number.isFinite(navigator.hardwareConcurrency)
    ? navigator.hardwareConcurrency
    : null;
  if (fallbackRenderer && /^Apple M\d/i.test(fallbackRenderer)) {
    return fallbackRenderer;
  }
  return cores ? `${cores}-core CPU` : 'Browser CPU';
}

export const LEADERBOARD_ISSUES_URL = 'https://github.com/so3lr/gui/issues/new';

const GENERIC_GPU_RE = /^(apple(\s+(gpu|metal[-\s]?\d+|common[-\s]?\d+))?|webgpu(\s+(gpu|device))?|metal[-\s]?\d+|common[-\s]?\d+|gpu|unknown)$/i;

export function isGenericAdapterName(name) {
  const s = String(name || '').trim();
  return !s || GENERIC_GPU_RE.test(s);
}

// Best-effort exact GPU lookup via WebGL debug renderer when WebGPU masks Apple Silicon to "metal-3".
// Cached once per session so repeated UI updates / keystrokes never churn WebGL2 contexts.
let cachedWebGLRenderer = undefined;
export function detectWebGLRendererName() {
  if (cachedWebGLRenderer !== undefined) return cachedWebGLRenderer;
  if (typeof document === 'undefined') {
    cachedWebGLRenderer = null;
    return null;
  }
  try {
    const cv = document.createElement('canvas');
    cv.width = 1; cv.height = 1;
    const gl = cv.getContext('webgl2') || cv.getContext('webgl');
    if (!gl) { cachedWebGLRenderer = null; return null; }
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const raw = ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || '') : '';
    gl.getExtension('WEBGL_lose_context')?.loseContext?.();
    if (!raw || /swiftshader|llvmpipe|software/i.test(raw)) { cachedWebGLRenderer = null; return null; }
    // Parse "ANGLE (Apple, ANGLE Metal Renderer: Apple M5 Pro, Unspecified Version)" -> "Apple M5 Pro"
    const mMetal = raw.match(/Metal Renderer:\s*([^,)]+)/i);
    const cleaned = (mMetal ? mMetal[1] : raw.replace(/^ANGLE\s*\([^,]*,\s*/i, '').replace(/,?\s*Direct3D.*$|\s*OpenGL.*$|\s*Unspecified Version.*$/i, '').replace(/\)\s*$/, '')).trim();
    cachedWebGLRenderer = cleaned && !isGenericAdapterName(cleaned) ? cleaned : null;
    return cachedWebGLRenderer;
  } catch {
    cachedWebGLRenderer = null;
    return null;
  }
}

export function formatAdapterName(info, fallbackRenderer = null) {
  if (!info || typeof info !== 'object') {
    return fallbackRenderer && !isGenericAdapterName(fallbackRenderer) ? fallbackRenderer : 'WebGPU Device';
  }
  const desc = String(info.description || '').trim();
  const dev = String(info.device || '').trim();
  const vendor = String(info.vendor || '').trim();
  const arch = String(info.architecture || '').trim();
  if (desc && desc.length >= 4 && !isGenericAdapterName(desc)) return desc;
  if (fallbackRenderer && !isGenericAdapterName(fallbackRenderer)) return fallbackRenderer;
  const parts = [vendor, dev || arch].filter(Boolean).map(s => s.charAt(0).toUpperCase() + s.slice(1));
  return parts.length ? parts.join(' ') : 'WebGPU GPU';
}

export function formatPace(sPerAtomStep, digits = 2) {
  if (!Number.isFinite(sPerAtomStep) || sPerAtomStep <= 0) return '—';
  return sPerAtomStep.toExponential(digits).replace('e+', 'e');
}

export function formatPaceWithCv(mean, cvPct) {
  if (!Number.isFinite(mean) || mean <= 0) return '—';
  const base = formatPace(mean, 2);
  if (!Number.isFinite(cvPct)) return base;
  return `${base} ± ${cvPct.toFixed(1)}%`;
}

export function formatNsPerDay(nsPerDay) {
  if (!Number.isFinite(nsPerDay) || nsPerDay <= 0) return '—';
  if (nsPerDay >= 100) return nsPerDay.toFixed(1);
  return nsPerDay.toFixed(2);
}

export function chooseBlockSteps(msPerStep, cfg = BENCHMARK_CONFIG) {
  const minSteps = cfg?.minBlockSteps ?? BENCHMARK_CONFIG.minBlockSteps;
  const maxSteps = cfg?.maxBlockSteps ?? BENCHMARK_CONFIG.maxBlockSteps;
  const targetMs = cfg?.blockTargetMs ?? BENCHMARK_CONFIG.blockTargetMs;
  if (!Number.isFinite(msPerStep) || msPerStep <= 0) return minSteps;
  const raw = Math.round(targetMs / msPerStep);
  return Math.max(minSteps, Math.min(maxSteps, raw));
}

export function computeBlockStats(blockList, atoms, cfg = BENCHMARK_CONFIG) {
  const valid = (Array.isArray(blockList) ? blockList : [])
    .filter(b => b && Number.isFinite(b.steps) && b.steps > 0 && Number.isFinite(b.elapsedMs) && b.elapsedMs > 0);
  if (!valid.length || !(atoms > 0)) {
    return {
      blocks: 0,
      stepsPerBlock: 0,
      totalSteps: 0,
      totalElapsedMs: 0,
      sPerAtomStep: NaN,
      stdSPerAtomStep: NaN,
      cvPct: NaN,
      converged: false,
      msPerStep: NaN,
      stdMsPerStep: NaN,
      nsPerDay: NaN,
      blockSPerAtomStep: [],
    };
  }
  const paces = valid.map(b => (b.elapsedMs / 1000) / (atoms * b.steps));
  const k = paces.length;
  const mean = paces.reduce((acc, v) => acc + v, 0) / k;
  const variance = k > 1
    ? paces.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / (k - 1)
    : 0;
  const std = Math.sqrt(Math.max(0, variance));
  const cvPct = mean > 0 ? (100 * std) / mean : 0;
  const cvLimit = cfg?.convergedCvPct ?? BENCHMARK_CONFIG.convergedCvPct;
  const msPerStep = mean * atoms * 1000;
  const stdMsPerStep = std * atoms * 1000;
  const nsPerDay = msPerStep > 0 ? 86.4 / msPerStep : NaN;
  const totalSteps = valid.reduce((acc, b) => acc + b.steps, 0);
  const totalElapsedMs = valid.reduce((acc, b) => acc + b.elapsedMs, 0);
  return {
    blocks: k,
    stepsPerBlock: Math.round(totalSteps / k),
    totalSteps,
    totalElapsedMs,
    sPerAtomStep: mean,
    stdSPerAtomStep: std,
    cvPct,
    converged: k >= 2 && cvPct <= cvLimit,
    msPerStep,
    stdMsPerStep,
    nsPerDay,
    blockSPerAtomStep: paces,
  };
}

export function summarizeBenchmark(results) {
  const valid = (results || []).filter(r => r && Number.isFinite(r.sPerAtomStep) && r.sPerAtomStep > 0);
  if (!valid.length) {
    return {
      bestSPerAtomStep: NaN,
      geoMeanSPerAtomStep: NaN,
      meanCvPct: NaN,
      allConverged: false,
    };
  }
  const bestSPerAtomStep = Math.min(...valid.map(r => r.sPerAtomStep));
  const geoMeanSPerAtomStep = Math.exp(valid.reduce((s, r) => s + Math.log(r.sPerAtomStep), 0) / valid.length);
  const cvs = valid.map(r => r.cvPct).filter(Number.isFinite);
  const meanCvPct = cvs.length ? cvs.reduce((a, b) => a + b, 0) / cvs.length : NaN;
  return {
    bestSPerAtomStep,
    geoMeanSPerAtomStep,
    meanCvPct,
    allConverged: valid.every(r => Boolean(r.converged)),
  };
}

export function detectClientEnv(nav = typeof navigator !== 'undefined' ? navigator : null) {
  const ua = String(nav?.userAgent || '');
  const plat = String(nav?.userAgentData?.platform || nav?.platform || '');
  let browser = 'Unknown';
  const mEdge = ua.match(/Edg\/(\d+)/);
  const mChrome = ua.match(/Chrome\/(\d+)/);
  const mFirefox = ua.match(/Firefox\/(\d+)/);
  const mSafari = ua.match(/Version\/(\d+(?:\.\d+)?).*Safari/);
  if (mEdge) browser = `Edge ${mEdge[1]}`;
  else if (mChrome) browser = `Chrome ${mChrome[1]}`;
  else if (mFirefox) browser = `Firefox ${mFirefox[1]}`;
  else if (mSafari) browser = `Safari ${mSafari[1]}`;

  let os = 'Unknown';
  const src = `${plat} ${ua}`;
  if (/iPhone|iPad|iPod/i.test(src)) os = 'iOS';
  else if (/Android/i.test(src)) os = 'Android';
  else if (/CrOS/i.test(src)) os = 'ChromeOS';
  else if (/Mac|macOS/i.test(src)) os = 'macOS';
  else if (/Win/i.test(src)) os = 'Windows';
  else if (/Linux/i.test(src)) os = 'Linux';
  return { browser, os };
}

export function formatScoreForSocial({ gpuName, results, summary, mode = 'gpu' }) {
  const backendLabel = mode === 'cpu' ? 'CPU WASM (1 thread)' : 'WebGPU';
  const lines = [
    `SO3LR Tauri-M ${backendLabel} Speedtest — ${gpuName}`,
    '',
  ];
  for (const r of results) {
    if (!r || r.error || !Number.isFinite(r.sPerAtomStep)) continue;
    const conv = Number.isFinite(r.cvPct) ? ` ± ${r.cvPct.toFixed(1)}%` : '';
    lines.push(
      `• ${r.label} (${r.atoms.toLocaleString()} atoms${r.periodic ? ', PME' : ''}): ${formatPace(r.sPerAtomStep)}${conv} s/atom/step · ${r.msPerStep.toFixed(2)} ms/step · ${formatNsPerDay(r.nsPerDay)} ns/day`,
    );
  }
  lines.push('');
  lines.push(
    `Best pace: ${formatPace(summary.bestSPerAtomStep)} s/atom/step · Average: ${formatPace(summary.geoMeanSPerAtomStep)} s/atom/step`,
  );
  lines.push('https://so3lr.github.io/gui/?bench=1');
  return lines.join('\n');
}

export function buildLeaderboardIssueUrl({
  gpuName,
  results,
  summary,
  mode = 'gpu',
  f16 = false,
  subgroups = false,
  browser,
  os,
  date,
} = {}) {
  const env = detectClientEnv();
  const isCpu = mode === 'cpu';
  const backendLabel = isCpu ? 'CPU WASM' : 'WebGPU';
  const cleanGpu = String(gpuName || (isCpu ? 'Browser CPU' : 'WebGPU GPU')).replace(/[\r\n|]+/g, ' ').trim().slice(0, 80);
  const browserStr = String(browser || env.browser || 'Unknown').slice(0, 40);
  const osStr = String(os || env.os || 'Unknown').slice(0, 32);
  const dateStr = String(date || new Date().toISOString().slice(0, 10)).slice(0, 16);
  const valid = (results || []).filter(r => r && !r.error && Number.isFinite(r.sPerAtomStep));
  const sum = summary && Number.isFinite(summary.geoMeanSPerAtomStep) ? summary : summarizeBenchmark(valid);

  const title = `[Speedtest] ${cleanGpu} — ${formatPace(sum.geoMeanSPerAtomStep)} s/atom/step (Tauri-M ${backendLabel})`;

  const rows = valid.map(r => {
    const bc = r.periodic ? 'PME' : 'Isolated';
    const paceCell = Number.isFinite(r.stdSPerAtomStep)
      ? `\`${formatPace(r.sPerAtomStep)} ± ${formatPace(r.stdSPerAtomStep, 1)}\``
      : `\`${formatPace(r.sPerAtomStep)}\``;
    const cvCell = Number.isFinite(r.cvPct) ? `${r.cvPct.toFixed(1)}%` : '—';
    return `| ${r.label} | ${r.atoms} | ${bc} | ${paceCell} | ${cvCell} | ${r.msPerStep.toFixed(2)} | ${formatNsPerDay(r.nsPerDay)} |`;
  });

  const payload = {
    v: 1,
    model: 'so3lr-tauri-m',
    backend: isCpu ? 'cpu-wasm' : 'webgpu',
    device: cleanGpu,
    ...(isCpu ? {} : { f16: Boolean(f16), subgroups: Boolean(subgroups) }),
    browser: browserStr,
    os: osStr,
    date: dateStr,
    best_s_per_atom_step: Number(sum.bestSPerAtomStep.toExponential(3)),
    geomean_s_per_atom_step: Number(sum.geoMeanSPerAtomStep.toExponential(3)),
    systems: valid.map(r => ({
      id: r.id,
      atoms: r.atoms,
      pbc: Boolean(r.periodic),
      s_per_atom_step: Number(r.sPerAtomStep.toExponential(3)),
      std: Number.isFinite(r.stdSPerAtomStep) ? Number(r.stdSPerAtomStep.toExponential(2)) : null,
      cv_pct: Number.isFinite(r.cvPct) ? Number(r.cvPct.toFixed(2)) : null,
      ms_per_step: Number(r.msPerStep.toFixed(3)),
      ns_per_day: Number(r.nsPerDay.toFixed(2)),
    })),
  };

  const makeBody = (includeSummaryLine) => [
    `### SO3LR Tauri-M ${backendLabel} Speedtest`,
    '',
    `- **${isCpu ? 'CPU' : 'GPU'}:** ${cleanGpu}`,
    `- **Browser / OS:** ${browserStr} / ${osStr}`,
    `- **Date:** ${dateStr}`,
    ...(includeSummaryLine ? [
      `- **Summary:** Best \`${formatPace(sum.bestSPerAtomStep)} s/atom/step\` · Average \`${formatPace(sum.geoMeanSPerAtomStep)} s/atom/step\``,
    ] : []),
    '',
    '| System | Atoms | Mode | s/atom/step (mean ± std) | CV | ms/step | ns/day |',
    '| --- | ---: | --- | --- | ---: | ---: | ---: |',
    ...rows,
    '',
    '```json',
    JSON.stringify(payload),
    '```',
  ].join('\n');

  const encodeUrl = (t, b) =>
    `${LEADERBOARD_ISSUES_URL}?labels=benchmark&title=${encodeURIComponent(t)}&body=${encodeURIComponent(b)}`;

  let url = encodeUrl(title, makeBody(true));
  if (url.length > 4000) {
    url = encodeUrl(title.slice(0, 100), makeBody(false));
  }
  if (url.length > 4000) {
    const compactBody = [
      `### SO3LR Tauri-M ${backendLabel} Speedtest`,
      `- **${isCpu ? 'CPU' : 'GPU'}:** ${cleanGpu} · ${browserStr} / ${osStr}`,
      '| System | Atoms | Mode | s/atom/step | CV | ms/step | ns/day |',
      '| --- | ---: | --- | --- | ---: | ---: | ---: |',
      ...rows,
    ].join('\n');
    url = encodeUrl(title.slice(0, 100), compactBody);
  }
  return url;
}

export function buildComparisonBars(deviceName, summary, mode = 'gpu') {
  const isCpu = mode === 'cpu';
  const refs = isCpu ? CPU_REFERENCE_HARDWARE : REFERENCE_HARDWARE;
  const hasYours = Boolean(summary && Number.isFinite(summary.geoMeanSPerAtomStep) && summary.geoMeanSPerAtomStep > 0);
  const fallback = isCpu ? 'Browser CPU' : 'WebGPU GPU';
  const shortName = deviceName && deviceName.length > 28 ? deviceName.slice(0, 27) + '…' : (deviceName || fallback);
  const bars = [
    ...refs.map(r => ({
      ...r,
      rate: 1 / r.sPerAtomStep,
      paceLabel: `${formatPace(r.sPerAtomStep, 2)} s/atom/step`,
    })),
    ...(hasYours ? [{
      name: `${isCpu ? 'Your CPU' : 'Your GPU'} · ${shortName}`,
      sPerAtomStep: summary.geoMeanSPerAtomStep,
      rate: 1 / Math.max(1e-12, summary.geoMeanSPerAtomStep),
      paceLabel: `${formatPace(summary.geoMeanSPerAtomStep, 2)} s/atom/step`,
      kind: 'yours',
    }] : []),
  ].sort((a, b) => b.rate - a.rate);

  const maxRate = Math.max(...bars.map(b => b.rate), 1e-12);
  return bars.map(b => ({
    ...b,
    frac: Math.max(0.08, Math.min(1, b.rate / maxRate)),
  }));
}

// Clean light-mode 1200×675 PNG speedtest figure matching the SO3LR workbench aesthetic.
export function renderScorecardPng({ gpuName, results, summary, mode = 'gpu' }) {
  const isCpu = mode === 'cpu';
  const W = 1200, H = 675;
  const cv = document.createElement('canvas');
  cv.width = W; cv.height = H;
  const ctx = cv.getContext('2d');

  // Paper canvas
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, W, H);

  // Subtle top accent rule and outer hairline
  ctx.fillStyle = '#ae4e18';
  ctx.fillRect(0, 0, W, 4);
  ctx.strokeStyle = '#d7dadf';
  ctx.lineWidth = 2;
  ctx.strokeRect(1, 5, W - 2, H - 6);

  // Header
  ctx.fillStyle = '#595e66';
  ctx.font = '600 13px "SFMono-Regular",Consolas,monospace';
  ctx.fillText(isCpu ? 'SO3LR TAURI-M · CPU WASM SPEEDTEST' : 'SO3LR TAURI-M · WEBGPU SPEEDTEST', 48, 52);

  ctx.fillStyle = '#1b2028';
  ctx.font = '650 31px system-ui,-apple-system,sans-serif';
  const titleGpu = gpuName.length > 34 ? gpuName.slice(0, 33) + '…' : gpuName;
  ctx.fillText(titleGpu, 48, 94);

  ctx.fillStyle = '#595e66';
  ctx.font = '500 13px "SFMono-Regular",Consolas,monospace';
  ctx.fillText(
    isCpu
      ? '3-system steady-state MD (1 fs, 1 WASM thread) · Lower s/atom/step is faster'
      : '3-system steady-state MD (1 fs) · Lower s/atom/step is faster',
    48,
    124,
  );

  // Headline KPI summary on top right
  const kpiW = 360, kpiX = W - 48 - kpiW;
  ctx.fillStyle = '#f8f9fb';
  ctx.strokeStyle = '#dfe3ea';
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(kpiX, 34, kpiW, 100, 8); else ctx.rect(kpiX, 34, kpiW, 100);
  ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#595e66';
  ctx.font = '600 11.5px "SFMono-Regular",Consolas,monospace';
  ctx.fillText('BEST PACE', kpiX + 20, 57);
  ctx.fillStyle = '#9a4414';
  ctx.font = '700 25px "SFMono-Regular",Consolas,monospace';
  ctx.fillText(`${formatPace(summary.bestSPerAtomStep)} s/atom/step`, kpiX + 20, 90);
  ctx.fillStyle = '#595e66';
  ctx.font = '500 12.5px "SFMono-Regular",Consolas,monospace';
  ctx.fillText(
    `Average ${formatPace(summary.geoMeanSPerAtomStep)} s/atom/step`,
    kpiX + 20,
    118,
  );

  // Left panel: 3-system results table
  const leftX = 48, leftY = 162, leftW = 576;
  ctx.fillStyle = '#fafbfc';
  ctx.strokeStyle = '#dfe3ea';
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(leftX, leftY, leftW, 424, 8); else ctx.rect(leftX, leftY, leftW, 424);
  ctx.fill(); ctx.stroke();

  ctx.fillStyle = '#595e66';
  ctx.font = '600 11px "SFMono-Regular",Consolas,monospace';
  ctx.fillText('SYSTEM (TAURI-M)', leftX + 20, leftY + 30);
  ctx.fillText('S/ATOM/STEP', leftX + 258, leftY + 30);
  ctx.fillText('MS/STEP', leftX + 422, leftY + 30);
  ctx.fillText('NS/DAY', leftX + 500, leftY + 30);

  const displayedResults = results.slice(0, 4);
  const rowPitch = displayedResults.length > 0 ? Math.min(96, Math.floor(360 / displayedResults.length)) : 96;
  displayedResults.forEach((r, idx) => {
    const ry = leftY + 48 + idx * rowPitch;
    ctx.strokeStyle = '#e5e8ef';
    ctx.beginPath(); ctx.moveTo(leftX + 16, ry); ctx.lineTo(leftX + leftW - 16, ry); ctx.stroke();
    ctx.fillStyle = '#1b2028';
    ctx.font = '600 16px system-ui,-apple-system,sans-serif';
    ctx.fillText(r.label, leftX + 20, ry + 34);
    ctx.fillStyle = '#595e66';
    ctx.font = '500 11.5px "SFMono-Regular",Consolas,monospace';
    const cvTag = Number.isFinite(r.cvPct) ? ` · CV ${r.cvPct.toFixed(1)}%` : '';
    ctx.fillText(`${r.atoms.toLocaleString()} atoms · ${r.periodic ? 'Periodic PME' : 'Isolated'}${cvTag}`, leftX + 20, ry + 57);

    ctx.fillStyle = '#9a4414';
    ctx.font = '650 14.5px "SFMono-Regular",Consolas,monospace';
    ctx.fillText(formatPaceWithCv(r.sPerAtomStep, r.cvPct), leftX + 258, ry + 43);
    ctx.fillStyle = '#252c36';
    ctx.font = '550 14.5px "SFMono-Regular",Consolas,monospace';
    ctx.fillText(Number.isFinite(r.msPerStep) ? r.msPerStep.toFixed(2) : '—', leftX + 422, ry + 43);
    ctx.fillText(formatNsPerDay(r.nsPerDay), leftX + 500, ry + 43);
  });

  // Right panel: Hardware leaderboard bar chart
  const rightX = 646, rightY = 162, rightW = W - rightX - 48;
  ctx.fillStyle = '#fafbfc';
  ctx.strokeStyle = '#dfe3ea';
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(rightX, rightY, rightW, 424, 8); else ctx.rect(rightX, rightY, rightW, 424);
  ctx.fill(); ctx.stroke();

  ctx.fillStyle = '#595e66';
  ctx.font = '600 11px "SFMono-Regular",Consolas,monospace';
  ctx.fillText('HARDWARE LEADERBOARD (3-SYSTEM AVERAGE)', rightX + 20, rightY + 30);

  const bars = buildComparisonBars(gpuName, summary, mode);
  const barMaxW = rightW - 44;

  bars.forEach((b, idx) => {
    const by = rightY + 54 + idx * 58;
    const bw = Math.round(barMaxW * b.frac);
    ctx.fillStyle = b.kind === 'yours' ? '#9a4414' : '#252c36';
    ctx.font = (b.kind === 'yours' ? '650 ' : '500 ') + '13.5px system-ui,-apple-system,sans-serif';
    ctx.fillText(b.name, rightX + 20, by + 13);
    ctx.fillStyle = b.kind === 'yours' ? '#9a4414' : '#595e66';
    ctx.font = '600 12.5px "SFMono-Regular",Consolas,monospace';
    ctx.fillText(b.paceLabel, rightX + rightW - 22 - ctx.measureText(b.paceLabel).width, by + 13);
    ctx.fillStyle = '#e5e8ef';
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(rightX + 20, by + 22, barMaxW, 11, 5.5); else ctx.rect(rightX + 20, by + 22, barMaxW, 11);
    ctx.fill();
    ctx.fillStyle = b.kind === 'yours' ? '#ae4e18' : '#6b7688';
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(rightX + 20, by + 22, bw, 11, 5.5); else ctx.rect(rightX + 20, by + 22, bw, 11);
    ctx.fill();
  });

  // Footer
  ctx.fillStyle = '#595e66';
  ctx.font = '500 13px "SFMono-Regular",Consolas,monospace';
  ctx.fillText('so3lr.github.io/gui/?bench=1', 48, H - 30);
  const footTag = isCpu ? 'SO3LR CPU WASM' : 'SO3LR WebGPU';
  ctx.fillText(footTag, W - 48 - ctx.measureText(footTag).width, H - 30);

  return new Promise((resolve, reject) => cv.toBlob(b => b ? resolve(b) : reject(Error('Could not render PNG image.')), 'image/png'));
}
