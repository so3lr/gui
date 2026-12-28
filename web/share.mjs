// Share trajectories, structures, and analysis reports as self-contained interactive HTML
// artifacts (inspired by OMSF / framejs), compressed #share= URLs, or Jupyter / Marimo embeds.

const REPORT_VERSION = 1;

function toBase64(bytes) {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function fromBase64(b64) {
  const binary = atob(b64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) out[i] = binary.charCodeAt(i);
  return out;
}

const toBase64Url = bytes => toBase64(bytes).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
function fromBase64Url(str) {
  const padded = str.replace(/-/g, '+').replace(/_/g, '/');
  return fromBase64(padded + '='.repeat((4 - (padded.length % 4)) % 4));
}

async function gzipBytes(bytes) {
  if (typeof CompressionStream === 'undefined') return bytes;
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

const MAX_DECOMPRESSED_BYTES = 64 * 1024 * 1024;
const ALLOWED_SOURCE_HOSTS = new Set([
  'doi.org', 'dx.doi.org', 'arxiv.org', 'zenodo.org', 'pubchem.ncbi.nlm.nih.gov',
  'www.rcsb.org', 'files.rcsb.org', 'www.crystallography.net',
  'github.com', 'www.sgdml.org', 'sgdml.org', 'mdtraj.org', 'so3lr.github.io',
]);
const PUBLIC_WORKBENCH_URL = 'https://so3lr.github.io/gui/';
export const publicBaseUrl = (href = location.href) => {
  try {
    const u = new URL(href);
    if (!['http:', 'https:'].includes(u.protocol) || ['127.0.0.1', 'localhost', '[::1]'].includes(u.hostname)) return PUBLIC_WORKBENCH_URL;
    return u.href;
  } catch { return PUBLIC_WORKBENCH_URL; }
};

async function readStreamCapped(stream, maxBytes = MAX_DECOMPRESSED_BYTES) {
  const reader = stream.getReader();
  const chunks = [];
  let total = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel().catch(() => {});
        throw Error('Shared payload exceeds the maximum supported size.');
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.byteLength; }
  return out;
}

async function gunzipBytes(bytes) {
  if (bytes.length > MAX_DECOMPRESSED_BYTES) throw Error('Shared payload exceeds the maximum supported size.');
  if (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    return readStreamCapped(stream, MAX_DECOMPRESSED_BYTES);
  }
  return bytes;
}

// Pack frames [F][N][3] as byte-plane-split int16 (or int32 when deltas >= 32.767 Å) thousandths
// of an ångström deltas, matching recording_pack.py while handling arbitrarily large box/diffusion spans.
export function packTrajectoryPayload(payload, decimals = 3) {
  const scale = 10 ** decimals;
  const result = { ...payload.result };
  const frames = result.frames ?? [];
  delete result.frames;
  delete result.velocities;
  const F = frames.length, N = F ? frames[0].length : 0;
  const total = 3 * F * N, deltas = new Int32Array(total);
  let maxAbs = 0, k = 0;
  for (let axis = 0; axis < 3; axis++) {
    const prev = new Int32Array(N);
    for (const frame of frames) for (let i = 0; i < N; i++, k++) {
      const cur = Math.round(frame[i][axis] * scale);
      deltas[k] = cur - prev[i];
      prev[i] = cur;
      maxAbs = Math.max(maxAbs, Math.abs(deltas[k]));
    }
  }
  const bytes = maxAbs >= 32767 ? 4 : 2, planeBytes = new Uint8Array(total * bytes);
  for (let b = 0; b < bytes; b++) for (k = 0; k < total; k++) planeBytes[b * total + k] = deltas[k] >>> (8 * b);
  result.frames_encoding = { decimals, frames: F, atoms: N, bytes_per_val: bytes };
  const jsonBytes = new TextEncoder().encode(JSON.stringify({ ...payload, result }));
  const out = new Uint8Array(4 + jsonBytes.length + planeBytes.length);
  new DataView(out.buffer).setUint32(0, jsonBytes.length, true);
  out.set(jsonBytes, 4);
  out.set(planeBytes, 4 + jsonBytes.length);
  return out;
}

export function unpackTrajectoryPayload(raw) {
  if (!(raw instanceof Uint8Array) || raw.byteLength < 4) throw Error('Invalid shared trajectory payload.');
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const jsonLen = view.getUint32(0, true);
  if (jsonLen < 2 || jsonLen > raw.byteLength - 4) throw Error('Truncated shared trajectory header.');
  const doc = JSON.parse(new TextDecoder().decode(raw.subarray(4, 4 + jsonLen)));
  const enc = doc?.result?.frames_encoding;
  if (!enc) return doc;
  delete doc.result.frames_encoding;
  const { decimals, frames: F, atoms: N, bytes_per_val: bpv = 2 } = enc;
  if (!Number.isInteger(decimals) || decimals < 0 || decimals > 6 || (bpv !== 2 && bpv !== 4)
      || !Number.isInteger(F) || F < 0 || F > 5000 || !Number.isInteger(N) || N < 0 || N > 10000
      || F * N > 1_000_000) {
    throw Error('Invalid trajectory frame dimensions in shared payload.');
  }
  const inv = 1 / 10 ** decimals;
  const total = 3 * F * N;
  const data = raw.subarray(4 + jsonLen);
  if (data.byteLength < total * bpv) throw Error('Truncated trajectory coordinates in shared payload.');
  const frames = Array.from({ length: F }, () => Array.from({ length: N }, () => [0, 0, 0]));
  let k = 0;
  for (let axis = 0; axis < 3; axis++) {
    const acc = new Int32Array(N);
    for (let f = 0; f < F; f++) {
      const frame = frames[f];
      for (let i = 0; i < N; i++, k++) {
        let d = 0;
        for (let b = 0; b < bpv; b++) d |= data[b * total + k] << (8 * b);
        if (bpv === 2) d = (d << 16) >> 16;
        acc[i] += d;
        frame[i][axis] = acc[i] * inv;
      }
    }
  }
  doc.result.frames = frames;
  if (!doc.result.coordinates && frames.length) doc.result.coordinates = frames[frames.length - 1];
  if (doc.structure && !doc.structure.coordinates && frames.length) doc.structure.coordinates = frames[0];
  return doc;
}

const roundArr = (arr, d) => {
  const p = 10 ** d;
  return Array.isArray(arr) ? arr.map(v => Number.isFinite(v) ? Math.round(v * p) / p : v) : arr;
};

function slimResult(r, task, keepForces = false) {
  const out = { ...r };
  delete out.coordinates;
  delete out.velocities;
  delete out.partial_charges;
  delete out.hirshfeld_ratios;
  delete out.frame_forces;
  delete out.fragments;
  if (!keepForces || !['energy', 'relax'].includes(task)) delete out.forces;
  else if (Array.isArray(out.forces)) out.forces = out.forces.map(f => roundArr(f, 4));
  if (out.energies) out.energies = roundArr(out.energies, 6);
  if (out.energy_components) {
    const ec = {};
    for (const k of ['short', 'zbl', 'elec', 'disp']) {
      if (out.energy_components[k]) ec[k] = roundArr(out.energy_components[k], 6);
    }
    out.energy_components = ec;
  }
  if (out.kinetic_energies) out.kinetic_energies = roundArr(out.kinetic_energies, 5);
  if (out.temperatures) out.temperatures = roundArr(out.temperatures, 2);
  if (out.pressures_bar) out.pressures_bar = roundArr(out.pressures_bar, 1);
  if (out.cells) out.cells = out.cells.map(c => c.map(row => roundArr(row, 4)));
  if (out.times_fs) out.times_fs = roundArr(out.times_fs, 3);
  if (out.dipoles_debye) out.dipoles_debye = out.dipoles_debye.map(d => roundArr(d, 3));
  if (out.analysis) {
    const a = { ...out.analysis };
    if (a.rmsd) a.rmsd = roundArr(a.rmsd, 4);
    if (a.displacement) a.displacement = roundArr(a.displacement, 4);
    if (a.protons?.frame_tracks) {
      const { frame_tracks: _drop, ...compactProtons } = a.protons;
      a.protons = compactProtons;
    }
    out.analysis = a;
  }
  return out;
}

// The structure's fields a shared document holds; one that arrives keeps no others (received), such as
// the examples' files, which the page links to and fetches.
function compactStructure(s, omitCoords = false) {
  const keep = {
    id: s.id,
    name: s.name,
    formula: s.formula,
    charge: s.charge ?? 0,
    elements: s.elements,
  };
  if (!omitCoords && s.coordinates) {
    keep.coordinates = s.coordinates.map(p => p.map(v => Math.round(v * 1000) / 1000));
  }
  for (const key of ['display_formula', 'multiplicity', 'cell', 'pbc', 'periodic', 'description', 'source', 'source_url', 'view',
    'cartoon_coil', 'focus_range', 'focus_indices', 'focus_images', 'focus_label']) {
    if (s[key] !== undefined) keep[key] = s[key];
  }
  return keep;
}

function subsampleEntry(result, dsspCodes, targetFrames, focusFrame = 0) {
  const F = result.frames?.length ?? 0;
  if (F <= targetFrames || targetFrames < 2) return { result, dsspCodes, mappedFrame: focusFrame };
  const chosen = new Set([0, F - 1, Math.min(F - 1, Math.max(0, focusFrame))]);
  for (let k = 1; k < targetFrames - 1; k++) {
    chosen.add(Math.round((k * (F - 1)) / (targetFrames - 1)));
  }
  const idx = [...chosen].sort((a, b) => a - b);
  const pick = arr => (Array.isArray(arr) && arr.length === F ? idx.map(i => arr[i]) : arr);
  const sub = { ...result };
  for (const key of ['frames', 'frame_steps', 'energies', 'times_fs', 'temperatures', 'kinetic_energies',
    'dipoles_debye', 'cells', 'volumes_A3', 'pressures_bar']) {
    if (sub[key]) sub[key] = pick(sub[key]);
  }
  delete sub.partial_charges;
  delete sub.hirshfeld_ratios;
  delete sub.frame_forces;
  delete sub.fragments;
  delete sub.velocities;
  if (sub.energy_components) {
    const ec = {};
    for (const k of ['short', 'zbl', 'elec', 'disp']) {
      if (sub.energy_components[k]) ec[k] = pick(sub.energy_components[k]);
    }
    sub.energy_components = ec;
  }
  if (sub.scan?.values?.length === F) {
    const vals = pick(sub.scan.values);
    const eEv = pick(sub.scan.energies_eV);
    let minIdx = 0, maxIdx = 0;
    for (let m = 1; m < eEv.length; m++) {
      if (eEv[m] < eEv[minIdx]) minIdx = m;
      if (eEv[m] > eEv[maxIdx]) maxIdx = m;
    }
    sub.scan = {
      ...sub.scan,
      values: vals,
      actual_values: pick(sub.scan.actual_values),
      energies_eV: eEv,
      rel_kcal_mol: pick(sub.scan.rel_kcal_mol),
      min_index: minIdx,
      max_index: maxIdx,
    };
  }
  if (sub.analysis) {
    const a = { ...sub.analysis };
    if (a.rmsd) a.rmsd = pick(a.rmsd);
    if (a.displacement) a.displacement = pick(a.displacement);
    if (a.cell_volumes) a.cell_volumes = pick(a.cell_volumes);
    const pickPep = p => p?.fractions ? {
      ...p,
      fractions: Object.fromEntries(Object.entries(p.fractions).map(([c, v]) => [c, pick(v)])),
      ...(Array.isArray(p.codes) && p.codes.length === F ? { codes: pick(p.codes) } : {}),
    } : p;
    if (a.peptide) a.peptide = pickPep(a.peptide);
    if (a.peptides) a.peptides = a.peptides.map(pickPep);
    if (a.ramachandran?.chains?.length && a.ramachandran.frames === F) {
      a.ramachandran = {
        ...a.ramachandran,
        frames: idx.length,
        chains: a.ramachandran.chains.map(ch => {
          const M = ch.residues.length;
          const phi = [], psi = [];
          for (const f of idx) for (let k = 0; k < M; k++) {
            phi.push(ch.phi[f * M + k]); psi.push(ch.psi[f * M + k]);
          }
          return { ...ch, phi, psi };
        }),
      };
    }
    if (a.hbonds?.count?.length === F) {
      a.hbonds = {
        ...a.hbonds,
        count: pick(a.hbonds.count),
        ...(a.hbonds.by_kind ? {
          by_kind: {
            i4: pick(a.hbonds.by_kind.i4),
            i3: pick(a.hbonds.by_kind.i3),
            other: pick(a.hbonds.by_kind.other),
          },
        } : {}),
      };
    }
    const nearestFrame = orig => {
      let best = 0, bestD = Infinity;
      for (let p = 0; p < idx.length; p++) { const d = Math.abs(idx[p] - orig); if (d < bestD) { bestD = d; best = p; } }
      return best;
    };
    const ceilFrame = orig => {
      for (let p = 0; p < idx.length; p++) if (idx[p] >= orig) return p;
      return idx.length - 1;
    };
    const floorFrame = orig => {
      for (let p = idx.length - 1; p >= 0; p--) if (idx[p] <= orig) return p;
      return -1;
    };
    if (a.bond_events?.events?.length) {
      a.bond_events = { ...a.bond_events, events: a.bond_events.events.map(ev => ({ ...ev, frame: nearestFrame(ev.frame) })) };
    }
    if (a.protons?.n_h3o?.length === F) {
      const { frame_tracks: _drop, ...pr } = a.protons;
      const remapHops = list => {
        if (!Array.isArray(list)) return list;
        const out = [];
        for (let k = 0; k < list.length; k++) {
          const h = list[k];
          const mf = ceilFrame(Array.isArray(h) ? h[0] : h.frame);
          const o = Array.isArray(h) ? h[1] : h.oxygen;
          const nOut = out.length;
          if (nOut && out[nOut - 1][1] === o) continue;
          if (nOut >= 2 && out[nOut - 1][0] === mf && out[nOut - 2][1] === o) { out.pop(); continue; }
          out.push([mf, o]);
        }
        return out;
      };
      a.protons = {
        ...pr,
        n_h3o: pick(pr.n_h3o),
        ...(pr.n_zundel ? { n_zundel: pick(pr.n_zundel) } : {}),
        ...(pr.n_oh ? { n_oh: pick(pr.n_oh) } : {}),
        ...(Array.isArray(pr.tracks) ? {
          tracks: pr.tracks.map(tr => tr ? { ...tr, start: ceilFrame(tr.start), end: floorFrame(tr.end) } : tr),
        } : {}),
        ...(Array.isArray(pr.track_hops) ? { track_hops: pr.track_hops.map(remapHops) } : {}),
        ...(Array.isArray(pr.hop_events) ? {
          hop_events: pr.hop_events.map(ev => ({ ...ev, frame: ceilFrame(ev.frame) })),
        } : {}),
      };
    }
    if (a.general_periodic?.density?.series_g_cm3?.length === F) {
      const origProd = a.general_periodic.production_start_frame ?? 0;
      let mappedProd = 0;
      for (let p = 0; p < idx.length; p++) if (idx[p] >= origProd) { mappedProd = p; break; }
      a.general_periodic = {
        ...a.general_periodic,
        total_frames: idx.length,
        production_start_frame: mappedProd,
        density: { ...a.general_periodic.density, series_g_cm3: pick(a.general_periodic.density.series_g_cm3) },
      };
    }
    if (a.water?.density?.series_g_cm3?.length === F) {
      const origProd = a.water.production_start_frame ?? 0;
      let mappedProd = 0;
      for (let p = 0; p < idx.length; p++) if (idx[p] >= origProd) { mappedProd = p; break; }
      a.water = {
        ...a.water,
        total_frames: idx.length,
        production_start_frame: mappedProd,
        density: {
          ...a.water.density,
          series_g_cm3: pick(a.water.density.series_g_cm3),
        },
      };
    }
    sub.analysis = a;
  }
  let mappedFrame = 0, bestDist = Infinity;
  idx.forEach((orig, pos) => {
    const d = Math.abs(orig - focusFrame);
    if (d < bestDist) { bestDist = d; mappedFrame = pos; }
  });
  return {
    result: sub,
    dsspCodes: Array.isArray(dsspCodes) && dsspCodes.length === F ? pick(dsspCodes) : dsspCodes,
    mappedFrame,
  };
}

// Encode a simulation/structure state into a URL-safe #share=<gzip+base64url> fragment (fitting comfortably
// inside browser URL limits by subsampling dense frame arrays only when necessary).
export async function encodeShareUrl({ entry, view, note = '', dsspCodes = null, baseUrl = publicBaseUrl() }) {
  const url = new URL(publicBaseUrl(baseUrl));
  url.search = '';
  url.hash = '';
  const cleanNote = note.trim();

  // Fast compact query link when sharing an unmodified built-in recorded example
  const s = entry.structure;
  const isBuiltinRecording = Boolean(s.recording && entry.result?.recording?.production_duration_fs);
  if (isBuiltinRecording) {
    url.searchParams.set('example', s.id);
    if (view.style) url.searchParams.set('style', view.style);
    if (view.color && view.color !== 'auto') url.searchParams.set('color', view.color);
    if (typeof view.paper === 'boolean') url.searchParams.set('paper', view.paper ? '1' : '0');
    if (view.protons) url.searchParams.set('protons', '1');
    if (Number.isInteger(view.frame) && view.frame >= 0) url.searchParams.set('frame', String(view.frame));
    if (cleanNote) url.searchParams.set('note', cleanNote);
    return { url: url.href, bytes: url.href.length, subsampled: false, keptFrames: entry.result.frames.length, totalFrames: entry.result.frames.length };
  }

  const slim = slimResult(entry.result, entry.config?.task, true);
  const totalFrames = slim.frames?.length ?? 1;
  const atoms = s.elements.length;
  // Aim for <= ~26 KB URL hash; start from a generous frame budget for the atom count.
  let cap = Math.min(totalFrames, Math.max(16, Math.floor(26000 / Math.max(1, atoms))));
  let encoded = '', subsampled = cap < totalFrames, keptFrames = totalFrames;
  for (let attempt = 0; attempt < 4; attempt++) {
    const { result, dsspCodes: codes, mappedFrame } = subsampleEntry(slim, dsspCodes, cap, view.frame ?? 0);
    keptFrames = result.frames?.length ?? 1;
    const doc = {
      v: REPORT_VERSION,
      structure: compactStructure(s, keptFrames > 0),
      config: entry.config,
      provenance: entry.provenance || 'Shared calculation',
      note: cleanNote,
      view: { ...view, frame: mappedFrame },
      dsspCodes: codes,
      result,
    };
    encoded = toBase64Url(await gzipBytes(packTrajectoryPayload(doc, 3)));
    if (encoded.length <= 28000 || cap <= 8) break;
    cap = Math.max(8, Math.floor(cap * 0.55));
    subsampled = true;
  }
  url.hash = 'share=' + encoded;
  return { url: url.href, bytes: url.href.length, subsampled, keptFrames, totalFrames };
}

export async function decodeShareHash(hash = location.hash) {
  const m = /^#share=([A-Za-z0-9_-]+)$/.exec(hash || '');
  if (!m) return null;
  return received(unpackTrajectoryPayload(await gunzipBytes(fromBase64Url(m[1]))));
}
function sanitizeSourceUrl(raw) {
  if (typeof raw !== 'string') return undefined;
  try {
    const u = new URL(raw);
    if (u.protocol === 'https:' && ALLOWED_SOURCE_HOSTS.has(u.hostname)) return u.href;
  } catch {}
  return undefined;
}
function received(doc) {
  if (!doc || typeof doc !== 'object' || !doc.structure || typeof doc.structure !== 'object') {
    throw Error('Shared payload is missing structure data.');
  }
  const rawStruct = doc.structure;
  if (!Array.isArray(rawStruct.elements) || rawStruct.elements.length < 2 || rawStruct.elements.length > 10000
      || !rawStruct.elements.every(el => typeof el === 'string' && el.length <= 3)) {
    throw Error('Shared structure has invalid element symbols.');
  }
  const N = rawStruct.elements.length;
  const isNum = v => typeof v === 'number' && Number.isFinite(v);
  const validCoords = arr => Array.isArray(arr) && arr.length === N
    && arr.every(p => Array.isArray(p) && p.length === 3 && p.every(isNum));
  if (rawStruct.coordinates !== undefined && !validCoords(rawStruct.coordinates)) {
    throw Error('Shared structure has invalid coordinates.');
  }
  if (doc.result?.frames && (!Array.isArray(doc.result.frames) || doc.result.frames.length > 5000
      || !doc.result.frames.every(validCoords))) {
    throw Error('Shared trajectory has invalid frame coordinates.');
  }
  const s = compactStructure(rawStruct);
  if (!s.coordinates && doc.result?.frames?.length) s.coordinates = doc.result.frames[0];
  if (!validCoords(s.coordinates)) throw Error('Shared structure is missing valid coordinates.');
  if (s.multiplicity !== undefined && (!Number.isInteger(s.multiplicity) || s.multiplicity < 1 || s.multiplicity > 11)) {
    delete s.multiplicity;
  }
  if (s.cell !== undefined && (!Array.isArray(s.cell) || s.cell.length !== 3
      || !s.cell.every(r => Array.isArray(r) && r.length === 3 && r.every(isNum)))) {
    delete s.cell; delete s.pbc;
  }
  if (s.focus_range !== undefined) {
    const [a, b] = Array.isArray(s.focus_range) ? s.focus_range : [];
    if (!Number.isInteger(a) || !Number.isInteger(b) || a < 0 || b <= a || b > N) delete s.focus_range;
  }
  if (s.focus_indices !== undefined) {
    if (!Array.isArray(s.focus_indices) || !s.focus_indices.length || s.focus_indices.length > N
        || !s.focus_indices.every(i => Number.isInteger(i) && i >= 0 && i < N)) delete s.focus_indices;
  }
  s.source_url = sanitizeSourceUrl(s.source_url);
  if (s.source_url === undefined) delete s.source_url;
  const note = typeof doc.note === 'string' ? doc.note.slice(0, 600) : '';
  return { ...doc, structure: s, note };
}

// Strip ES module import/export wrappers so fetched live modules can execute inside isolated IIFE closures
// in a single offline HTML file (without literal .mjs/.css strings inside regexes so pages.yml asset stamping stays clean).
function stripModuleSyntax(source, neutralizeDssp = false) {
  let code = source
    .replace(/^\s*import\s+[\s\S]*?\s+from\s+['"][^'"]+['"];?\s*$/gm, '')
    .replace(/^\s*export\s+\{[^}]*\};?\s*$/gm, '')
    .replace(/^\s*export\s+(?=(?:async\s+)?function\b|const\b|let\b|var\b|class\b)/gm, '');
  if (neutralizeDssp) {
    code = code.replace(/import\([^)]*dssp[^)]*\)/g, 'Promise.resolve({default:async()=>null})');
  }
  return code;
}

let moduleBundlePromise = null;
function loadViewerBundleSources() {
  return (moduleBundlePromise ??= Promise.all([
    './atomic-data.mjs', './cell.mjs', './protons.mjs', './secondary.mjs', './renderer.mjs', './alignment.mjs',
    './analysis.mjs', './glyphs.mjs', './analysis.css',
  ].map(path => fetch(new URL(path, import.meta.url)).then(r => {
    if (!r.ok) throw Error(`Could not load report viewer asset (${r.status}).`);
    return r.text();
  }))).then(([atomSrc, cellSrc, protSrc, secSrc, rendSrc, alignSrc, anaSrc, glyphSrc, anaCss]) => ({
    js: [
      `const __atomic = (() => {\n${stripModuleSyntax(atomSrc)}\nreturn { symbols, masses, elementNames, elementName, elementHex, covalentRadii, vdwRadii, isCovalentBond };\n})();`,
      `const __cell = (() => {\n${stripModuleSyntax(cellSrc)}\nreturn { lattice, cellGeometry };\n})();`,
      `const __protons = (({ lattice }, { covalentRadii }) => {\n${stripModuleSyntax(protSrc)}\nreturn { PROTON_COLORS, OH_COLOR, classifyWaterTopology, detectProtonDefects, createLiveProtonTracker, analyzeProtons };\n})(__cell, __atomic);`,
      `const __secondary = (() => {\n${stripModuleSyntax(secSrc, true)}\nreturn { secondaryClasses, cartoonClasses, cartoonLabels, cartoonClass, ssePalettes, cartoonColor, rainbowColor, mobilityColor, MOBILITY_STOPS, chainColor, findBackbone, smoothSecondary, loadDssp, assignSecondary, assignSecondarySeries };\n})();`,
      `const __renderer = (({ cellGeometry, lattice }, { findBackbone, assignSecondary, assignSecondarySeries, loadDssp, cartoonClass, cartoonColor, ssePalettes, rainbowColor, mobilityColor, chainColor }, { elementHex, covalentRadii, vdwRadii, isCovalentBond }, { PROTON_COLORS, OH_COLOR, classifyWaterTopology, detectProtonDefects, createLiveProtonTracker }) => {\n${stripModuleSyntax(rendSrc)}\nreturn { createScene, tint, neighbors, LARGE_ATOM_LIMIT };\n})(__cell, __secondary, __atomic, __protons);`,
      `const __alignment = (() => {\n${stripModuleSyntax(alignSrc)}\nreturn { alignedView };\n})();`,
      `const __analysis = (({ secondaryClasses: classes }, { PROTON_COLORS, OH_COLOR }) => {\n${stripModuleSyntax(anaSrc)}\nreturn { createAnalysis, formatTime };\n})(__secondary, __protons);`,
      `const __glyphs = (() => {\n${stripModuleSyntax(glyphSrc)}\nreturn { glyph, mountGlyphs };\n})();`,
    ].join('\n\n'),
    anaCss,
  })).catch(err => {
    moduleBundlePromise = null;
    throw err;
  }));
}

const escapeHtml = s => String(s ?? '')
  .replace(/&/g, '&amp;')
  .replace(/</g, '&lt;')
  .replace(/>/g, '&gt;')
  .replace(/"/g, '&quot;');

// Build a single self-contained, immutable interactive HTML trajectory & analysis report.
export async function buildInteractiveReportHtml({
  entry,
  view,
  metrics = [],
  note = '',
  dsspCodes = null,
  workbenchUrl = 'https://so3lr.github.io/gui/',
}) {
  const [{ js, anaCss }, shareLinkInfo] = await Promise.all([
    loadViewerBundleSources(),
    encodeShareUrl({ entry, view, note, dsspCodes, baseUrl: workbenchUrl }).catch(() => ({ url: workbenchUrl })),
  ]);
  const cleanResult = slimResult(entry.result, entry.config?.task, true);
  const payloadDoc = {
    v: REPORT_VERSION,
    createdAt: new Date().toISOString(),
    structure: compactStructure(entry.structure),
    config: entry.config,
    provenance: entry.provenance || 'SO3LR calculation',
    note: note.trim(),
    metrics,
    view,
    dsspCodes,
    openUrl: shareLinkInfo.url || workbenchUrl,
    result: cleanResult,
  };
  const gz = await gzipBytes(packTrajectoryPayload(payloadDoc, 3));
  const safeJs = js.replace(/<\/script/gi, '<\\/script');
  const safeCss = anaCss.replace(/<\/style/gi, '<\\/style');

  const s = entry.structure;
  const taskNames = {
    md: 'Molecular dynamics',
    relax: 'Geometry optimization',
    energy: 'Single-point energy',
    scan: '1D PES scan',
    trajectory: 'Trajectory analysis',
    structure: 'Molecular structure',
  };
  const titleText = `${s.name} · ${taskNames[entry.config?.task] || 'SO3LR Report'}`;

  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:;">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>${escapeHtml(titleText)} — SO3LR Report</title>
<style>
:root{--paper:#f4f4f6;--ink:#1b1f24;--soft:#59606a;--line:#dcdfe4;--accent:#c45719;--canvas:#2c3036;--type:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.45 var(--type);-webkit-font-smoothing:antialiased}
a{color:inherit}
button,select{font:inherit;color:inherit}
button{cursor:pointer}
.glyph{width:15px;height:15px;flex:none;fill:none;stroke:currentColor;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round}
.shell{max-width:1160px;margin:0 auto;padding:16px 20px 36px}
.mast{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;padding-bottom:12px;margin-bottom:14px;border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:9px;font-weight:700;font-size:1.02rem;letter-spacing:-.02em;text-decoration:none}
.badge{font-size:.73rem;font-weight:600;padding:3px 8px;border-radius:999px;background:#e8ecf2;color:#333c4a}
.open-link{display:inline-flex;align-items:center;gap:6px;padding:6px 11px;border-radius:6px;border:1px solid #c9cfd8;background:#fff;text-decoration:none;font-size:.81rem;font-weight:600}
.open-link:hover{border-color:#8e97a4;background:#f9fafb}
.note-box{margin:0 0 14px;padding:11px 14px;border-radius:8px;border:1px solid #e4c6b2;background:#fff8f3;color:#3b2314;font-size:.88rem;line-height:1.48}
.note-box strong{display:block;font-size:.73rem;text-transform:uppercase;letter-spacing:.05em;color:var(--accent);margin-bottom:2px}
.viewer{border-radius:12px;overflow:hidden;border:1px solid var(--line);background:#fff;color:var(--ink);box-shadow:0 2px 10px rgba(15,20,28,.04)}
.viewfield{position:relative;height:clamp(340px,54vh,520px);background:#fff;color:var(--ink);user-select:none}
.viewfield.dark{background:#000;color:#f3f4f6}
.viewfield.slate{background:radial-gradient(circle,#d7e5fb22 .8px,transparent 1px) center/19px 19px,radial-gradient(ellipse at 52% 54%,#3b4556 0%,#2b3444 54%,#232b38 100%);color:#f3f4f6}
.viewfield.dark .shading,.viewfield.dark .view-pill,.viewfield.dark .camera,.viewfield.dark .atom-pick{background:rgba(24,28,36,.92);border-color:#353d4b;color:#eef1f6}
.viewfield.dark .camera button:hover{background:#28303d}
.elements i.rainbow-bar{width:18px;height:7px;border-radius:99px;background:linear-gradient(90deg,#4040ff,#40ffff,#40ff40,#ffff40,#ff4040)}
.elements i.rmsf-bar{width:22px;height:7px;border-radius:99px;background:linear-gradient(90deg,#2563ab,#5298ce,#ced4da,#eb8658,#cc2e24)}
.foot-toggle{display:inline-flex;align-items:center;gap:5px;color:#4a525e;font:.75rem var(--mono);cursor:pointer;margin-left:auto}
.foot-toggle:not([hidden])~.foot-toggle{margin-left:0}
.foot-toggle input{accent-color:#ae4e18;cursor:pointer}
.view-heading{position:absolute;inset:14px 16px auto;z-index:2;display:flex;justify-content:space-between;align-items:flex-start;gap:12px;pointer-events:none}
.view-heading h1{margin:0;font-size:1.35rem;line-height:1.18;letter-spacing:-.03em;color:#1b2028}
.formula-line{margin-top:3px;font:500 .8125rem/1.35 var(--type);color:#5c636f;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.chem-formula{color:#3d4450;letter-spacing:.005em;font-variant-numeric:tabular-nums}
.chem-coef{font-weight:400;color:#59606a}
.chem-formula sub,.chem-formula sup{font-size:.72em;line-height:0;position:relative;vertical-align:baseline;font-weight:500;font-variant-numeric:tabular-nums}
.chem-formula sub{bottom:-.22em;padding:0 .06em 0 .015em}
.chem-formula sup{top:-.44em;padding-left:.03em}
.chem-formula sub+sup{margin-left:-.06em}
.chem-dot{margin:0 .3em;color:#6c7482;font-weight:700}
.formula-sep{width:1px;height:11px;background:#c2c9d4;flex:none}
.atom-count{font:400 .75rem var(--type);color:#6c7482;font-variant-numeric:tabular-nums}
.viewfield.dark .view-heading h1{color:#f3f4f6}
.viewfield.dark .formula-line,.viewfield.dark .chem-coef,.viewfield.dark .chem-dot,.viewfield.dark .atom-count{color:#c3c9d1}
.viewfield.dark .chem-formula{color:#eef1f6}
.viewfield.dark .formula-sep{background:#505c70}
.view-options{display:flex;align-items:center;gap:6px;flex-wrap:wrap;justify-content:flex-end;pointer-events:auto}
.selectbox{position:relative;display:inline-flex;align-items:center}
.selectbox>.glyph:first-child{position:absolute;left:9px;width:14px;pointer-events:none;opacity:.85}
.selectbox>.glyph:last-child{position:absolute;right:7px;width:13px;pointer-events:none;opacity:.8}
.shading,.view-pill{height:31px;border-radius:6px;border:1px solid #d5dae2;background:rgba(255,255,255,.92);color:#232830;font-size:.79rem;font-weight:550;box-shadow:0 1px 2px rgba(15,20,28,.04)}
.shading:hover,.view-pill:hover{background:#f5f7fa;border-color:#b8c1ce}
.shading select{appearance:none;-webkit-appearance:none;height:100%;border:0;background:transparent;color:inherit;font:inherit;padding:0 24px 0 28px;cursor:pointer;z-index:1}
.shading option{background:#fff;color:#1e242d}
.view-pill{display:inline-flex;align-items:center;gap:5px;padding:0 9px}
.view-pill[aria-pressed=true]{background:#fff3e8;border-color:#c66a2b;color:#9a4312}
#structure{display:block;width:100%;height:100%;outline:none}
.atom-pick{position:absolute;left:14px;bottom:12px;padding:4px 9px;border-radius:5px;background:rgba(255,255,255,.94);color:#1d222a;border:1px solid #cfd5df;font:.78rem var(--mono)}
.camera{position:absolute;right:14px;bottom:12px;z-index:2;display:flex;align-items:center;gap:2px;padding:3px;border-radius:7px;background:rgba(255,255,255,.92);color:#363d48;border:1px solid #d7dce4}
.camera button{display:grid;place-items:center;width:27px;height:27px;border:0;border-radius:5px;background:transparent;color:inherit}
.camera button:hover{background:#eef1f6}
.view-foot{display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:7px 16px;background:#fff;border-top:1px solid #eceff4;font-size:.78rem;color:#505864}
.elements{display:flex;align-items:center;gap:9px;flex-wrap:wrap;font-family:var(--mono)}
.elements span{display:inline-flex;align-items:center;gap:5px}
.elements i{width:8px;height:8px;border-radius:99px;display:inline-block;box-shadow:0 0 0 1px rgba(21,27,37,.16)}
.secondary{margin-right:auto}.secondary i{width:13px;height:6px;border-radius:2px}.secondary b{font-weight:400;color:#717985}
.player{padding:9px 16px 11px;background:#fafbfc;border-top:1px solid #e6e9ef}
.player-top{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:6px;font-size:.8rem;font-weight:600;color:#222730}
.timeline{display:flex;align-items:center;gap:8px}
.timeline button{display:grid;place-items:center;width:30px;height:28px;border-radius:5px;border:1px solid #cfd5df;background:#fff;color:#bc581e}
.timeline button:hover{background:#fff4ec;border-color:#d99b72}
.timeline select{height:28px;border-radius:5px;border:1px solid #cfd5df;background:#fff;color:#2b313b;padding:0 6px;font-size:.78rem}
.timeline input[type=range]{flex:1;accent-color:#bc581e}
#frame-index{font:.76rem var(--mono);color:#515966;min-width:108px;text-align:right}
.meta-head{margin:16px 0 10px}
.result-meta{font:.73rem var(--mono);text-transform:uppercase;letter-spacing:.05em;color:var(--soft)}
.meta-head h2{margin:3px 0 0;font-size:1.15rem;letter-spacing:-.02em}
.measurements{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:9px;margin:12px 0 14px}
.measurements>div{padding:11px 13px;border-radius:8px;border:1px solid var(--line);background:#fff}
.measurements small{display:block;font-size:.75rem;color:var(--soft)}
.measurements strong{display:block;margin-top:3px;font:650 .98rem/1.25 var(--mono)}
footer{margin-top:22px;padding-top:12px;border-top:1px solid var(--line);display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:.78rem;color:var(--soft)}
${safeCss}
</style>
</head>
<body>
<div class="shell">
  <header class="mast">
    <div class="brand"><span>SO3LR</span><span class="badge">Simulation report</span></div>
    <a id="open-workbench" class="open-link" href="${escapeHtml(payloadDoc.openUrl)}" target="_blank" rel="noopener"><em data-glyph="external"></em><span>Open in SO3LR</span></a>
  </header>
  <div id="note-box" class="note-box" hidden><strong>Collaborator note</strong><span id="note-text"></span></div>
  <section class="viewer">
    <div class="viewfield" id="viewfield">
      <div class="view-heading">
        <div><h1 id="structure-title">${escapeHtml(s.name)}</h1><div class="formula-line" id="molecular-info"></div></div>
        <div class="view-options">
          <label class="selectbox shading"><em data-glyph="cube"></em><select id="mode" aria-label="Display style"><option value="tube">Tube</option><option value="richardson" selected>Richardson</option><option value="ribbon">Ribbon</option><option value="3d">3D</option><option value="cartoon">Cartoon</option><option value="illustrative">Illustrative</option><option value="ball">Ball &amp; stick</option><option value="sticks">Sticks</option><option value="space">Space-filling</option><option value="wire">Wireframe</option><option value="points">Points</option></select><em data-glyph="down"></em></label>
          <label class="selectbox shading"><em data-glyph="palette"></em><select id="color-mode" aria-label="Color scheme"><option value="auto" selected>Auto</option><option value="rainbow">Rainbow</option><option value="chain">Chain</option><option value="pymol">SSE (PyMOL)</option><option value="jmol">SSE (Jmol)</option><option value="rmsf" disabled>Mobility (RMSF)</option><option value="element">Element</option></select><em data-glyph="down"></em></label>
          <button id="draw-sketch" class="view-pill" type="button" aria-pressed="false"><em data-glyph="brush"></em><span>Draw</span></button>
        </div>
      </div>
      <canvas id="structure" tabindex="0"></canvas>
      <div class="atom-pick" id="atom-pick" hidden></div>
      <div class="camera">
        <button title="Zoom out" aria-label="Zoom out" id="smaller" type="button"><em data-glyph="minus"></em></button>
        <button title="Zoom in" aria-label="Zoom in" id="larger" type="button"><em data-glyph="plus"></em></button>
        <button title="Reset camera" aria-label="Reset camera" id="reset" type="button"><em data-glyph="fit"></em></button>
      </div>
    </div>
    <div class="view-foot">
      <div id="elements" class="elements"></div>
      <div id="secondary" class="elements secondary" hidden></div>
      <span id="cell-info" hidden></span>
      <label id="water-control" class="foot-toggle" hidden><input id="water-toggle" type="checkbox" checked><span>Show water</span></label>
      <label id="hbond-control" class="foot-toggle" hidden><input id="hbond-toggle" type="checkbox"><span id="hbond-label">H-bonds</span></label>
      <label id="proton-control" class="foot-toggle" hidden><input id="proton-toggle" type="checkbox"><span id="proton-label">H⁺</span></label>
    </div>
    <div class="player" id="player" hidden>
      <div class="player-top"><span id="trajectory-name">Saved trajectory</span><span id="frame-count"></span></div>
      <div class="timeline">
        <button id="animate" type="button" aria-label="Play trajectory"><em data-glyph="play"></em></button>
        <select id="playback-speed" aria-label="Playback speed"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select>
        <input id="scrub" type="range" min="0" max="0" value="0">
        <span id="frame-index"></span>
      </div>
    </div>
  </section>
  <div class="meta-head"><div id="provenance" class="result-meta"></div><h2 id="report-heading">${escapeHtml(titleText)}</h2></div>
  <div id="measurements" class="measurements" hidden></div>
  <section id="trajectory-analysis" hidden></section>
  <footer><span>SO3LR · Offline report</span><span id="timestamp"></span></footer>
</div>
<script id="so3lr-payload" type="application/octet-stream">${toBase64(gz)}</script>
<script type="module">
${safeJs}

const { elementName } = __atomic;
const { lattice } = __cell;
const { secondaryClasses, cartoonClasses, cartoonLabels, cartoonClass, cartoonColor, chainColor } = __secondary;
const { createScene, tint, LARGE_ATOM_LIMIT } = __renderer;
const { alignedView } = __alignment;
const { createAnalysis, formatTime } = __analysis;
const { glyph, mountGlyphs } = __glyphs;

mountGlyphs();
const byId = id => document.getElementById(id);
const renderChemFormula = (str, charge = 0) => {
  const wrap = document.createElement('span');
  wrap.className = 'chem-formula';
  const full = str || '';
  const hasExplicitCharge = /\\^\\d*[+-]$|[A-Za-z)\\]]\\d*[+-]$/.test(full);
  const q = (!hasExplicitCharge && Number.isInteger(charge) && charge !== 0)
    ? '^' + (Math.abs(charge) > 1 ? Math.abs(charge) : '') + (charge > 0 ? '+' : '-')
    : '';
  const terms = String(full + q).split(/\\s*·\\s*/).filter(Boolean);
  terms.forEach((term, idx) => {
    if (idx > 0) { const dot = document.createElement('span'); dot.className = 'chem-dot'; dot.textContent = '·'; wrap.append(dot); }
    let rest = term.trim();
    const coef = /^(\\d[\\d,]*)\\s+(.+)$/.exec(rest);
    if (coef) { const c = document.createElement('span'); c.className = 'chem-coef'; c.textContent = coef[1] + '\\u2009'; wrap.append(c); rest = coef[2]; }
    let chargeText = '';
    const expQ = /\\^(\\d*[+-])$/.exec(rest);
    if (expQ) { chargeText = expQ[1]; rest = rest.slice(0, expQ.index); }
    else if (/[A-Za-z)\\]](\\d*[+-])$/.test(rest)) { const b = /(\\d*[+-])$/.exec(rest); chargeText = b[1]; rest = rest.slice(0, b.index); }
    const re = /([A-Za-z()[\\]–]+)|(\\d+)/g;
    let m;
    while ((m = re.exec(rest)) !== null) {
      if (m[1]) wrap.append(document.createTextNode(m[1]));
      else if (m[2]) { const sub = document.createElement('sub'); sub.textContent = m[2]; wrap.append(sub); }
    }
    if (chargeText) { const sup = document.createElement('sup'); sup.textContent = chargeText.replace('-', '−'); wrap.append(sup); }
  });
  return wrap;
};

// the decoder of share.mjs
const MAX_DECOMPRESSED_BYTES = ${MAX_DECOMPRESSED_BYTES};
${[fromBase64, readStreamCapped, gunzipBytes, unpackTrajectoryPayload].join('\n')}
const doc = unpackTrajectoryPayload(await gunzipBytes(fromBase64(byId('so3lr-payload').textContent.trim())));
const { structure: s, result: r, config: c = {}, view = {}, dsspCodes = null } = doc;
if (typeof doc.openUrl === 'string' && (doc.openUrl.startsWith('https://') || doc.openUrl.startsWith('http://'))) byId('open-workbench').href = doc.openUrl;
if (doc.note) { byId('note-box').hidden = false; byId('note-text').textContent = doc.note; }
if (doc.createdAt) byId('timestamp').textContent = new Date(doc.createdAt).toLocaleString();
{
  const sep = document.createElement('span'); sep.className = 'formula-sep'; sep.setAttribute('aria-hidden', 'true');
  const cnt = document.createElement('span'); cnt.className = 'atom-count'; cnt.textContent = s.elements.length.toLocaleString('en-US') + ' atoms';
  byId('molecular-info').replaceChildren(renderChemFormula(s.display_formula || s.formula, s.display_formula ? 0 : (s.charge ?? 0)), sep, cnt);
}
byId('provenance').textContent = [doc.provenance, c.model, Number.isInteger(c.multiplicity) && c.multiplicity > 1 ? '2S+1 = ' + c.multiplicity : '', r.md?.integrator, r.optimizer].filter(Boolean).join(' · ');
if (s.cell) { byId('cell-info').hidden = false; byId('cell-info').textContent = 'Unit cell · periodic in 3D'; }

if (doc.metrics?.length) {
  const host = byId('measurements');
  host.hidden = false;
  for (const [label, val] of doc.metrics) {
    const d = document.createElement('div');
    const sm = document.createElement('small'); sm.textContent = label;
    const st = document.createElement('strong'); st.textContent = val;
    d.append(sm, st); host.append(d);
  }
}

const MIN_CARTOON_RESIDUES = 10;
const backboneModes = new Set(['tube','richardson','ribbon','3d','cartoon']);
const ribbonOnlyModes = new Set(['richardson','ribbon','3d','cartoon']);
const drawModes = new Set(['tube','richardson','ribbon','3d','illustrative']);
const paperOverride = typeof view.paper === 'boolean' ? view.paper : null;
let lastCodes = null, playback = 0;

const scene = createScene(byId('structure'), {
  onSelect: idx => {
    if (scene.getMeasure?.()?.atoms?.length >= 2) return;
    const p = byId('atom-pick');
    p.hidden = idx == null;
    if (idx != null) p.textContent = elementName(s.elements[idx]) + ' ' + (idx + 1);
  },
  onMeasure: m => {
    const p = byId('atom-pick');
    if (!m || m.atoms.length < 2) { if (!m) p.hidden = true; return; }
    p.hidden = false;
    p.textContent = m.atoms.map(i => s.elements[i] + (i + 1)).join('–') + ' · ' + m.text;
  },
  onHBonds: count => {
    const lbl = byId('hbond-label');
    if (lbl) lbl.textContent = byId('hbond-toggle')?.checked && count > 0 ? 'H-bonds · ' + count : 'H-bonds';
  },
  onProtons: info => {
    const lbl = byId('proton-label');
    if (!lbl) return;
    if (!byId('proton-toggle')?.checked || !info?.active) { lbl.textContent = 'H⁺'; return; }
    const parts = [];
    const eigen = Math.max(0, (info.nH3O || 0) - (info.nZundel || 0));
    if (eigen > 0) parts.push(eigen + ' H₃O⁺');
    if (info.nZundel > 0) parts.push(info.nZundel + ' H₅O₂⁺');
    if (info.nOH > 0) parts.push(info.nOH + ' OH⁻');
    lbl.textContent = parts.length ? 'H⁺ · ' + parts.join(' · ') : 'H⁺';
  },
  onDrawDone: () => byId('draw-sketch').setAttribute('aria-pressed', 'false'),
  insets: () => {
    const c = byId('structure').getBoundingClientRect(), box = el => el ? el.getBoundingClientRect() : { bottom: c.top, top: c.bottom, left: c.right };
    const top = Math.max(0, box(byId('viewfield').querySelector('.view-heading')).bottom - c.top);
    const cam = box(byId('viewfield').querySelector('.camera'));
    return { top: top + 4, bottom: Math.max(0, c.bottom - cam.top) + 6, camWidth: Math.max(0, c.right - cam.left) + 8 };
  },
});

const loaded = scene.load(s.elements, s.coordinates, s.cell ?? null, { given: s.view === 'as-given', coil: s.cartoon_coil });
const rmsfInfo = r.analysis?.rmsf;
const hasRmsf = Boolean(rmsfInfo?.per_residue_flat?.length && loaded.residues === rmsfInfo.per_residue_flat.length);
if (hasRmsf) scene.setResidueMobility(rmsfInfo.per_residue_flat, [rmsfInfo.min_A, rmsfInfo.max_A]);
const mode = byId('mode'), colorMode = byId('color-mode'), large = s.elements.length > LARGE_ATOM_LIMIT;
for (const opt of mode.options) opt.disabled = ribbonOnlyModes.has(opt.value) ? loaded.residues < MIN_CARTOON_RESIDUES : (opt.value === 'tube' ? (large && loaded.residues < MIN_CARTOON_RESIDUES) : (large && opt.value !== 'points'));
for (const opt of colorMode.options) {
  if (['pymol','jmol'].includes(opt.value)) opt.disabled = loaded.residues < MIN_CARTOON_RESIDUES;
  else if (opt.value === 'rmsf') opt.disabled = !hasRmsf;
}
if (scene.hasSolvatedWater()) {
  byId('water-control').hidden = false;
  const initW = typeof view.water === 'boolean' ? view.water : true;
  byId('water-toggle').checked = initW;
  scene.setShowWater(initW);
  byId('water-toggle').onchange = () => scene.setShowWater(byId('water-toggle').checked);
}
if (scene.hasHBondPotential()) {
  byId('hbond-control').hidden = false;
  byId('hbond-toggle').checked = Boolean(view.hbonds);
  scene.setShowHBonds(Boolean(view.hbonds));
  byId('hbond-toggle').onchange = () => scene.setShowHBonds(byId('hbond-toggle').checked);
}
if (scene.hasProtonWater()) {
  byId('proton-control').hidden = false;
  const initP = typeof view.protons === 'boolean' ? view.protons : Boolean(r.analysis?.protons);
  byId('proton-toggle').checked = initP;
  scene.setProtonTrajectory(r.analysis?.protons ?? null, Number.isInteger(view.frame) ? view.frame : 0);
  scene.setShowProtons(initP);
  byId('proton-toggle').onchange = () => {
    const on = byId('proton-toggle').checked;
    if (!on) byId('proton-label').textContent = 'H⁺';
    scene.setShowProtons(on);
  };
}
byId('draw-sketch').disabled = large && loaded.residues < MIN_CARTOON_RESIDUES;
const vStyle = view.style;
if (vStyle && [...mode.options].some(o => o.value === vStyle && !o.disabled)) mode.value = vStyle;
else mode.value = loaded.residues >= MIN_CARTOON_RESIDUES ? 'richardson' : (large ? 'points' : 'illustrative');
const vColor = ({'ss:pymol':'pymol','ss:jmol':'jmol',so3lr:'auto',mobility:'rmsf'}[view.color] ?? view.color);
if (vColor && [...colorMode.options].some(o => o.value === vColor && !o.disabled)) colorMode.value = vColor;

// a legend entry: a swatch (a colour, or a class for the rainbow), its text and a count
function legendItem(text, {color, className = '', count} = {}) {
  const item = document.createElement('span');
  if (color || className) {
    const swatch = document.createElement('i');
    swatch.className = className;
    if (color) swatch.style.background = color;
    item.append(swatch);
  }
  item.append(text);
  if (count !== undefined) { const b = document.createElement('b'); b.textContent = String(count); item.append(' ', b); }
  return item;
}

const isPaper = () => paperOverride !== null ? paperOverride : !['3d','cartoon'].includes(mode.value);
function renderSecondaryLegend(codes) {
  lastCodes = codes;
  const host = byId('secondary');
  if (!codes || !backboneModes.has(mode.value) || loaded.residues < MIN_CARTOON_RESIDUES) { host.hidden = true; return; }
  const counts = {};
  for (const ch of codes) { const cl = cartoonClass(ch); counts[cl] = (counts[cl] || 0) + 1; }
  const listed = cartoonClasses.filter(k => k === 'H' || k === 'G' || counts[k] > 0);
  const cVal = colorMode.value;
  const pal = (cVal === 'auto' || cVal === 'so3lr') ? 'so3lr' : (['pymol','jmol'].includes(cVal) ? cVal : null);
  const items = [];
  if (pal === 'so3lr') {
    for (const k of listed) items.push(legendItem(secondaryClasses[k].name, {color: cartoonColor(k, pal), count: counts[k] ?? 0}));
  } else if (pal) {
    for (const [k, count] of [['H', (counts.H ?? 0) + (counts.G ?? 0) + (counts.I ?? 0)], ...(counts.E > 0 ? [['E', counts.E]] : []), ['C', counts.C ?? 0]]) {
      items.push(legendItem(cartoonLabels[k], {color: cartoonColor(k, pal), count}));
    }
  } else {
    if (cVal === 'chain' && loaded.chains > 1) {
      for (let i = 0; i < Math.min(loaded.chains, 6); i++) items.push(legendItem('Chain ' + String.fromCharCode(65 + i), {color: chainColor(i)}));
    } else if (cVal === 'rainbow') items.push(legendItem('N → C', {className: 'rainbow-bar'}));
    else if (cVal === 'rmsf' && hasRmsf) {
      const [rLo, rHi] = rmsfInfo.max_A > rmsfInfo.min_A ? [rmsfInfo.min_A, rmsfInfo.max_A] : [0, Math.max(0.5, rmsfInfo.max_A)];
      items.push(legendItem('RMSF ' + rLo.toFixed(2) + '–' + rHi.toFixed(2) + ' Å', {className: 'rmsf-bar'}));
    }
    for (const k of listed) items.push(legendItem(secondaryClasses[k].name, {count: counts[k] ?? 0}));
  }
  host.replaceChildren(...items);
  host.hidden = !items.length;
}
function applyStyle() {
  const onPaper = isPaper(), vf = byId('viewfield');
  vf.classList.toggle('dark', !onPaper);
  vf.classList.toggle('slate', !onPaper && mode.value === 'cartoon');
  scene.setPaper(onPaper);
  scene.setColorMode(colorMode.value);
  scene.style(mode.value);
  const isBackbone = (ribbonOnlyModes.has(mode.value) || (mode.value === 'tube' && loaded.residues >= MIN_CARTOON_RESIDUES)) && loaded.residues >= MIN_CARTOON_RESIDUES;
  const elHost = byId('elements');
  if (colorMode.value === 'rmsf' && hasRmsf) {
    if (!isBackbone) {
      const [rLo, rHi] = rmsfInfo.max_A > rmsfInfo.min_A ? [rmsfInfo.min_A, rmsfInfo.max_A] : [0, Math.max(0.5, rmsfInfo.max_A)];
      elHost.replaceChildren(legendItem('RMSF ' + rLo.toFixed(2) + '–' + rHi.toFixed(2) + ' Å', {className: 'rmsf-bar'}));
      elHost.hidden = false;
    } else {
      elHost.replaceChildren();
      elHost.hidden = true;
    }
  } else {
    const shownSyms = [...new Set(s.elements)].sort().filter(sym => !isBackbone || loaded.otherElements?.has(sym));
    elHost.replaceChildren(...shownSyms.map(sym => legendItem(sym, {color: tint(sym)})));
    elHost.hidden = !shownSyms.length;
  }
  renderSecondaryLegend(lastCodes);
}
mode.onchange = applyStyle;
colorMode.onchange = applyStyle;
byId('draw-sketch').onclick = () => {
  if (scene.isDrawing()) { scene.stopDraw(true); return; }
  if (!drawModes.has(mode.value)) {
    const target = loaded.residues >= MIN_CARTOON_RESIDUES ? 'richardson' : 'illustrative';
    if ([...mode.options].some(o => o.value === target && !o.disabled)) { mode.value = target; applyStyle(); }
  }
  byId('draw-sketch').setAttribute('aria-pressed', 'true');
  scene.animateDraw();
};
byId('larger').onclick = () => scene.zoom(1.18);
byId('smaller').onclick = () => scene.zoom(1 / 1.18);
byId('reset').onclick = () => scene.reset();

const frames = r.frames ?? [s.coordinates];
const stabilize = s.id === 'ala15_folded' || r.analysis?.peptide?.residue_count === 15;
const frameCoords = i => stabilize ? alignedView(frames[i], frames[0], s.elements).positions : frames[i];

const analysis = createAnalysis(byId('trajectory-analysis'), {
  onFrame: i => { stopPlay(); showFrame(i); },
  onColorMode: val => {
    const opt = [...colorMode.options].find(o => o.value === val && !o.disabled);
    if (opt) { colorMode.value = val; applyStyle(); }
  },
  onHighlightHBond: pair => scene.setHighlightedHBond(pair),
  onSelectPair: atoms => scene.setMeasuredAtoms(atoms),
  onSelectProtonHop: frameIdx => {
    stopPlay();
    if (!byId('proton-control').hidden && !byId('proton-toggle').checked) {
      byId('proton-toggle').checked = true;
      scene.setShowProtons(true);
    }
    showFrame(frameIdx);
  },
});
analysis.load(r);
if (frames.length > 1) {
  byId('player').hidden = false;
  byId('scrub').max = frames.length - 1;
  if (r.scan) byId('trajectory-name').textContent = (r.scan.relaxed ? 'Relaxed ' : 'Rigid ') + r.scan.label + ' scan';
  byId('frame-count').textContent = frames.length + ' frames';
  if (!s.cell) scene.cover(frames.map((_, i) => frameCoords(i)));
}

function showFrame(i, drawScene = true) {
  const idx = Math.max(0, Math.min(frames.length - 1, i));
  byId('scrub').value = idx;
  const cell = r.cells?.[idx] ?? s.cell ?? null;
  const codes = dsspCodes?.[idx] ?? null;
  scene.setProtonFrame(idx);
  if (drawScene) scene.positions(frameCoords(idx), null, cell, codes);
  renderSecondaryLegend(codes);
  analysis.frame(idx);
  const t = r.times_fs?.[idx];
  const scanVal = r.scan?.values?.[idx];
  byId('frame-index').textContent = Number.isFinite(scanVal)
    ? scanVal.toFixed(r.scan.unit === 'Å' ? 2 : 1) + r.scan.unit + ' · ' + (idx + 1) + ' / ' + frames.length
    : Number.isFinite(t)
      ? formatTime(t) + ' / ' + formatTime(r.times_fs.at(-1))
      : 'Frame ' + (idx + 1) + ' / ' + frames.length;
}
function stopPlay() {
  cancelAnimationFrame(playback); playback = 0;
  const btn = byId('animate');
  btn.replaceChildren(glyph('play'));
  btn.title = 'Play trajectory';
  btn.setAttribute('aria-label', 'Play trajectory');
}
byId('scrub').oninput = e => { stopPlay(); showFrame(+e.target.value); };
byId('animate').onclick = () => {
  if (playback) { stopPlay(); return; }
  const end = frames.length - 1;
  if (+byId('scrub').value >= end) showFrame(0);
  const btn = byId('animate');
  btn.replaceChildren(glyph('pause'));
  btn.title = 'Pause trajectory';
  btn.setAttribute('aria-label', 'Pause trajectory');
  let pos = +byId('scrub').value, prev = performance.now();
  let cachedIdx = -1, pA = null, pB = null, blend = null;
  const cellLat = !r.cells && s.cell && !large ? lattice(s.cell) : null;
  function tick(now) {
    pos += Math.max(0, now - prev) * 30 * Number(byId('playback-speed').value) / 1000;
    prev = now;
    const idx = Math.min(end, Math.floor(pos));
    const alpha = pos - idx;
    const willBlend = idx < end && alpha > 0.001 && !r.cells && (!s.cell || cellLat);
    if (idx !== +byId('scrub').value) showFrame(idx, !willBlend);
    if (willBlend) {
      if (cachedIdx !== idx) {
        pA = cachedIdx + 1 === idx && pB ? pB : frameCoords(idx);
        pB = frameCoords(idx + 1);
        cachedIdx = idx;
      }
      const n = pA.length, w = 1 - alpha;
      if (!blend || blend.length !== n) blend = Array.from({length: n}, () => [0, 0, 0]);
      if (cellLat) {
        for (let k = 0; k < n; k++) {
          const a = pA[k], b = pB[k], dst = blend[k];
          const dp = cellLat.cart(cellLat.fractions([b[0]-a[0], b[1]-a[1], b[2]-a[2]]).map(u => u - Math.round(u)));
          dst[0] = a[0] + alpha*dp[0]; dst[1] = a[1] + alpha*dp[1]; dst[2] = a[2] + alpha*dp[2];
        }
      } else {
        for (let k = 0; k < n; k++) {
          const a = pA[k], b = pB[k], dst = blend[k];
          dst[0] = w*a[0] + alpha*b[0]; dst[1] = w*a[1] + alpha*b[1]; dst[2] = w*a[2] + alpha*b[2];
        }
      }
      scene.positions(blend, null, s.cell ?? null, dsspCodes?.[idx] ?? null, !s.cell);
    }
    if (idx >= end) { if (willBlend) showFrame(end); stopPlay(); }
    else playback = requestAnimationFrame(tick);
  }
  playback = requestAnimationFrame(tick);
};

applyStyle();
showFrame(Number.isInteger(view.frame) ? view.frame : (r.scan?.min_index ?? frames.length - 1));
if (r.scan?.atoms?.length >= 2) scene.setMeasuredAtoms(r.scan.atoms);
<\/script>
</body>
</html>`;
}

export async function loadRemoteShared(url) {
  const parsed = new URL(url, location.href);
  if (!['http:', 'https:'].includes(parsed.protocol)) throw Error('Unsupported trajectory URL scheme.');
  const res = await fetch(parsed.href);
  if (!res.ok) throw Error('Could not fetch shared trajectory (' + res.status + ').');
  const bytes = res.body ? await readStreamCapped(res.body, MAX_DECOMPRESSED_BYTES) : new Uint8Array(await res.arrayBuffer());
  const raw = await gunzipBytes(bytes);
  return received(raw[0] === 0x7b ? JSON.parse(new TextDecoder().decode(raw)) : unpackTrajectoryPayload(raw));
}

export function makeEmbedSnippet({ shareUrl }) {
  const url = new URL(String(shareUrl || PUBLIC_WORKBENCH_URL));
  url.searchParams.set('embed', '1');
  const escaped = url.href.replace(/&/g, '&amp;').replace(/"/g, '&quot;');
  return `<iframe src="${escaped}" width="100%" height="560" style="border:1px solid #d7dadf;border-radius:12px" loading="lazy" allowfullscreen></iframe>`;
}

export function makeNotebookSnippet({ reportFilename, shareUrl }) {
  const fnLit = JSON.stringify(String(reportFilename || 'so3lr-report.html'));
  const urlLit = JSON.stringify(String(shareUrl || 'https://so3lr.github.io/gui/'));
  return `# JupyterLab / VS Code / Colab — embed the self-contained offline HTML artifact via srcdoc
import html
from pathlib import Path
from IPython.display import HTML, IFrame

doc = html.escape(Path(${fnLit}).read_text(encoding="utf-8"), quote=True)
HTML(f'<div><iframe srcdoc="{doc}" width="100%" height="760" style="border:1px solid #dcdfe4;border-radius:10px"></iframe></div>')
# Or embed the live shared URL directly (no local file needed):
# IFrame(src=${urlLit}, width="100%", height=760)

# Marimo — drop into a reactive cell:
# import marimo as mo
# from pathlib import Path
# mo.iframe(Path(${fnLit}).read_text(encoding="utf-8"), width="100%", height="760px")`;
}
