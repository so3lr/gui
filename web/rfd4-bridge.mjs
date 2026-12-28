// RFD4-Proteina / AlphaFold 3 / Boltz-2 Design Physics Auditor & Cross-App Handoff Bridge.
// Supports ?cif_url=..., #cif=<gzip-base64>, local .cif/.pdb drops, and bundled presets
// (RCSB PDB 1STP streptavidin-biotin complex and rfd4-2kl8.cif from sokrypton/rfd4-proteina-webgpu, MIT).
import {
  parseBiomolFile,
  protonateBiomol,
  cropActiveSitePocket,
} from './protonate.mjs';
import { decodedBytes } from './download.mjs';

export const RFD4_PROTEINA_URL = 'https://web.rfd4-proteina.org/';
export const LARGE_COMPLEX_HEAVY_THRESHOLD = 400;

export const RFD4_PRESETS = [
  {
    id: '1stp-biotin',
    title: 'Streptavidin–biotin (1STP)',
    subtitle: 'β-barrel + biotin · 121 residues',
    filename: '1stp-streptavidin-biotin.cif',
    path: './paper-data/1stp-streptavidin-biotin.cif',
    displayName: 'Streptavidin–biotin (1STP)',
    ligandLabel: 'Biotin',
    source: 'RCSB PDB 1STP (Weber et al., Science 1989)',
    sourceUrl: 'https://doi.org/10.1126/science.2911722',
  },
  {
    id: '2kl8',
    title: 'RFD4 2KL8 miniprotein',
    subtitle: 'α/β scaffold · 59 residues',
    filename: 'rfd4-2kl8.cif',
    path: './paper-data/rfd4-2kl8.cif',
    displayName: 'RFD4 2KL8 miniprotein',
    ligandLabel: null,
    source: 'RFD4-Proteina (Corley et al., bioRxiv 2026 · sokrypton/rfd4-proteina-webgpu, MIT)',
    sourceUrl: 'https://doi.org/10.64898/2026.11.12.766037',
  },
];

function base64ToBytes(b64) {
  // Accept both URL-safe base64url (-, _) and standard base64 (+, /), with or without padding
  const normalized = b64.replace(/-/g, '+').replace(/_/g, '/').replace(/\s+/g, '');
  const pad = normalized.length % 4 === 0 ? '' : '='.repeat(4 - (normalized.length % 4));
  const bin = atob(normalized + pad);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function bytesToBase64Url(bytes) {
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

async function gunzipBytes(bytes) {
  if (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    if (typeof DecompressionStream !== 'function') {
      throw new Error('This browser does not support gzip decompression for #cif= links.');
    }
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }
  return bytes;
}

export async function encodeCifHash(cifText) {
  const raw = new TextEncoder().encode(cifText);
  if (typeof CompressionStream === 'function') {
    const stream = new Blob([raw]).stream().pipeThrough(new CompressionStream('gzip'));
    const gz = new Uint8Array(await new Response(stream).arrayBuffer());
    return '#cif=' + bytesToBase64Url(gz);
  }
  return '#cif=' + bytesToBase64Url(raw);
}

export async function decodeCifHash(hash) {
  if (!hash || !hash.startsWith('#cif=')) return null;
  const payload = hash.slice(5).trim();
  if (!payload) return null;
  const rawBytes = base64ToBytes(payload);
  const plainBytes = await gunzipBytes(rawBytes);
  const text = new TextDecoder().decode(plainBytes);
  if (!text.trim()) throw new Error('The #cif= handoff payload is empty.');
  return { text, filename: 'rfd4-handoff.cif', source: 'Cross-app #cif= handoff' };
}

export async function fetchRemoteCif(urlStr) {
  const clean = String(urlStr || '').trim();
  if (!clean) throw new Error('Empty cif_url parameter.');
  let parsedUrl;
  try { parsedUrl = new URL(clean, typeof location !== 'undefined' ? location.href : undefined); } catch {
    throw new Error('Invalid cif_url address.');
  }
  if (!['https:', 'http:'].includes(parsedUrl.protocol)) {
    throw new Error('Only HTTP(S) URLs are allowed for cif_url.');
  }
  const resp = await fetch(parsedUrl.href);
  if (!resp.ok) throw new Error(`Could not fetch remote structure (HTTP ${resp.status}).`);
  const buf = await decodedBytes(resp);
  const text = new TextDecoder().decode(buf);
  const seg = parsedUrl.pathname.split('/').filter(Boolean).pop() || 'remote-design.cif';
  const filename = seg.replace(/\.gz$/i, '');
  return { text, filename, source: `Fetched from ${parsedUrl.hostname}` };
}

export async function readCifHandoff(loc = typeof location !== 'undefined' ? location : null) {
  if (!loc) return null;
  if (loc.hash && loc.hash.startsWith('#cif=')) {
    return decodeCifHash(loc.hash);
  }
  const params = new URLSearchParams(loc.search || '');
  const cifUrl = params.get('cif_url');
  if (cifUrl) {
    return fetchRemoteCif(cifUrl);
  }
  return null;
}

export async function loadRfd4Preset(presetId = '1stp-biotin') {
  const preset = RFD4_PRESETS.find((p) => p.id === presetId) ?? RFD4_PRESETS[0];
  const url = new URL(preset.path, import.meta.url);
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Could not load the ${preset.title} preset.`);
  const text = await resp.text();
  return {
    ...preset,
    text,
    source: preset.source || 'Bundled structure preset',
  };
}

export function prepareDesignAudit(text, filename = 'design.cif', {
  pH = 7.4,
  cropPocket = 'auto', // 'auto' | true | false
  ligandKey = null,
  pocketRadiusA = 6.5,
  includeIons = true,
  includeWaters = 'auto',
  displayName = null,
} = {}) {
  const parsed = parseBiomolFile(text, filename);
  if (displayName) parsed.name = displayName;
  const NUCLEIC_RES = new Set(['DA', 'DT', 'DG', 'DC', 'DI', 'DU', 'A', 'U', 'G', 'C', 'I']);
  const hasLigand = parsed.ligands.some((l) => !NUCLEIC_RES.has(String(l.resName || '').toUpperCase()));
  const isLargeComplex = parsed.heavyAtomCount > LARGE_COMPLEX_HEAVY_THRESHOLD;
  const shouldCrop = hasLigand && (cropPocket === true || (cropPocket === 'auto' && isLargeComplex));
  const workingParsed = shouldCrop
    ? cropActiveSitePocket(parsed, ligandKey, pocketRadiusA)
    : parsed;
  const structure = protonateBiomol(workingParsed, {
    pH,
    capCropped: shouldCrop,
    includeIons,
    includeWaters,
  });

  // Exclude canonical DNA/RNA nucleotides from small-molecule ligand reports / strain audits
  const isNucleicRes = (r) => NUCLEIC_RES.has(String(r?.resName || '').toUpperCase());
  const nucleicReports = structure.biomol.ligandReports.filter(isNucleicRes);
  const nonNucleicLigands = structure.biomol.ligandReports.filter((l) => !isNucleicRes(l));
  const primaryLigand = nonNucleicLigands.length
    ? [...nonNucleicLigands].sort((a, b) => b.heavyAtoms - a.heavyAtoms)[0]
    : null;
  const fragmentSplit = nonNucleicLigands.length ? structure.biomol.fragmentSplit : null;

  return {
    rawText: text,
    filename,
    displayName: displayName || structure.name,
    parsed,
    workingParsed,
    structure,
    unsolvatedStructure: structure,
    rawCoordinates: structure.coordinates.map((p) => [...p]),
    solvatedStructure: null,
    isRelaxed: false,
    relaxReport: null,
    solvationReport: null,
    solutePartialCharges: null,
    isLargeComplex,
    canCropPocket: hasLigand && parsed.chains.length > 0,
    isCropped: shouldCrop,
    pocketRadiusA,
    primaryLigand,
    fragmentSplit,
    summary: {
      name: structure.name,
      format: parsed.format.toUpperCase(),
      chainCount: parsed.chains.length,
      totalResidues: parsed.chains.reduce((s, c) => s + c.residueCount, 0),
      keptResidues: workingParsed.isCroppedPocket ? workingParsed.keptResidues : parsed.chains.reduce((s, c) => s + c.residueCount, 0),
      nucleicCount: nucleicReports.length,
      ligandCount: nonNucleicLigands.length,
      ionCount: parsed.ions.length,
      waterCount: structure.biomol.waterCount,
      originalHeavyCount: parsed.heavyAtomCount,
      originalHCount: parsed.hydrogenCount,
      needsProtonation: parsed.needsProtonation,
      addedHCount: structure.biomol.addedHydrogenCount,
      addedHeavyCount: structure.biomol.addedHeavyCount,
      internalBreakCount: structure.biomol.internalBreakCount ?? 0,
      disulfideBonds: structure.biomol.disulfideBonds ?? [],
      metalCoordinations: structure.biomol.metalCoordinations ?? [],
      geometryAudit: structure.biomol.geometryAudit ?? null,
      totalAtoms: structure.elements.length,
      charge: structure.charge,
      multiplicity: structure.multiplicity,
      chargeBreakdown: structure.biomol.chargeBreakdown,
      looksLikePlddt: parsed.looksLikePlddt,
      meanBfactor: parsed.meanBfactor,
      chainReports: structure.biomol.chainReports,
      ligandReports: nonNucleicLigands,
      ionReports: structure.biomol.ionReports,
      waterReports: structure.biomol.waterReports,
    },
  };
}

export function formatMetalCoordSummary(before = [], after = null, maxItems = 4) {
  if (!before?.length) return '';
  const items = before.map((mc, idx) => {
    const d0 = mc.distA;
    const d1 = after?.[idx]?.distA;
    const delta = Number.isFinite(d1) ? Math.abs(d1 - d0) : 0;
    const label = `${mc.metalElement}–${mc.ligLabel}`;
    const distTxt = Number.isFinite(d1) ? `${d0.toFixed(2)}→${d1.toFixed(2)} Å` : `${d0.toFixed(2)} Å`;
    return { text: `${label} ${distTxt}`, delta, d0 };
  });
  // Prioritize largest geometric corrections or shortest metal bonds
  items.sort((a, b) => (b.delta - a.delta) || (a.d0 - b.d0));
  return items.slice(0, maxItems).map((it) => it.text).join(' · ');
}
