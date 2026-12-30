// RFD4-Proteina / AlphaFold 3 / Boltz-2 Design Physics Auditor & Cross-App Handoff Bridge.
// Supports ?cif_url=..., #cif=<gzip-base64>, local .cif/.pdb drops, and bundled biomolecular presets
// (RCSB PDB 1BPI, 1UBQ, 1HRC, 1FKB, 1STP and RFD4-Proteina h3pt11_hit09 phospho-H3 binder, BSD-3).
import {
  parseBiomolFile,
  protonateBiomol,
} from './protonate.mjs';
import { decodedBytes } from './download.mjs';

export const RFD4_PRESETS = [
  {
    id: '1bpi',
    title: 'BPTI (1BPI)',
    subtitle: 'First MD protein · 58 residues · 3 disulfides',
    filename: '1bpi-bpti.cif',
    path: './paper-data/1bpi-bpti.cif',
    displayName: 'BPTI (1BPI)',
    ligandLabel: null,
    source: 'RCSB PDB 1BPI (Parkin et al., Acta Cryst. D 1996; first MD protein: McCammon, Gelin & Karplus, Nature 1977)',
    sourceUrl: 'https://doi.org/10.1038/267585a0',
  },
  {
    id: '1ubq',
    title: 'Ubiquitin (1UBQ)',
    subtitle: 'Canonical α/β-grasp fold · 76 residues',
    filename: '1ubq-ubiquitin.cif',
    path: './paper-data/1ubq-ubiquitin.cif',
    displayName: 'Ubiquitin (1UBQ)',
    ligandLabel: null,
    source: 'RCSB PDB 1UBQ (Vijay-Kumar, Bugg & Cook, J. Mol. Biol. 1987)',
    sourceUrl: 'https://doi.org/10.1016/0022-2836(87)90679-6',
  },
  {
    id: '1hrc',
    title: 'Cytochrome c + heme (1HRC)',
    subtitle: 'Covalent Fe-heme c · 104 residues',
    filename: '1hrc-cytochrome-c.cif',
    path: './paper-data/1hrc-cytochrome-c.cif',
    displayName: 'Cytochrome c + heme (1HRC)',
    ligandLabel: 'Heme c',
    source: 'RCSB PDB 1HRC (Bushnell, Louie & Brayer, J. Mol. Biol. 1990)',
    sourceUrl: 'https://doi.org/10.1016/0022-2836(90)90200-6',
  },
  {
    id: '1fkb',
    title: 'FKBP12–rapamycin (1FKB)',
    subtitle: 'Immunophilin + macrocycle · 107 residues',
    filename: '1fkb-fkbp12.cif',
    path: './paper-data/1fkb-fkbp12.cif',
    displayName: 'FKBP12–rapamycin (1FKB)',
    ligandLabel: 'Rapamycin',
    source: 'RCSB PDB 1FKB (Van Duyne et al., J. Am. Chem. Soc. 1991)',
    sourceUrl: 'https://doi.org/10.1021/ja00019a057',
  },
  {
    id: 'h3pt11-tpo',
    title: 'RFD4 Phospho-H3 binder (TPO)',
    subtitle: 'De novo binder + pThr11 histone tail · 113 residues',
    filename: 'rfd4-h3pt11-tpo.cif',
    path: './paper-data/rfd4-h3pt11-tpo.cif',
    displayName: 'RFD4 Phospho-H3 binder (TPO)',
    ligandLabel: null,
    source: 'RFD4-Proteina h3pt11_hit09 (Corley et al., bioRxiv 2026, BSD-3), pre-relaxed with SO3LR Tauri-M',
    sourceUrl: 'https://doi.org/10.64898/2026.11.12.766037',
  },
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
  includeIons = true,
  includeWaters = 'auto',
  displayName = null,
} = {}) {
  const parsed = parseBiomolFile(text, filename);
  if (displayName) parsed.name = displayName;
  const NUCLEIC_RES = new Set(['DA', 'DT', 'DG', 'DC', 'DI', 'DU', 'A', 'U', 'G', 'C', 'I']);
  const structure = protonateBiomol(parsed, {
    pH,
    includeIons,
    includeWaters,
  });

  // Exclude canonical DNA/RNA nucleotides from small-molecule ligand reports
  const isNucleicRes = (r) => NUCLEIC_RES.has(String(r?.resName || '').toUpperCase());
  const nucleicReports = structure.biomol.ligandReports.filter(isNucleicRes);
  const nonNucleicLigands = structure.biomol.ligandReports.filter((l) => !isNucleicRes(l));
  const nucleicCharge = nucleicReports.reduce((sum, r) => sum + (r.charge ?? 0), 0);
  const nonNucleicLigandCharge = nonNucleicLigands.reduce((sum, r) => sum + (r.charge ?? 0), 0);
  const primaryLigand = nonNucleicLigands.length
    ? [...nonNucleicLigands].sort((a, b) => b.heavyAtoms - a.heavyAtoms)[0]
    : null;
  const totalResidues = parsed.chains.reduce((s, c) => s + c.residueCount, 0);

  return {
    rawText: text,
    filename,
    displayName: displayName || structure.name,
    pH,
    parsed,
    structure,
    unsolvatedStructure: structure,
    rawCoordinates: structure.coordinates.map((p) => [...p]),
    solvatedStructure: null,
    isRelaxed: false,
    relaxReport: null,
    solvationReport: null,
    solutePartialCharges: null,
    primaryLigand,
    summary: {
      name: structure.name,
      format: parsed.format.toUpperCase(),
      chainCount: parsed.chains.length,
      totalResidues,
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
      chargeBreakdown: {
        ...structure.biomol.chargeBreakdown,
        nucleic: nucleicCharge,
        ligands: nonNucleicLigandCharge,
      },
      looksLikePlddt: parsed.looksLikePlddt,
      meanBfactor: parsed.meanBfactor,
      chainReports: structure.biomol.chainReports,
      ligandReports: nonNucleicLigands,
      ionReports: structure.biomol.ionReports,
      waterReports: structure.biomol.waterReports,
    },
  };
}
