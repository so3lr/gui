import {createScene,tint,neighbors,LARGE_ATOM_LIMIT,CHARGE_STOPS,HIRSHFELD_STOPS,FORCE_STOPS} from './renderer.mjs';
import {defaultMultiplicity,elementName,symbols,validateMultiplicity} from './atomic-data.mjs';
import {lattice} from './cell.mjs';
import {secondaryClasses,cartoonClasses,cartoonLabels,cartoonClass,cartoonColor,chainColor,MOBILITY_STOPS,smoothSecondary,loadDssp} from './secondary.mjs';
import {alignedView} from './alignment.mjs';
import {createAnalysis,formatTime} from './analysis.mjs';
import {glyph,mountGlyphs} from './glyphs.mjs';
import {decodedBytes} from './download.mjs';
import {findDefaultDihedral} from './pes-scan.mjs';

// Match chemistry.mjs atomLimits inline so initial boot does not pull chemistry.mjs.
const atomLimits = { browser: 256, gpu: 10000 };
let chemistryMod = null, browserAnalysisMod = null, shareMod = null;
const loadChemistry = () => (chemistryMod ??= import('./chemistry.mjs'));
const loadBrowserAnalysis = () => (browserAnalysisMod ??= import('./browser-analysis.mjs'));
const loadShare = () => (shareMod ??= import('./share.mjs'));

const byId = name => document.getElementById(name);
const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const scrollBehavior = () => reducedMotion() ? 'auto' : 'smooth';
const taskLabel = {energy:'Single-point energy',relax:'Geometry optimization',md:'Molecular dynamics',scan:'1D PES scan',trajectory:'Imported trajectory',structure:'Molecular structure'};
const EV_A_TO_PN = 1602.176634;
const TUG_K = 6.0, TUG_FMAX = 18.0, TUG_DAMP = 0.92;
function announce(text) {
  const el = byId('sr-status');
  if (!el || !text) return;
  el.textContent = '';
  requestAnimationFrame(() => { el.textContent = text; });
}
const sourceFrames = new Map();
const journal = [];
let activeJob=null;
let cancelBrowserRun=null, toggleBrowserPause=null;
let molecule, engine = false, working = false, shown = null, shownPhysicsScale = null;
// Browser forces: SO3LR on the GPU through WebGPU where it can run, else the so3lr CPU engine's
// kernels (browser-force.mjs); ?engine=kernels picks the CPU kernels.
const browserForces = new URLSearchParams(location.search).get('engine') === 'kernels' ? 'kernels' : 'webgpu';
let focusIndices=null;
// the examples in the menu (a page made of separate peptides runs each on its example's page)
let exampleItems=[];
let selectedAtom = null, currentMeasure = null, lastAtomPickText = '', lastAtomPickSig = '', playback = 0, toastTimeout = 0;
let smilesRequest = null, trajectoryRequest = null, hostStatus = null, engineCheck;
let tugEnabled = false, pesRelaxed = true;
let liveMdPull = null, pullThrottleTimer = 0;
let sculptState = null, sculptReqSeq = 0;

function node(name,text,cls) {
  const element = document.createElement(name);
  if (text!==undefined) element.textContent = text;
  if (cls) element.className = cls;
  return element;
}
function swatch(color) {
  const mark = node('i');
  mark.style.background = color;
  return mark;
}
function prettyFormula(text) {
  return (text==='H3N'?'NH3':text).replace(/\d/g,n=>'₀₁₂₃₄₅₆₇₈₉'[n]);
}
function flash(text) {
  clearTimeout(toastTimeout);
  byId('notice').textContent = text;
  byId('notice').hidden = false;
  toastTimeout = setTimeout(()=>byId('notice').hidden=true,4500);
}
function download(name,content,type) {
  const url = URL.createObjectURL(new Blob([content],{type}));
  const link = node('a');
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(()=>URL.revokeObjectURL(url),5000);
}
async function request(route,options) {
  const response = await fetch(route,options);
  if (!response.ok) {
    let reason;
    try { reason = (await response.json()).error; } catch {}
    throw new Error(reason || 'Request failed ('+response.status+').');
  }
  return response.json();
}
const post = (route,body,signal) => request(route,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal});
const jobRoute = (id,action) => 'api/jobs/'+encodeURIComponent(id)+(action?'/'+action:'');
function showError(error) {
  byId('job-error').hidden=false;byId('job-error').textContent=error.message;
}
// A packed recording (recording_pack.py): gzip of a uint32 byte length, that much JSON (the
// recording without its frames) and every position as int16 thousandths of an ångström, each the
// change from the previous frame, x of all frames and atoms, then y, then z, low bytes first.
// About half the download of the same frames in JSON, with exactly the same numbers.
async function loadRecording(route) {
  const response=await fetch(route);
  if(!response.ok)throw new Error('Request failed ('+response.status+').');
  const bytes=new Uint8Array(await decodedBytes(response));
  if(!bytes.length)throw new Error('The saved recording is empty.');
  const size=new DataView(bytes.buffer,bytes.byteOffset,4).getUint32(0,true);
  const saved=JSON.parse(new TextDecoder().decode(bytes.subarray(4,4+size)));
  const {frames_encoding:{decimals,frames:count,atoms},...result}=saved.result;
  const data=bytes.subarray(4+size), n=3*count*atoms, scale=10**decimals;
  if(data.length!==2*n)throw new Error('The saved recording is incomplete.');
  const frames=Array.from({length:count},()=>Array.from({length:atoms},()=>[0,0,0]));
  for(let axis=0,i=0;axis<3;axis++){
    const sum=new Int32Array(atoms);
    for(let f=0;f<count;f++)for(let a=0;a<atoms;a++,i++){
      sum[a]+=(data[i]|data[n+i]<<8)<<16>>16;
      frames[f][a][axis]=sum[a]/scale;
    }
  }
  saved.result={...result,frames};
  return saved;
}
mountGlyphs();
const MIN_CARTOON_RESIDUES = 10;
const backboneModes = new Set(['tube','richardson','ribbon','3d','cartoon']);
const ribbonOnlyModes = new Set(['richardson','ribbon','3d','cartoon']);
const drawModes = new Set(['tube','richardson','ribbon','3d','illustrative']);
const normalizeColorParam = c => ({'ss:pymol':'pymol','ss:jmol':'jmol',so3lr:'auto',mobility:'rmsf'}[c] ?? c);
const initParams = new URLSearchParams(location.search);
let paperOverride = initParams.has('paper') ? !['0','false','dark'].includes(initParams.get('paper')) : null;
const initStyle = initParams.get('style');
let preferredBackboneStyle = backboneModes.has(initStyle) ? initStyle : 'richardson';
let preferredAtomStyle = initStyle && !ribbonOnlyModes.has(initStyle) ? initStyle : 'illustrative';
let startupExplicitStyle = initStyle;
let startupProtons = initParams.has('protons') ? ['1', 'true'].includes(initParams.get('protons')) : null;
const initColor = normalizeColorParam(initParams.get('color'));
if (initColor && [...byId('color-mode').options].some(o => o.value === initColor)) {
  byId('color-mode').value = initColor;
}
let currentResidues = 0, currentChains = 0, lastSecondaryCodes = null;
// '3d' defaults to black (#000000) and classic 'cartoon' defaults to SO3LR's starry slate backdrop; all other looks sit on white paper (#ffffff).
const isPaperActive = () => paperOverride !== null ? paperOverride : !['3d','cartoon'].includes(byId('mode').value);
const activeSsePalette = () => {
  const c = byId('color-mode').value;
  return c === 'auto' || c === 'so3lr' ? 'so3lr' : (c === 'pymol' || c === 'jmol' ? c : null);
};

function formatProtonLabel(info) {
  if (!info?.active) return 'H⁺';
  const parts = [];
  const eigen = Math.max(0, (info.nH3O || 0) - (info.nZundel || 0));
  if (eigen > 0) parts.push(`${eigen} H₃O⁺`);
  if (info.nZundel > 0) parts.push(`${info.nZundel} H₅O₂⁺`);
  if (info.nOH > 0) parts.push(`${info.nOH} OH⁻`);
  return parts.length ? 'H⁺ · ' + parts.join(' · ') : 'H⁺';
}

const scene = createScene(byId('structure'),{
  onSelect(index){selectedAtom=index==null?null:(focusIndices?.[index]??index);describeAtom();},
  onMeasure(m){
    currentMeasure=m?{...m,atoms:m.atoms.map(i=>focusIndices?.[i]??i)}:null;
    describeAtom();
  },
  onSecondary:showSecondary,
  onHBonds(count){
    const lbl=byId('hbond-label');
    if(lbl)lbl.textContent=byId('hbond-toggle')?.checked && count>0?'H-bonds · '+count:'H-bonds';
  },
  onProtons(info){
    const lbl=byId('proton-label');
    if(lbl)lbl.textContent=byId('proton-toggle')?.checked?formatProtonLabel(info):'H⁺';
  },
  onDrawDone(){byId('draw-sketch').setAttribute('aria-pressed','false');},
  onPullStart:handlePullStart,
  onPullMove:handlePullMove,
  onPullEnd:handlePullEnd,
  // the heading (title, formula, display options) and the camera buttons lie over the canvas edges
  insets(){
    const c=byId('structure').getBoundingClientRect(), box=el=>el.getBoundingClientRect();
    const top=Math.max(0,box(byId('structure-title')).bottom-c.top,box(byId('molecular-info')).bottom-c.top,
      box(document.querySelector('.view-options')).bottom-c.top);
    const cam=box(document.querySelector('.camera'));
    return {top:top+4,bottom:Math.max(0,c.bottom-cam.top)+6,camWidth:Math.max(0,c.right-cam.left)+8};
  }});
// Residues in each secondary-structure class (and active py2Dmol colour legend) of the frame shown.
let lastSecondaryLegendKey='';
function showSecondary(codes){
  lastSecondaryCodes=codes;
  if(!codes)return;
  const counts={};
  for(const code of codes){const k=cartoonClass(code);counts[k]=(counts[k]||0)+1;}
  const listed=cartoonClasses.filter(k=>k==='H'||k==='G'||counts[k]>0);
  const pal=activeSsePalette(), colorVal=byId('color-mode').value;
  const legendKey=[pal,colorVal,currentChains,molecule?.id,...listed.map(k=>k+':'+(counts[k]??0)),'C:'+(counts.C??0)].join('|');
  if(legendKey===lastSecondaryLegendKey)return;
  lastSecondaryLegendKey=legendKey;
  const items=[];
  const add=(mark,text,count)=>{
    const item=node('span');
    if(mark)item.append(mark);
    item.append(text);
    if(count!==undefined)item.append(' ',node('b',String(count)));
    items.push(item);
  };
  if(pal && pal!=='so3lr'){
    for(const [k,n] of [['H',(counts.H??0)+(counts.G??0)+(counts.I??0)],...(counts.E>0?[['E',counts.E]]:[]),['C',counts.C??0]])add(swatch(cartoonColor(k,pal)),cartoonLabels[k],n);
  }else{
    if(!pal && colorVal==='chain' && currentChains>1){
      const partNames=molecule?.parts?.length===currentChains?molecule.parts.map(p=>p.name):null;
      for(let c=0;c<Math.min(currentChains,6);c++)add(swatch(chainColor(c)),partNames?.[c]??'Chain '+String.fromCharCode(65+c));
    }else if(!pal && colorVal==='rainbow')add(node('i',undefined,'rainbow-bar'),'N → C');
    for(const k of listed)add(pal&&swatch(cartoonColor(k,'so3lr')),secondaryClasses[k].name,counts[k]??0);
  }
  byId('secondary').replaceChildren(...items);
}
// The cartoon's classes for each frame of the trajectory shown, smoothed so that playback does
// not flicker; the analysis plots keep each frame's own DSSP.
let calm=null;
async function smoothShown(entry){
  if(calm?.entry===entry && calm.codes?.length===entry.result.frames.length)return;
  calm=null;
  const r=entry.result;
  if(r.frames.length<3)return;
  const series=await scene.secondarySeries(
    r.frames.map((c,k)=>visiblePositions(molecule,c,r.cells?.[k]??molecule.cell)),
    focusIndices ? null : r.cells
  );
  if(!series||shown!==entry)return;
  calm={entry,codes:smoothSecondary(series)};
  changeFrame(+byId('scrub').value, true, 'none');
}
let otherElements=null;
function syncBackdrop(){
  const onPaper=isPaperActive(), style=byId('mode').value, vf=document.querySelector('.viewfield');
  vf.classList.toggle('dark',!onPaper);
  vf.classList.toggle('slate',!onPaper && style==='cartoon');
  scene.setPaper(onPaper);
  for(const span of byId('elements').children){
    span.querySelector('i').style.background=tint(span.dataset.symbol);
  }
}
const PHYSICS_COLOR_MODES = new Set(['charge', 'hirshfeld', 'force']);
const supportedElements = new Set(symbols.slice(1));
const SNAPSHOT_PROBE_CACHE_MAX = 64;
const snapshotProbeCache = new Map();
const entryTokens = new WeakMap();
let nextEntryToken = 1;
let snapshotProbeSeq = 0;
let snapshotProbeWorkerId = 0;
let snapshotProbeInFlight = false;
let snapshotProbeTimer = 0;
let snapshotProbeTargetKey = null;
let snapshotProbePendingFollowup = false;
let snapshotProbeLoading = false;
let snapshotProbeError = null;
let playbackElectronicFallback = null;
let sceneHasDipole = false;

const rampCss = stops => `linear-gradient(90deg,${stops.map(([t, hex]) => `${hex} ${(t * 100).toFixed(0)}%`).join(',')})`;
function frameForces(result, index) {
  if (!result) return null;
  if (result.frame_forces?.[index]) return result.frame_forces[index];
  const last = (result.frames?.length ?? 1) - 1;
  return index === last && result.forces?.length ? result.forces : null;
}
function sliceVisible(arr) {
  if (!arr) return null;
  return focusIndices ? focusIndices.map(i => arr[i]) : arr;
}
function entryKeyFor(struct, entry) {
  const target = entry ?? struct;
  if (!target || typeof target !== 'object') return 'none';
  let tok = entryTokens.get(target);
  if (!tok) {
    tok = `${struct?.id || 'mol'}#${nextEntryToken++}`;
    entryTokens.set(target, tok);
  }
  return tok;
}
function coordFingerprint(coords) {
  if (!coords?.length) return '0';
  const n = coords.length;
  let h1 = 0x811c9dc5 >>> 0;
  let h2 = 0x01000193 >>> 0;
  const step = n <= 2048 ? 1 : Math.max(1, Math.floor(n / 1024));
  const mixCoord = (pt) => {
    for (let k = 0; k < 3; k++) {
      const q = Math.round((pt[k] || 0) * 1e4) | 0;
      h1 = Math.imul(h1 ^ q, 0x01000193) >>> 0;
      h2 = Math.imul(h2 ^ (q >>> 16) ^ (q << 16), 0x85ebca6b) >>> 0;
    }
  };
  for (let i = 0; i < n; i += step) mixCoord(coords[i]);
  if (step > 1) mixCoord(coords[n - 1]);
  return `${n}:${h1.toString(36)}:${h2.toString(36)}`;
}
function cellFingerprint(cell) {
  if (!cell) return '';
  return cell.flat().map(v => Math.round((v || 0) * 1e4)).join(',');
}
function cacheGetProbe(key) {
  const hit = snapshotProbeCache.get(key);
  if (hit === undefined) return null;
  snapshotProbeCache.delete(key);
  snapshotProbeCache.set(key, hit);
  return hit;
}
function cacheSetProbe(key, value) {
  if (snapshotProbeCache.has(key)) snapshotProbeCache.delete(key);
  else if (snapshotProbeCache.size >= SNAPSHOT_PROBE_CACHE_MAX) {
    const oldest = snapshotProbeCache.keys().next().value;
    if (oldest !== undefined) snapshotProbeCache.delete(oldest);
  }
  snapshotProbeCache.set(key, value);
}
function activeFrameIndex() {
  if (!shown?.result?.frames?.length) return 0;
  return Math.max(0, Math.min(shown.result.frames.length - 1, +byId('scrub').value || 0));
}
function snapshotProbeSupport(structure) {
  if (typeof Worker === 'undefined' || !structure?.elements?.length) {
    return { any: false, electronic: false, forces: false };
  }
  if (structure.calculation_allowed === false) {
    return { any: false, electronic: false, forces: false };
  }
  const n = structure.elements.length;
  if (n < 2 || n > atomLimits.gpu) {
    return { any: false, electronic: false, forces: false };
  }
  if (!structure.elements.every(el => supportedElements.has(el))) {
    return { any: false, electronic: false, forces: false };
  }
  const periodic = isPeriodic(structure);
  if (periodic && (!structure.cell || (structure.charge ?? 0) !== 0)) {
    return { any: false, electronic: false, forces: false };
  }
  const needsGpu = periodic || n > atomLimits.browser;
  const gpuPossible = browserForces === 'webgpu' && gpuUsable !== false;
  if (needsGpu) {
    return { any: gpuPossible, electronic: gpuPossible, forces: gpuPossible };
  }
  return { any: true, electronic: gpuPossible, forces: true };
}
function snapshotProbeParams(struct, entry) {
  const periodic = Boolean(struct?.cell);
  const model = document.querySelector('input[name=potential]:checked')?.value
    || entry?.config?.model || struct?.default_model || 'so3lr-tauri-m';
  const chargeInput = byId('charge');
  const chargeVisible = chargeInput && !chargeInput.closest('label')?.hidden;
  const rawCharge = chargeVisible ? chargeInput.valueAsNumber : NaN;
  const charge = periodic
    ? 0
    : (Number.isInteger(rawCharge) ? rawCharge : (entry?.config?.charge ?? struct?.charge ?? 0));
  const multInput = byId('multiplicity');
  const multVisible = multInput && !multInput.closest('label')?.hidden;
  const rawMult = multVisible ? multInput.valueAsNumber : NaN;
  const multiplicity = periodic
    ? 1
    : (Number.isInteger(rawMult) && rawMult >= 1 && rawMult <= 11
        ? rawMult
        : (entry?.config?.multiplicity ?? struct?.multiplicity ?? defaultMultiplicity(struct?.elements, charge)));
  return { model, charge, multiplicity };
}
function computePhysicsScale({ chargeFrames, hirshfeldFrames, forceFrames }) {
  let qMax = 0, a0Min = Infinity, a0Max = -Infinity, fMax = 0, hasAny = false;
  if (chargeFrames?.length) {
    for (const frame of chargeFrames) if (frame?.length) {
      for (const q of frame) if (Number.isFinite(q)) { qMax = Math.max(qMax, Math.abs(q)); hasAny = true; }
    }
  }
  if (hirshfeldFrames?.length) {
    for (const frame of hirshfeldFrames) if (frame?.length) {
      for (const a of frame) if (Number.isFinite(a)) {
        if (a < a0Min) a0Min = a;
        if (a > a0Max) a0Max = a;
        hasAny = true;
      }
    }
  }
  if (forceFrames?.length) {
    for (const frame of forceFrames) if (frame?.length) {
      for (const v of frame) {
        const m = Math.hypot(v[0], v[1], v[2]);
        if (Number.isFinite(m)) {
          hasAny = true;
          if (m > fMax) fMax = m;
        }
      }
    }
  }
  if (!hasAny) return null;
  return {
    qMax: qMax > 0 ? Math.max(0.2, qMax) : 0.5,
    a0Min: Number.isFinite(a0Min) ? a0Min : 0.4,
    a0Max: Number.isFinite(a0Max) ? Math.max(a0Min + 0.1, a0Max) : 1.2,
    fMax: fMax > 0 ? Math.max(0.05, fMax) : 1.0,
  };
}
function computeResultPhysicsScale(result) {
  if (!result) return null;
  return computePhysicsScale({
    chargeFrames: result.partial_charges,
    hirshfeldFrames: result.hirshfeld_ratios,
    forceFrames: result.frame_forces?.length ? result.frame_forces : (result.forces?.length ? [result.forces] : null),
  });
}
const isSculptedActive = () => Boolean(sculptState?.dirty && sculptState.molecule === molecule);
function resolveActivePhysics(frameIdx = activeFrameIndex()) {
  if (!molecule) return null;
  const sculpted = isSculptedActive();
  const r = sculpted ? null : shown?.result;
  const coords = r?.frames?.[frameIdx] ?? molecule.coordinates;
  if (!coords?.length) return null;
  const cell = r?.cells?.[frameIdx] ?? r?.cell ?? molecule.cell ?? null;
  const { model, charge, multiplicity } = snapshotProbeParams(molecule, sculpted ? null : shown);
  const rCfg = sculpted ? null : shown?.config;
  const rCharge = rCfg?.charge ?? molecule.charge ?? 0;
  const rMult = molecule.cell ? 1 : (rCfg?.multiplicity ?? molecule.multiplicity ?? defaultMultiplicity(molecule.elements, rCharge));
  const resMatches = Boolean(r) && (!rCfg?.model || rCfg.model === model) && rCharge === charge && rMult === multiplicity;
  const resCharges = resMatches ? (r?.partial_charges?.[frameIdx] ?? null) : null;
  const resHirshfeld = resMatches ? (r?.hirshfeld_ratios?.[frameIdx] ?? null) : null;
  const resForces = resMatches ? (frameForces(r, frameIdx) ?? null) : null;
  const resDipole = resMatches ? (r?.dipoles_debye?.[frameIdx] ?? null) : null;
  const eKey = entryKeyFor(molecule, sculpted ? null : shown);
  const key = [
    eKey,
    frameIdx,
    coordFingerprint(coords),
    cellFingerprint(cell),
    model,
    charge,
    multiplicity,
  ].join('|');
  const probed = cacheGetProbe(key);
  const fb = playback && !probed && playbackElectronicFallback
    && playbackElectronicFallback.entryKey === eKey
    && playbackElectronicFallback.model === model
    && playbackElectronicFallback.charge === charge
    && playbackElectronicFallback.multiplicity === multiplicity
    ? playbackElectronicFallback
    : null;
  const exactCharges = resCharges ?? probed?.partial_charges ?? null;
  const exactHirshfeld = resHirshfeld ?? probed?.hirshfeld_ratios ?? null;
  const exactForces = resForces ?? probed?.forces ?? null;
  const charges = exactCharges ?? fb?.partial_charges ?? null;
  const hirshfeld = exactHirshfeld ?? fb?.hirshfeld_ratios ?? null;
  const forces = exactForces;
  const dipole = resDipole ?? probed?.dipole_debye ?? null;
  const probeScale = probed?.scale ?? fb?.scale ?? null;
  const resScale = resMatches ? shownPhysicsScale : null;
  let scale = null;
  if (resScale || probeScale) {
    const hasResQ = resMatches && Boolean(r?.partial_charges?.length);
    const hasResA = resMatches && Boolean(r?.hirshfeld_ratios?.length);
    const hasResF = resMatches && Boolean(r?.frame_forces?.length || r?.forces?.length);
    scale = {
      qMax: (hasResQ ? resScale?.qMax : probeScale?.qMax) ?? resScale?.qMax ?? probeScale?.qMax ?? 0.5,
      a0Min: (hasResA ? resScale?.a0Min : probeScale?.a0Min) ?? resScale?.a0Min ?? probeScale?.a0Min ?? 0.4,
      a0Max: (hasResA ? resScale?.a0Max : probeScale?.a0Max) ?? resScale?.a0Max ?? probeScale?.a0Max ?? 1.2,
      fMax: (hasResF ? resScale?.fMax : probeScale?.fMax) ?? resScale?.fMax ?? probeScale?.fMax ?? 1.0,
    };
  }
  return {
    key, eKey, frameIdx, coords, cell, model, charge, multiplicity,
    charges, hirshfeld, forces, dipole, scale,
    exactCharges, exactHirshfeld, exactForces,
    probed,
  };
}
function needsSnapshotProbe(phys = resolveActivePhysics()) {
  if (!molecule || !phys || activeRunHandler || activeJob || working || sculptState?.dragging) return false;
  const color = byId('color-mode').value;
  const wantForces = byId('forces-toggle').checked;
  const needCharge = color === 'charge' && !phys.exactCharges;
  const needHirshfeld = color === 'hirshfeld' && !phys.exactHirshfeld;
  const needForce = (color === 'force' || wantForces) && !phys.exactForces;
  if (!needCharge && !needHirshfeld && !needForce) return false;
  const support = snapshotProbeSupport(molecule);
  if (!support.any) return false;
  if ((needCharge || needHirshfeld) && support.electronic) return true;
  if (needForce && support.forces) return true;
  return false;
}
function cancelPendingSnapshotProbe() {
  clearTimeout(snapshotProbeTimer);
  snapshotProbeTimer = 0;
  snapshotProbeSeq++;
  snapshotProbePendingFollowup = false;
  snapshotProbeLoading = false;
  snapshotProbeError = null;
}
function applyResolvedPhysics({ redraw = true, updateDipole = false } = {}) {
  if (!molecule) return;
  const frameIdx = activeFrameIndex();
  const useShown = Boolean(shown && !isSculptedActive());
  const phys = resolveActivePhysics(frameIdx);
  const vector = phys?.dipole ?? null;
  byId('dipole-control').hidden = !vector;
  byId('dipole-label').textContent = vector ? 'Dipole · ' + Math.hypot(...vector).toFixed(2) + ' D' : 'Dipole';
  const wantDipole = Boolean(vector && byId('dipole-toggle').checked);
  const view = useShown
    ? frameView(shown.result, frameIdx, phys)
    : drawn(molecule, molecule.coordinates, molecule.cell, molecule.coordinates, vector, false, phys?.forces);
  const needPos = (!useShown || !playback) && (updateDipole || wantDipole !== sceneHasDipole || (wantDipole && redraw));
  scene.setPhysics({
    charges: sliceVisible(phys?.charges),
    hirshfeld: sliceVisible(phys?.hirshfeld),
    forces: view.forces,
    scale: phys?.scale,
  }, redraw && !needPos);
  if (needPos && redraw) {
    const classes = useShown && calm?.entry === shown ? calm.codes[frameIdx] : null;
    const shownDipole = wantDipole ? view.vector : null;
    sceneHasDipole = Boolean(shownDipole);
    scene.positions(view.positions, shownDipole, focusIndices ? null : (useShown ? view.cell : molecule.cell), classes);
  }
  syncPhysicsControls(frameIdx, phys);
  describeAtom(phys);
}
function scheduleSnapshotProbe({ immediate = false, debounceMs = 80, playbackMode = false } = {}) {
  clearTimeout(snapshotProbeTimer);
  snapshotProbeTimer = 0;
  const phys = resolveActivePhysics();
  if (!needsSnapshotProbe(phys)) {
    snapshotProbeSeq++;
    snapshotProbePendingFollowup = false;
    snapshotProbeLoading = false;
    snapshotProbeError = null;
    renderColorLegend(phys);
    return;
  }
  snapshotProbeError = null;
  if (snapshotProbeInFlight) {
    if (snapshotProbeTargetKey !== phys.key) {
      snapshotProbeSeq++;
      snapshotProbePendingFollowup = true;
    }
    snapshotProbeLoading = true;
    renderColorLegend(phys);
    return;
  }
  const seq = ++snapshotProbeSeq;
  snapshotProbeLoading = true;
  renderColorLegend(phys);
  const delay = (immediate || playbackMode) ? 0 : debounceMs;
  snapshotProbeTimer = setTimeout(() => {
    snapshotProbeTimer = 0;
    if (seq !== snapshotProbeSeq) return;
    const latest = resolveActivePhysics();
    if (!needsSnapshotProbe(latest)) {
      snapshotProbeLoading = false;
      renderColorLegend(latest);
      return;
    }
    if (snapshotProbeInFlight) {
      snapshotProbePendingFollowup = true;
      return;
    }
    dispatchSnapshotProbe(latest, seq);
  }, delay);
}
async function dispatchSnapshotProbe(phys, seq) {
  snapshotProbeInFlight = true;
  snapshotProbeTargetKey = phys.key;
  snapshotProbePendingFollowup = false;
  snapshotProbeLoading = true;
  snapshotProbeError = null;
  renderColorLegend(phys);

  const { coords, cell, model, charge, multiplicity, key, eKey } = phys;
  const struct = molecule;
  const entry = shown;
  const probeId = ++snapshotProbeWorkerId;

  try {
    if (!Number.isInteger(charge) || Math.abs(charge) > 10) {
      throw Error('Choose an integer charge from −10 to +10.');
    }
    validateMultiplicity(struct.elements, charge, multiplicity, Boolean(cell));
  } catch (err) {
    snapshotProbeInFlight = false;
    snapshotProbeTargetKey = null;
    snapshotProbeLoading = false;
    if (seq === snapshotProbeSeq) {
      snapshotProbeError = err.message;
      renderColorLegend(phys);
    }
    return;
  }

  try {
    const worker = getBrowserWorker();
    const reply = await new Promise((resolve, reject) => {
      snapshotProbeWaiters.set(probeId, { resolve, reject });
      const { id, elements } = struct;
      worker.postMessage({
        probe: {
          probeId,
          structure: {
            id,
            elements,
            coordinates: coords,
            ...(cell ? { cell, pbc: [true, true, true] } : {}),
          },
          config: {
            task: 'energy',
            model,
            charge,
            multiplicity,
            engine: browserForces,
          },
        },
      });
    });

    if (reply.engine === 'webgpu') {
      if (gpuUsable !== true) {
        gpuUsable = true;
        if (!working) { configureMethod(); updateAction(); }
      }
    } else if (reply.engine === 'kernels' && browserForces === 'webgpu') {
      if (gpuUsable !== false) {
        gpuUsable = false;
        if (!working) { configureMethod(); updateAction(); }
      }
    }

    if (!reply.skipped) {
      const partial_charges = reply.partial_charges ?? null;
      const hirshfeld_ratios = reply.hirshfeld_ratios ?? null;
      const forces = reply.forces ?? null;
      const scale = computePhysicsScale({
        chargeFrames: partial_charges ? [partial_charges] : null,
        hirshfeldFrames: hirshfeld_ratios ? [hirshfeld_ratios] : null,
        forceFrames: forces ? [forces] : null,
      });
      const probedData = {
        partial_charges, hirshfeld_ratios, forces, scale,
        energy: reply.energy,
        energy_components: reply.energy_components ?? null,
        dipole_debye: reply.dipole_debye ?? null,
        force_backend: reply.force_backend ?? null,
        engine: reply.engine ?? null,
      };
      cacheSetProbe(key, probedData);
      if (playback && entry === shown && struct === molecule && (partial_charges || hirshfeld_ratios)) {
        playbackElectronicFallback = {
          entryKey: eKey,
          model, charge, multiplicity,
          partial_charges, hirshfeld_ratios, scale,
        };
      }
      if (reply.engine === 'kernels' && struct === molecule && entry === shown) {
        const color = byId('color-mode').value;
        if ((color === 'charge' && !partial_charges) || (color === 'hirshfeld' && !hirshfeld_ratios)) {
          flash('Partial charges and Hirshfeld ratios require WebGPU; Force lens is available on CPU kernels.');
        }
      }
    }
  } catch (err) {
    if (err?.gpuUnavailable || /WebGPU|No WebGPU|subgroups|workgroup memory/i.test(err?.message || '')) {
      if (gpuUsable !== false) {
        gpuUsable = false;
        if (!working) { configureMethod(); updateAction(); }
      }
    }
    if (seq === snapshotProbeSeq) {
      snapshotProbeError = err?.message || 'Could not evaluate snapshot physics.';
      if (gpuUsable === false) flash(snapshotProbeError);
    }
  } finally {
    snapshotProbeInFlight = false;
    snapshotProbeTargetKey = null;

    if (!activeRunHandler && !activeJob && molecule) {
      const current = resolveActivePhysics();
      const stillNeeds = needsSnapshotProbe(current);
      if (snapshotProbePendingFollowup && stillNeeds && !working) {
        snapshotProbePendingFollowup = false;
        applyResolvedPhysics({ redraw: true });
        const nextSeq = ++snapshotProbeSeq;
        dispatchSnapshotProbe(current, nextSeq);
      } else {
        snapshotProbeLoading = false;
        applyResolvedPhysics({ redraw: true });
      }
    } else {
      snapshotProbeLoading = false;
      renderColorLegend();
    }
  }
}
function hillFormula(elements) {
  const counts = new Map();
  for (const el of elements) counts.set(el, (counts.get(el) ?? 0) + 1);
  const alpha = [...counts.keys()].sort();
  const order = counts.has('C') ? ['C', ...alpha.filter(x => x === 'H'), ...alpha.filter(x => x !== 'C' && x !== 'H')] : alpha;
  return order.map(el => el + (counts.get(el) > 1 ? counts.get(el) : '')).join('');
}
function detectFragments(structure, coords, totalCharge = 0, partialCharges = null) {
  if (!structure || structure.cell || structure.parts?.length > 1 || !coords?.length || structure.elements.length < 2) return null;
  const n = structure.elements.length;
  const links = neighbors(structure.elements, coords);
  const adj = Array.from({ length: n }, () => []);
  for (const [a, b] of links) { adj[a].push(b); adj[b].push(a); }
  const seen = new Uint8Array(n);
  const components = [];
  for (let i = 0; i < n; i++) {
    if (seen[i]) continue;
    const q = [i]; seen[i] = 1;
    for (let k = 0; k < q.length; k++) for (const nb of adj[q[k]]) if (!seen[nb]) { seen[nb] = 1; q.push(nb); }
    q.sort((a, b) => a - b);
    const formula = hillFormula(q.map(idx => structure.elements[idx]));
    components.push({ indices: q, formula, prettyFormula: prettyFormula(formula), count: q.length });
  }
  if (components.length < 2) return null;
  let defaultGroupA = [0];
  if (components.length >= 3) {
    const freq = new Map();
    for (const c of components) freq.set(c.formula, (freq.get(c.formula) ?? 0) + 1);
    const unique = components.map((c, i) => (freq.get(c.formula) === 1 ? i : -1)).filter(i => i >= 0);
    const repeated = [...freq.values()].some(v => v >= 2);
    if (repeated && unique.length > 0 && unique.length < components.length) defaultGroupA = unique;
  }
  const idxA = defaultGroupA.flatMap(ci => components[ci].indices);
  let defaultChargeA = 0;
  if (partialCharges?.length === n) {
    let sumA = 0;
    for (const i of idxA) sumA += partialCharges[i];
    defaultChargeA = Math.max(-10, Math.min(10, Math.round(sumA)));
    if (Math.abs(totalCharge - defaultChargeA) > 10) defaultChargeA = 0;
  } else if (totalCharge !== 0 && idxA.length === 1) {
    defaultChargeA = totalCharge;
  }
  return { components, defaultGroupA, defaultChargeA, totalCharge };
}
function renderColorLegend(phys = resolveActivePhysics()) {
  const legend = byId('color-legend');
  const color = byId('color-mode').value;
  const isPhysicsColor = PHYSICS_COLOR_MODES.has(color);
  const rmsfInfo = color === 'rmsf' ? shown?.result?.analysis?.rmsf : null;
  const hasRmsf = Boolean(rmsfInfo?.per_residue_flat?.length && currentResidues === rmsfInfo.per_residue_flat.length);
  const wantForces = byId('forces-toggle').checked;
  legend.classList.remove('loading', 'error');

  if (color === 'rmsf' && hasRmsf) {
    const lo = rmsfInfo.min_A, hi = rmsfInfo.max_A;
    const [rLo, rHi] = hi > lo ? [lo, hi] : [0, Math.max(0.5, hi)];
    legend.hidden = false;
    const bar = node('i', undefined, 'color-legend-bar');
    bar.style.background = rampCss(MOBILITY_STOPS);
    legend.replaceChildren(
      node('span', 'RMSF', 'color-legend-title'),
      node('span', rLo.toFixed(2)),
      bar,
      node('span', rHi.toFixed(2) + ' Å'),
    );
    if (wantForces && snapshotProbeLoading) {
      legend.classList.add('loading');
      legend.append(node('i', undefined, 'color-legend-dot'));
    }
    return;
  }

  if (!isPhysicsColor && !wantForces) {
    legend.hidden = true;
    legend.replaceChildren();
    return;
  }

  const hasActiveData = color === 'charge' ? Boolean(phys?.charges?.length)
    : color === 'hirshfeld' ? Boolean(phys?.hirshfeld?.length)
    : color === 'force' ? Boolean(phys?.forces?.length)
    : Boolean(phys?.forces?.length);

  if (snapshotProbeError && !hasActiveData) {
    legend.hidden = false;
    legend.classList.add('error');
    legend.replaceChildren(node('span', snapshotProbeError));
    return;
  }

  if (snapshotProbeLoading && !hasActiveData) {
    legend.hidden = false;
    legend.classList.add('loading');
    legend.replaceChildren(
      node('i', undefined, 'color-legend-dot'),
      node('span', 'Evaluating snapshot physics…'),
    );
    return;
  }

  if (!isPhysicsColor || !phys?.scale || !hasActiveData) {
    legend.hidden = true;
    legend.replaceChildren();
    return;
  }

  legend.hidden = false;
  const bar = node('i', undefined, 'color-legend-bar' + (color === 'charge' ? ' diverging' : ''));
  if (color === 'charge') {
    const qm = phys.scale.qMax;
    bar.style.background = rampCss(CHARGE_STOPS);
    legend.replaceChildren(
      node('span', 'q', 'color-legend-title'),
      node('span', '−' + qm.toFixed(2)),
      bar,
      node('span', '+' + qm.toFixed(2) + ' e'),
    );
  } else if (color === 'hirshfeld') {
    const { a0Min, a0Max } = phys.scale;
    bar.style.background = rampCss(HIRSHFELD_STOPS);
    legend.replaceChildren(
      node('span', 'α/α⁰', 'color-legend-title'),
      node('span', a0Min.toFixed(2)),
      bar,
      node('span', a0Max.toFixed(2)),
    );
  } else {
    const fm = phys.scale.fMax;
    bar.style.background = rampCss(FORCE_STOPS);
    legend.replaceChildren(
      node('span', '|F|', 'color-legend-title'),
      node('span', '0'),
      bar,
      node('span', fm.toFixed(2) + ' eV/Å'),
    );
  }
  if (snapshotProbeLoading) {
    legend.classList.add('loading');
    legend.append(node('i', undefined, 'color-legend-dot'));
  }
}
function syncPhysicsControls(frameIdx = activeFrameIndex(), phys = null) {
  const support = molecule ? snapshotProbeSupport(molecule) : { any: false, electronic: false, forces: false };
  const activePhys = phys ?? resolveActivePhysics(frameIdx);
  const canCharge = Boolean(activePhys?.charges?.length || support.electronic);
  const canHirshfeld = Boolean(activePhys?.hirshfeld?.length || support.electronic);
  const canForce = Boolean(activePhys?.forces?.length || support.forces);
  const picker = byId('color-mode');
  for (const opt of picker.options) {
    if (opt.value === 'charge') opt.disabled = !canCharge;
    else if (opt.value === 'hirshfeld') opt.disabled = !canHirshfeld;
    else if (opt.value === 'force') opt.disabled = !canForce;
  }
  if (picker.selectedOptions[0]?.disabled) {
    picker.value = 'auto';
    scene.setColorMode('auto');
    if (lastSecondaryCodes) showSecondary(lastSecondaryCodes);
  }
  const fCtrl = byId('forces-control');
  fCtrl.hidden = !canForce;
  if (!canForce && byId('forces-toggle').checked) {
    byId('forces-toggle').checked = false;
    scene.setShowForces(false);
  }
  renderColorLegend(activePhys);
  const hidesElements = PHYSICS_COLOR_MODES.has(picker.value) || picker.value === 'rmsf';
  const key = [...byId('elements').children];
  if (hidesElements) byId('elements').hidden = true;
  else byId('elements').hidden = key.every(span => span.style.display === 'none');
}
function showStyle(){
  const style=byId('mode').value, color=byId('color-mode').value;
  syncBackdrop();
  scene.setColorMode(color);
  scene.style(style);
  const isBackbone=backboneModes.has(style) && currentResidues>=MIN_CARTOON_RESIDUES;
  const hidesElements=PHYSICS_COLOR_MODES.has(color) || color==='rmsf';
  byId('secondary').hidden=!isBackbone;
  if(lastSecondaryCodes)showSecondary(lastSecondaryCodes);
  // Backbone styles draw no protein atoms: their element key lists only the other atoms' elements.
  const key=[...byId('elements').children];
  for(const span of key)span.style.display=isBackbone&&!otherElements?.has(span.dataset.symbol)?'none':'';
  byId('elements').hidden=hidesElements || key.every(span=>span.style.display==='none');
  const hasVisibleH = key.some(span => span.dataset.symbol === 'H' && span.style.display !== 'none');
  byId('h-toggle-control').hidden = !hasVisibleH;
  renderColorLegend();
}

const analysis=createAnalysis(byId('trajectory-analysis'),{
  onFrame(index){if(shown){haltPlayback();changeFrame(index,true,'debounce');}},
  onFragmentInteraction(opts){return runFragmentInteraction(opts);},
  onColorMode(val){
    const picker=byId('color-mode');
    const opt=[...picker.options].find(o=>o.value===val && !o.disabled);
    if(!opt)return;
    picker.value=val;
    showStyle();
    byId('viewer').scrollIntoView({block:'nearest',behavior:scrollBehavior()});
  },
  onHighlightHBond(pair){
    if(!pair){scene.setHighlightedHBond(null);return;}
    const mapped=focusIndices?pair.map(i=>focusIndices.indexOf(i)):pair;
    if(mapped.some(i=>i<0))return;
    scene.setHighlightedHBond(mapped);
  },
  onSelectPair(atoms){
    if(!atoms?.length)return;
    const mapped=focusIndices?atoms.map(i=>focusIndices.indexOf(i)):atoms;
    if(mapped.some(i=>i<0))return;
    scene.setMeasuredAtoms(mapped);
  },
  onSelectProtonHop(frameIdx){
    if(!shown)return;
    haltPlayback();
    if(focusIndices && byId('structure-scope').value!=='cell'){
      byId('structure-scope').value='cell';
      displayStructure(molecule);
    }
    if(!byId('proton-control').hidden && !byId('proton-toggle').checked){
      byId('proton-toggle').checked=true;
      scene.setShowProtons(true);
    }
    changeFrame(frameIdx,true,'debounce');
    byId('viewer').scrollIntoView({block:'nearest',behavior:scrollBehavior()});
  },
});

function syncMobility(analysisObj) {
  const rmsf=analysisObj?.rmsf;
  const hasRmsf=Boolean(rmsf?.per_residue_flat?.length && currentResidues===rmsf.per_residue_flat.length);
  const picker=byId('color-mode');
  const rmsfOpt=[...picker.options].find(o=>o.value==='rmsf');
  if(rmsfOpt)rmsfOpt.disabled=!hasRmsf;
  scene.setResidueMobility(hasRmsf?rmsf.per_residue_flat:null, hasRmsf?[rmsf.min_A,rmsf.max_A]:null);
  if(!hasRmsf && picker.value==='rmsf'){picker.value='auto';showStyle();}
  else if(picker.value==='rmsf')renderColorLegend();
}

function computeCvSeries(frames, cells, defaultCell, atoms) {
  const F=frames.length, k=atoms.length;
  const values=new Array(F);
  const mic=(lat,a,b)=>{
    const d=[b[0]-a[0],b[1]-a[1],b[2]-a[2]];
    if(!lat)return d;
    return lat.cart(lat.fractions(d).map(u=>u-Math.round(u)));
  };
  let cachedCell=null, cachedLat=null;
  const getLat=c=>{
    if(!c)return null;
    if(c===cachedCell)return cachedLat;
    cachedCell=c;
    try{cachedLat=lattice(c);}catch{cachedLat=null;}
    return cachedLat;
  };
  for(let f=0;f<F;f++){
    const fr=frames[f], lat=getLat(cells?.[f]??defaultCell);
    if(k===2){
      const v=mic(lat,fr[atoms[0]],fr[atoms[1]]);
      values[f]=Math.hypot(v[0],v[1],v[2]);
    }else if(k===3){
      const u=mic(lat,fr[atoms[1]],fr[atoms[0]]), v=mic(lat,fr[atoms[1]],fr[atoms[2]]);
      const lu=Math.hypot(u[0],u[1],u[2])||1, lv=Math.hypot(v[0],v[1],v[2])||1;
      const cos=(u[0]*v[0]+u[1]*v[1]+u[2]*v[2])/(lu*lv);
      values[f]=(Math.acos(Math.max(-1,Math.min(1,cos)))*180)/Math.PI;
    }else if(k===4){
      const b0=mic(lat,fr[atoms[1]],fr[atoms[0]]), b1Raw=mic(lat,fr[atoms[1]],fr[atoms[2]]), b2=mic(lat,fr[atoms[2]],fr[atoms[3]]);
      const l1=Math.hypot(b1Raw[0],b1Raw[1],b1Raw[2])||1;
      const b1=[b1Raw[0]/l1,b1Raw[1]/l1,b1Raw[2]/l1];
      const d0=b0[0]*b1[0]+b0[1]*b1[1]+b0[2]*b1[2], d2=b2[0]*b1[0]+b2[1]*b1[1]+b2[2]*b1[2];
      const vx=b0[0]-d0*b1[0], vy=b0[1]-d0*b1[1], vz=b0[2]-d0*b1[2];
      const wx=b2[0]-d2*b1[0], wy=b2[1]-d2*b1[1], wz=b2[2]-d2*b1[2];
      const cx=b1[1]*vz-b1[2]*vy, cy=b1[2]*vx-b1[0]*vz, cz=b1[0]*vy-b1[1]*vx;
      values[f]=(Math.atan2(cx*wx+cy*wy+cz*wz,vx*wx+vy*wy+vz*wz)*180)/Math.PI;
    }
  }
  return values;
}

function trackMeasuredCv() {
  if(!shown || !molecule || !(currentMeasure?.atoms?.length>=2) || !(shown.result?.frames?.length>1))return;
  const atoms=[...currentMeasure.atoms];
  const label=atoms.map(i=>molecule.elements[i]+(i+1)).join('–');
  const values=computeCvSeries(shown.result.frames, shown.result.cells, molecule.cell, atoms);
  const cv={id:currentMeasure.kind+':'+atoms.join('-'), atoms, label, kind:currentMeasure.kind, unit:currentMeasure.unit, values};
  const card=analysis.addCvTrace(cv);
  if(card){
    byId('result').hidden=false;
    byId('view-analysis').hidden=false;
  }
}

function settings() {
  const task=byId('method').value;
  const periodicMd=task==='md' && Boolean(molecule?.cell);
  const ensemble=periodicMd?byId('md-ensemble').value:'nvt';
  const multRaw=byId('multiplicity').valueAsNumber;
  const multiplicity=molecule?.cell?1:(Number.isInteger(multRaw) && multRaw>=1 && multRaw<=11?multRaw:1);
  return {
    task,
    model:document.querySelector('input[name=potential]:checked').value,
    charge:byId('charge').valueAsNumber,
    multiplicity,
    steps:byId(task==='md'?'md-steps':'max-steps').valueAsNumber,
    temperature:byId('md-temp').valueAsNumber,
    timestep:byId('md-dt').valueAsNumber,
    ...(periodicMd?{ensemble,...(ensemble==='npt'?{pressure:byId('md-pressure').valueAsNumber}:{})}:{}),
    device:byId('device').value,
    precision:byId('precision').value,
    fmax:byId('force-limit').valueAsNumber,
  };
}
const atomCount=structure=>structure.atom_count??structure.elements?.length;
const isPeriodic=structure=>Boolean(structure.cell||structure.periodic||structure.pbc?.some(Boolean));
const isPeriodicWater=entry=>{
  if(!entry?.cell || !entry.elements?.length || entry.elements.length%3!==0)return false;
  let nO=0, nH=0;
  for(const el of entry.elements){
    if(el==='O')nO++;
    else if(el==='H')nH++;
    else return false;
  }
  return nO>=2 && nH===2*nO;
};
// 2–256 isolated atoms (or neutral 2–256-atom periodic cells on local service): every engine and Python jobs.
function withinLimits(structure) {
  const atoms=atomCount(structure);
  if(isPeriodic(structure) && (structure.charge??0)!==0)return false;
  return (engine || !isPeriodic(structure)) && structure.calculation_allowed!==false && atoms>=2 && atoms<=atomLimits.browser;
}
// One persistent worker serves WebGPU probing, off-thread analysis, and browser runs, so the GPUDevice,
// compiled pipelines, and model tables stay warm across runs, pauses, and cooperative cancels.
let browserWorker=null, browserRunId=0, analyzeReqId=0, fragmentReqId=0, activeRunHandler=null, warmed=null;   // warmed: warmUp's, of this worker
const probeListeners=new Set();
const analyzeWaiters=new Map();
const fragmentWaiters=new Map();
const snapshotProbeWaiters=new Map();
function failAnalyzeWaiters(reason) {
  for (const { reject } of analyzeWaiters.values()) reject(Error(reason));
  analyzeWaiters.clear();
  for (const { reject } of fragmentWaiters.values()) reject(Error(reason));
  fragmentWaiters.clear();
  for (const { reject } of snapshotProbeWaiters.values()) reject(Error(reason));
  snapshotProbeWaiters.clear();
}
function getBrowserWorker() {
  if(browserWorker)return browserWorker;
  const w=new Worker(new URL('./simulation-worker.mjs',import.meta.url),{type:'module'});
  w.onmessage=({data})=>{
    if(data?.probeResult || (typeof data?.gpu==='boolean' && data.runId==null)){
      for(const fn of probeListeners)fn(data);
      return;
    }
    if(data?.probeSnapshot){
      const waiter=snapshotProbeWaiters.get(data.probeId);
      if(waiter){
        snapshotProbeWaiters.delete(data.probeId);
        if(data.error)waiter.reject(Object.assign(Error(data.error), data.gpuUnavailable ? { gpuUnavailable: true } : {}));
        else waiter.resolve(data);
      }
      return;
    }
    if(data?.sculptResult){
      handleSculptResult(data);
      return;
    }
    if(data?.analyzeResult){
      const waiter=analyzeWaiters.get(data.reqId);
      if(waiter){
        analyzeWaiters.delete(data.reqId);
        if(data.error)waiter.reject(Error(data.error));
        else waiter.resolve(data.analysis);
      }
      return;
    }
    if(data?.fragmentResult){
      const waiter=fragmentWaiters.get(data.reqId);
      if(waiter){
        fragmentWaiters.delete(data.reqId);
        if(data.error)waiter.reject(Error(data.error));
        else waiter.resolve(data.interaction);
      }
      return;
    }
    activeRunHandler?.onMessage(data);
  };
  w.onerror=event=>{
    const h=activeRunHandler;
    if(browserWorker===w)browserWorker=null;
    w.terminate();
    if(gpuUsable===null)gpuProbe=null;
    if(sculptState){sculptState.inFlight=false;sculptState.pending=false;sculptState.pendingNewDrag=false;sculptState.dragging=false;}
    for(const fn of probeListeners)fn({gpu:false,transient:true});
    failAnalyzeWaiters('Analysis worker stopped.');
    h?.onError(event);
  };
  browserWorker=w;warmed=null;
  return w;
}
async function runFragmentInteraction({ frameIdx, idxA, idxB, chargeA, chargeB }) {
  if (!shown?.structure || !shown?.result) throw Error('Run a calculation first.');
  const { structure, result, config } = shown;
  const coords = result.frames?.[frameIdx] ?? structure.coordinates;
  const model = config?.model || document.querySelector('input[name=potential]:checked')?.value || 'so3lr-tauri-m';
  const totalCharge = config?.charge ?? structure.charge ?? 0;
  const multiplicity = config?.multiplicity ?? structure.multiplicity ?? defaultMultiplicity(structure.elements, totalCharge);
  const ec = result.energy_components;
  const abResult = (Number.isFinite(result.energies?.[frameIdx]) && ec?.short?.[frameIdx] !== undefined && result.partial_charges?.[frameIdx])
    ? {
        energy: result.energies[frameIdx],
        energy_components: {
          short: ec.short[frameIdx], zbl: ec.zbl[frameIdx], elec: ec.elec[frameIdx], disp: ec.disp[frameIdx],
        },
        partial_charges: result.partial_charges[frameIdx],
      }
    : null;
  const worker = getBrowserWorker();
  const reqId = ++fragmentReqId;
  return new Promise((resolve, reject) => {
    fragmentWaiters.set(reqId, { resolve, reject });
    worker.postMessage({
      fragmentInteraction: {
        reqId, model, engine: browserForces,
        elements: structure.elements, coordinates: coords,
        charge: totalCharge, multiplicity,
        idxA, idxB, chargeA, chargeB, abResult,
      },
    });
  });
}
async function analyzeOffThread(structure, frames, options = {}, signal = null) {
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
  let worker;
  try { worker = getBrowserWorker(); }
  catch { return (await loadBrowserAnalysis()).analyzeFrames(structure, frames, options); }
  const reqId = ++analyzeReqId;
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      analyzeWaiters.delete(reqId);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    const cleanup = () => signal?.removeEventListener('abort', onAbort);
    if (signal) signal.addEventListener('abort', onAbort, { once: true });
    analyzeWaiters.set(reqId, {
      resolve: (value) => { cleanup(); resolve(value); },
      reject: (error) => { cleanup(); reject(error); },
    });
    const { id, elements, cell, pbc, focus_range } = structure;
    worker.postMessage({ analyze: { reqId, structure: { id, elements, ...(cell ? { cell, pbc } : {}), ...(focus_range ? { focus_range } : {}) }, frames, options } });
  });
}
// Up to atomLimits.gpu atoms (and 3D periodic cells) in the browser on this device's GPU, once the
// persistent worker has found WebGPU usable (gpuUsable: null until it answers).
let gpuUsable=null, gpuProbe=null;
function probeGPU() {
  if(browserForces!=='webgpu'){gpuUsable=false;return;}
  gpuProbe??=new Promise(resolve=>{
    const onMsg=data=>{probeListeners.delete(onMsg);resolve(data);};
    probeListeners.add(onMsg);
    getBrowserWorker().postMessage({probe:'gpu'});
  }).then(data=>{
    if(data?.transient){gpuProbe=null;gpuUsable=null;}
    else gpuUsable=data?.gpu===true;
    if(!working)configureMethod();
    updateAction();
    syncPhysicsControls();
    describeAtom();
  });
}
// Loading a model and compiling the GPU programs for a system of this size takes a second or more: the
// worker starts on it when the run panel is first used, not on landing.
function warmUp() {
  if(browserForces!=='webgpu' || working || !molecule || !(canCalculate(molecule)||runParts(molecule)))return;
  const target=runParts(molecule)?.[0].item??molecule;
  if(usesLocalService(target))return;
  const {model,task,ensemble}=settings(), {elements,cell}=target;
  const key=[model,task,ensemble,elements?.length,cell].join();
  const worker=getBrowserWorker();
  if(key===warmed)return;
  warmed=key;
  worker.postMessage({warmup:{model,task,elements,cell,barostat:ensemble==='npt'}});
}
for(const type of ['pointerenter','focusin','change'])byId('setup').addEventListener(type,warmUp);
// Whether the local Python service handles this structure and task (2-256 atoms, isolated or neutral periodic non-MD).
function usesLocalService(structure, task = byId('method').value) {
  return Boolean(engine && withinLimits(structure) && !(isPeriodic(structure) && task === 'md'));
}
function onGPU(structure, task = byId('method').value) {
  const atoms=atomCount(structure);
  if(usesLocalService(structure, task))return false;
  if(isPeriodic(structure) && (structure.charge??0)!==0)return false;
  return structure.calculation_allowed!==false && atoms>=2 && atoms<=atomLimits.gpu
    && (isPeriodic(structure) || atoms>atomLimits.browser) && gpuUsable===true;
}
const canCalculate=(structure, task = byId('method').value)=>usesLocalService(structure, task) || (!engine && withinLimits(structure)) || onGPU(structure, task);
// why a structure over 256 atoms (or a periodic cell) cannot run here
function largeNote(structure) {
  const atoms=atomCount(structure), periodic=isPeriodic(structure);
  if(atoms>atomLimits.gpu)
    return 'Calculations support 2–256 atoms, or up to '+atomLimits.gpu.toLocaleString('en-US')+' on a GPU.';
  if(gpuUsable===null)probeGPU();
  if(gpuUsable===null)return 'Checking this device’s GPU…';
  if(!gpuUsable){
    const subject=periodic?(engine && byId('method').value==='md'?'Periodic MD':'Periodic cells'):'Structures over 256 atoms';
    return browserForces==='webgpu'
      ?subject+' need a GPU through WebGPU, which this browser does not offer here.'
      :subject+' need the WebGPU engine.';
  }
  return 'Calculations support 2–256 atoms.';
}
function updateAction() {
  if (!molecule || working) return;
  const action=byId('action');
  // separate peptides side by side (the opening page): check before largeNote()/probeGPU()
  // so landing on the 522-atom trio does not spawn and discard a WebGPU probe worker.
  const parts=runParts(molecule);
  byId('part-actions').hidden=!parts;
  byId('charge').closest('label').hidden=!!parts;
  byId('multiplicity-field').hidden=!!parts;
  if(parts){
    action.hidden=action.disabled=true;
    byId('python').hidden=true;
    byId('local-guide').hidden=true;
    updateContinue();
    const verb=byId('method').value==='md'?'Run dynamics':byId('method').value==='energy'?'Calculate energy':'Optimize';
    byId('part-note').textContent=verb+' on one peptide’s own page:';
    byId('part-buttons').replaceChildren(...parts.map(({name,item})=>{
      const button=node('button',undefined,'action');
      button.type='button';button.title='Open '+item.name+' and start the run there';
      button.append(glyph('play'),node('span',name));
      button.onclick=()=>runPart(item);
      return button;
    }));
    byId('engine-note').textContent=engine?'Runs on the local service.':onGPU(parts[0].item)?'Runs on this device’s GPU.':'Runs on this device.';
    return;
  }
  const supported=canCalculate(molecule), needsService=!engine && !!molecule.cell && gpuUsable===false;
  action.hidden=action.disabled=!supported;
  byId('run-input-note').hidden=!shown || !supported;
  const methodVal=byId('method').value;
  const label=methodVal==='md'?'Run dynamics':methodVal==='energy'?'Calculate energy':'Optimize geometry';
  action.replaceChildren(glyph('play'),node('span',label));
  const localServiceActive=usesLocalService(molecule);
  const showDeviceRows=Boolean(hostStatus?.devices?.some(d=>d.id==='gpu') && (!engine || localServiceActive));
  for(const row of document.querySelectorAll('.device-row'))row.hidden=!showDeviceRows;
  const scriptSupported=molecule.calculation_allowed!==false && atomCount(molecule)>=2 && atomCount(molecule)<=atomLimits.gpu && (!isPeriodic(molecule) || (molecule.charge??0)===0);
  byId('python').hidden=!scriptSupported;
  byId('local-guide').hidden=!needsService;
  const large=molecule.calculation_allowed!==false && (atomCount(molecule)>atomLimits.browser || (isPeriodic(molecule) && (!engine || byId('method').value==='md')));
  byId('engine-note').textContent=!supported?(isPeriodic(molecule) && (molecule.charge??0)!==0?'Periodic calculations require a neutral cell (charge 0).':large?largeNote(molecule):molecule.calculation_note||'Calculations support 2–256 atoms.')
    :usesLocalService(molecule)?'Runs on the local service.':onGPU(molecule)?'Runs on this device’s GPU.':'Runs on this device.';
  updateContinue();
}
// A browser MD run goes on from its last frame and velocities (same model, charge, temperature and
// time step) for the time picked beside the button; the trajectory grows by the new frames.
function continuable() {
  const r=shown?.result;
  return !working && shown?.structure===molecule && shown.config.task==='md' && !!r?.velocities
    && byId('method').value==='md' && !runParts(molecule);
}
function updateContinue() {
  const row=byId('continue-row');
  row.hidden=!continuable();
  if(row.hidden)return;
  // up to the 1,000,000 steps a run takes
  const select=byId('continue-length');
  for(const option of select.options)option.disabled=continueSteps(+option.value)>1000000;
  if(select.selectedOptions[0]?.disabled){
    const fallback=[...select.options].reverse().find(o=>!o.disabled);
    if(fallback)select.value=fallback.value;
  }
  byId('continue-run').disabled=select.selectedOptions[0]?.disabled??true;
}
const continueSteps=ps=>Math.round(1000*ps/shown.config.timestep);
// after a new run, continuing offers its own length again (the nearest choice)
function offerContinue(config) {
  const ps=config.steps*config.timestep/1000, select=byId('continue-length');
  select.value=Array.from(select.options,o=>+o.value).reduce((a,b)=>Math.abs(Math.log(b/ps))<Math.abs(Math.log(a/ps))?b:a);
}
async function continueRun() {
  if(!continuable() || byId('continue-run').disabled)return;
  const previous=shown, r=previous.result, c=previous.config, steps=continueSteps(+byId('continue-length').value);
  // a seed this trajectory has not used yet, from the same 0-100
  const used=c.seeds??[c.seed], free=Array.from({length:101},(_,i)=>i).filter(seed=>!used.includes(seed));
  const seed=free.length?free[Math.floor(Math.random()*free.length)]:Math.floor(Math.random()*101);
  const config={task:'md',model:c.model,charge:c.charge,temperature:c.temperature,timestep:c.timestep,steps,seed,
    ...(c.ensemble?{ensemble:c.ensemble}:{}),...(Number.isFinite(c.pressure)?{pressure:c.pressure}:{}),
    ...(c.hmr?{hmr:c.hmr}:{}),...(Number.isFinite(c.tau_p_fs)?{tau_p_fs:c.tau_p_fs}:{}),
    ...(Number.isInteger(c.multiplicity)?{multiplicity:c.multiplicity}:{}),
    precision:'float32',engine:browserForces,analysis:false,start:{velocities:r.velocities,stride:r.md.frame_stride,step:r.frame_steps.at(-1)}};
  const startCell=r.cells?.at(-1)??r.cell??molecule.cell;
  const runStruct=startCell && startCell!==molecule.cell?{...molecule,cell:startCell}:molecule;
  resetSculptState({notifyWorker:false});
  clearOutput();displayStructure(molecule);lock(true);
  scene.positions(drawn(molecule,r.coordinates,startCell).positions,null,focusIndices?null:startCell);
  try{
    byId('action').textContent='Calculating…';
    const result=await runInBrowser(runStruct,config,r.coordinates);
    if(!result){openResult(previous);flash('Run cancelled; the trajectory is as it was.');return;}
    const joined=await joinRuns(r,result,molecule);
    // (stopped early, it may have thinned the earlier frames for nothing: those stay in the history)
    const i=journal.indexOf(previous);if(i>=0 && !result.stopped)journal.splice(i,1);
    addResult({result:joined,structure:molecule,config:{...c,steps,seed,seeds:[...used,seed]},provenance:(result.stopped?'Stopped calculation':'Browser calculation')+' · continued'});
    revealResult();
    tellStopped(result);
  }catch(e){openResult(previous);showError(e);}
  finally{lock(false);}
}
// The earlier frames at the new run's frame interval, then the new frames (its first is the earlier last);
// past the frames one run of all the steps keeps (101 to 2,000 steps, 1,001 beyond, within the frame
// budget), every other frame goes.
async function joinRuns(a,b,structure) {
  const step0=a.frame_steps.at(-1), t0=a.times_fs.at(-1), last=a.frames.length-1;
  let grid=b.md.frame_stride;
  let at=-Infinity;   // (a stopped run's last frame is off its grid)
  const keep=a.frame_steps.map((s,i)=>{const k=i===last||s-at>=grid;if(k)at=s;return k;});
  const series=['frames','frame_steps','energies','times_fs','temperatures','kinetic_energies'];
  if(a.cells?.length===a.frames.length && b.cells?.length===b.frames.length)series.push('cells');
  else delete b.cells;
  if(a.pressures_bar?.length===a.frames.length && b.pressures_bar?.length===b.frames.length)series.push('pressures_bar');
  else delete b.pressures_bar;
  for(const extra of ['partial_charges','hirshfeld_ratios','dipoles_debye','frame_forces']){
    if(a[extra]?.length===a.frames.length && b[extra]?.length===b.frames.length)series.push(extra);
    else delete b[extra];
  }
  const hasEc = a.energy_components?.short?.length===a.frames.length && b.energy_components?.short?.length===b.frames.length;
  const shift={frame_steps:s=>s+step0,times_fs:t=>t+t0};
  const r={...b,md:{...b.md}};
  for(const key of series)r[key]=[...a[key].filter((_,i)=>keep[i]),...b[key].slice(1).map(shift[key]??(v=>v))];
  if(hasEc){
    r.energy_components={};
    for(const ck of ['short','zbl','elec','disp'])
      r.energy_components[ck]=[...a.energy_components[ck].filter((_,i)=>keep[i]),...b.energy_components[ck].slice(1)];
  }else delete r.energy_components;
  const total=r.frame_steps.at(-1), cap=Math.min(total>2000?1000:100,Math.max(100,Math.floor(1e6/structure.elements.length)));
  while(r.frames.length-1>cap){
    const end=r.frames.length-1;
    for(const key of series)r[key]=r[key].filter((_,i)=>i%2===0||i===end);
    if(r.energy_components)for(const ck of ['short','zbl','elec','disp'])r.energy_components[ck]=r.energy_components[ck].filter((_,i)=>i%2===0||i===end);
    grid*=2;
  }
  if(r.cells?.length)r.cell=r.cells.at(-1);
  r.md.frame_stride=grid;
  const elapsed_s=(a.timing?.elapsed_s??0)+(b.timing?.elapsed_s??0), steps=(a.timing?.steps??0)+(b.timing?.steps??0);
  const atoms=structure.elements.length;
  if(elapsed_s>0)r.timing={elapsed_s,steps,atoms,s_per_atom_step:steps>0?elapsed_s/(atoms*steps):null};
  r.analysis=await analyzeOffThread(structure,r.frames,{times_fs:r.times_fs,cells:r.cells,temperature_K:r.md?.temperature,temperatures:r.temperatures}).catch(()=>({}));
  return r;
}
function runParts(structure) {
  const parts=structure.parts?.map(part=>({...part,item:exampleItems.find(item=>item.id===part.example)}));
  return parts?.length && parts.every(part=>part.item && canCalculate(part.item))?parts:null;
}
// one peptide of the opening page: its own page, this page's settings (its own charge), then the run
async function runPart(item) {
  if(working)return;
  const chargeInput=byId('charge'), multInput=byId('multiplicity');
  const wasChargeDis=chargeInput.disabled, wasMultDis=multInput.disabled;
  chargeInput.disabled=true; multInput.disabled=true;
  const valid=byId('setup').reportValidity();
  chargeInput.disabled=wasChargeDis; multInput.disabled=wasMultDis;
  if(!valid)return;
  await selectExample(item,{replay:false,config:{...settings(),charge:undefined,multiplicity:undefined}});
  if(molecule?.id===item.id && !working && canCalculate(molecule))byId('setup').requestSubmit(byId('action'));
}
function formatDeltaE(kcal) {
  if (!Number.isFinite(kcal)) return 'Sculpting…';
  const sign = kcal >= 0 ? '+' : '−';
  return `ΔE = ${sign}${Math.abs(kcal).toFixed(2)} kcal/mol`;
}
function formatPullForce(simPos, simTarget, cell) {
  if (!simPos || !simTarget) return '';
  let dx = simTarget[0] - simPos[0], dy = simTarget[1] - simPos[1], dz = simTarget[2] - simPos[2];
  if (cell) {
    try {
      const lat = lattice(cell);
      [dx, dy, dz] = lat.cart(lat.fractions([dx, dy, dz]).map((u) => u - Math.round(u)));
    } catch {}
  }
  const fEvA = Math.min(TUG_FMAX, TUG_K * Math.hypot(dx, dy, dz));
  const fPN = fEvA * EV_A_TO_PN;
  return `F = ${Math.round(fPN).toLocaleString()} pN (${fEvA.toFixed(2)} eV/Å)`;
}
function mapViewTargetToSim(mdState, simAtom, worldTarget, atomWorld) {
  const dv = [worldTarget[0] - atomWorld[0], worldTarget[1] - atomWorld[1], worldTarget[2] - atomWorld[2]];
  const dSim = mdState.unrotate ? mdState.unrotate(dv) : dv;
  const pSim = mdState.latestCoords?.[simAtom] ?? mdState.structure.coordinates[simAtom];
  return [pSim[0] + dSim[0], pSim[1] + dSim[1], pSim[2] + dSim[2]];
}
function flushMdPull(immediate = false) {
  if (!liveMdPull || liveMdPull.activeAtom == null || !liveMdPull.targetSim) return;
  const now = performance.now();
  const wait = immediate ? 0 : 16 - (now - liveMdPull.lastSentAt);
  if (wait > 0) {
    if (!pullThrottleTimer) {
      pullThrottleTimer = setTimeout(() => {
        pullThrottleTimer = 0;
        flushMdPull(true);
      }, wait);
    }
    return;
  }
  clearTimeout(pullThrottleTimer);
  pullThrottleTimer = 0;
  liveMdPull.lastSentAt = now;
  const worker = browserWorker;
  if (!worker) return;
  worker.postMessage({
    control: 'pull',
    runId: liveMdPull.runId,
    atom: liveMdPull.activeAtom,
    target: liveMdPull.targetSim,
    k: TUG_K,
    fmax: TUG_FMAX,
    damp: TUG_DAMP,
  });
}
function flushSculpt(newDrag = false) {
  if (!sculptState?.dragging || !molecule || working || liveMdPull) return;
  if (sculptState.inFlight) {
    sculptState.pending = true;
    if (newDrag) sculptState.pendingNewDrag = true;
    return;
  }
  sculptState.inFlight = true;
  sculptState.pending = false;
  const sendNewDrag = Boolean(newDrag || sculptState.pendingNewDrag);
  sculptState.pendingNewDrag = false;
  const { model, charge, multiplicity } = snapshotProbeParams(molecule, null);
  const reqId = ++sculptReqSeq;
  sculptState.latestReqId = reqId;
  const isFirst = !sculptState.initialized;
  sculptState.initialized = true;
  const { id, elements } = molecule;
  getBrowserWorker().postMessage({
    sculpt: {
      reqId,
      structure: { id, elements, coordinates: sculptState.coords },
      model,
      charge,
      multiplicity,
      engine: browserForces,
      atom: sculptState.atom,
      target: sculptState.target,
      ...(sendNewDrag ? { startCoords: sculptState.coords } : {}),
      ...(isFirst || sendNewDrag ? { baseCoords: sculptState.baseCoords } : {}),
      ...(isFirst ? { resetBase: true } : {}),
      newDrag: sendNewDrag,
    },
  });
}
function handleSculptResult(data) {
  if (!sculptState || !molecule || working || liveMdPull) return;
  if ((data.reqId ?? 0) < (sculptState.sessionStartReqId ?? 0)) return;
  sculptState.completedReqId = Math.max(sculptState.completedReqId ?? 0, data.reqId ?? 0);
  if ((data.reqId ?? 0) >= (sculptState.latestReqId ?? 0)) sculptState.inFlight = false;
  if (data.error) {
    flash('Sculpt failed: ' + data.error);
    scene.cancelTug(false);
    sculptState.dragging = false;
    sculptState.pending = false;
    sculptState.pendingNewDrag = false;
    return;
  }
  if (!data.coordinates || data.coordinates.length !== molecule.elements.length) return;
  sculptState.coords = data.coordinates;
  sculptState.baseEnergy = data.baseEnergy;
  sculptState.lastDeltaKcal = data.delta_kcal_mol;
  sculptState.dirty = true;
  molecule.coordinates = data.coordinates;

  const partial_charges = data.partial_charges ?? null;
  const hirshfeld_ratios = data.hirshfeld_ratios ?? null;
  const forces = data.forces ?? null;
  const dipole = data.dipole_debye ?? null;
  let shownDipole = null;
  if (partial_charges || hirshfeld_ratios || forces) {
    const scale = computePhysicsScale({
      chargeFrames: partial_charges ? [partial_charges] : null,
      hirshfeldFrames: hirshfeld_ratios ? [hirshfeld_ratios] : null,
      forceFrames: forces ? [forces] : null,
    });
    const fallbackParams = snapshotProbeParams(molecule, null);
    const probeModel = data.model ?? fallbackParams.model;
    const probeCharge = Number.isInteger(data.charge) ? data.charge : fallbackParams.charge;
    const probeMult = Number.isInteger(data.multiplicity) ? data.multiplicity : fallbackParams.multiplicity;
    const cacheKey = [
      entryKeyFor(molecule, null),
      activeFrameIndex(),
      coordFingerprint(data.coordinates),
      cellFingerprint(null),
      probeModel,
      probeCharge,
      probeMult,
    ].join('|');
    cacheSetProbe(cacheKey, {
      partial_charges,
      hirshfeld_ratios,
      forces,
      scale,
      energy: data.energy,
      energy_components: data.energy_components ?? null,
      dipole_debye: dipole,
      force_backend: data.engine === 'webgpu' ? 'SO3LR WebGPU kernels (GPU)' : (data.engine ?? null),
      engine: data.engine ?? null,
    });
    if (dipole) {
      byId('dipole-control').hidden = false;
      byId('dipole-label').textContent = 'Dipole · ' + Math.hypot(...dipole).toFixed(2) + ' D';
      if (byId('dipole-toggle').checked) shownDipole = dipole;
    }
    if (PHYSICS_COLOR_MODES.has(byId('color-mode').value) || byId('forces-toggle').checked) {
      scene.setPhysics({
        charges: sliceVisible(partial_charges),
        hirshfeld: sliceVisible(hirshfeld_ratios),
        forces: sliceVisible(forces),
        scale,
      }, false);
    }
  }
  sceneHasDipole = Boolean(shownDipole);
  scene.positions(data.coordinates, shownDipole, null, null, false);
  const label = formatDeltaE(data.delta_kcal_mol);
  if (sculptState.dragging) scene.setTugLabel(label);
  byId('view-status').hidden = false;
  byId('view-status').textContent = 'Sculpted · ' + label;
  byId('reset-geometry').hidden = false;
  if (sculptState.dragging && sculptState.pending) {
    flushSculpt(false);
  } else if (!sculptState.dragging && sculptState.completedReqId >= sculptState.latestReqId) {
    applyResolvedPhysics({ redraw: true, updateDipole: true });
    scheduleSnapshotProbe({ immediate: true });
  }
}
function resetSculptState({ notifyWorker = false } = {}) {
  sculptState = null;
  byId('reset-geometry').hidden = true;
  if (notifyWorker && browserWorker) browserWorker.postMessage({ sculptReset: true });
}
function handlePullStart(viewIdx, worldTarget, atomWorld) {
  if (!molecule) return;
  if (scene.isDrawing()) scene.stopDraw(true);
  // 1. Live browser MD Steered Pulling ("Molecular Tweezers")
  if (liveMdPull) {
    const simAtom = focusIndices?.[viewIdx] ?? viewIdx;
    const targetSim = mapViewTargetToSim(liveMdPull, simAtom, worldTarget, atomWorld);
    liveMdPull.activeAtom = simAtom;
    liveMdPull.targetWorld = worldTarget;
    liveMdPull.targetSim = targetSim;
    const pSim = liveMdPull.latestCoords?.[simAtom] ?? liveMdPull.structure.coordinates[simAtom];
    scene.setTugLabel(formatPullForce(pSim, targetSim, liveMdPull.latestCell));
    flushMdPull(true);
    return;
  }
  // 2. Active non-MD or local-service run cannot be steered live
  if (working) {
    scene.cancelTug(false);
    flash(activeJob ? 'Live steering runs in browser MD (start MD without the local service).' : 'Wait for the current calculation to finish before sculpting.');
    return;
  }
  // 3. Outside-MD "Neural Sculpting" on isolated molecules <= 256 atoms
  if (isPeriodic(molecule) || atomCount(molecule) > atomLimits.browser || runParts(molecule)) {
    scene.cancelTug(false);
    flash('Start live MD to steer periodic or >256-atom structures (Neural Sculpting supports isolated molecules ≤ 256 atoms).');
    return;
  }
  if (playback) haltPlayback();
  cancelPendingSnapshotProbe();
  const hasWebGpuLens = browserForces === 'webgpu' && gpuUsable !== false;
  if (!hasWebGpuLens && (byId('color-mode').value === 'charge' || byId('color-mode').value === 'hirshfeld')) {
    scene.setPhysics(null, false);
  }
  if (!sculptState || sculptState.molecule !== molecule) {
    const startFrame = shown?.result?.frames?.length
      ? frameView(shown.result, +byId('scrub').value).positions.map((p) => [...p])
      : molecule.coordinates.map((p) => [...p]);
    sculptState = {
      molecule,
      originalCoords: molecule.coordinates.map((p) => [...p]),
      baseCoords: startFrame.map((p) => [...p]),
      coords: startFrame,
      baseEnergy: null,
      lastDeltaKcal: null,
      initialized: false,
      dirty: false,
      dragging: false,
      inFlight: false,
      pending: false,
      pendingNewDrag: false,
      atom: viewIdx,
      target: worldTarget,
      sessionStartReqId: sculptReqSeq + 1,
      latestReqId: 0,
      completedReqId: 0,
    };
  }
  sculptState.dragging = true;
  sculptState.atom = viewIdx;
  sculptState.target = worldTarget;
  scene.setTugLabel(sculptState.lastDeltaKcal != null ? formatDeltaE(sculptState.lastDeltaKcal) : 'Sculpting…');
  flushSculpt(true);
}
function handlePullMove(viewIdx, worldTarget, atomWorld) {
  if (liveMdPull && liveMdPull.activeAtom != null) {
    const simAtom = focusIndices?.[viewIdx] ?? viewIdx;
    const targetSim = mapViewTargetToSim(liveMdPull, simAtom, worldTarget, atomWorld);
    liveMdPull.activeAtom = simAtom;
    liveMdPull.targetWorld = worldTarget;
    liveMdPull.targetSim = targetSim;
    const pSim = liveMdPull.latestCoords?.[simAtom] ?? liveMdPull.structure.coordinates[simAtom];
    scene.setTugLabel(formatPullForce(pSim, targetSim, liveMdPull.latestCell));
    flushMdPull(false);
    return;
  }
  if (sculptState?.dragging) {
    sculptState.atom = viewIdx;
    sculptState.target = worldTarget;
    flushSculpt(false);
  }
}
function handlePullEnd() {
  if (liveMdPull) {
    clearTimeout(pullThrottleTimer);
    pullThrottleTimer = 0;
    liveMdPull.activeAtom = null;
    liveMdPull.targetWorld = null;
    liveMdPull.targetSim = null;
    if (browserWorker) browserWorker.postMessage({ control: 'release', runId: liveMdPull.runId });
    return;
  }
  if (sculptState) {
    sculptState.dragging = false;
    sculptState.pending = false;
    sculptState.pendingNewDrag = false;
    if (sculptState.dirty && sculptState.completedReqId >= sculptState.latestReqId) {
      applyResolvedPhysics({ redraw: true, updateDipole: true });
      scheduleSnapshotProbe({ immediate: true });
    }
  }
}

function canScanPes(structure) {
  if (!structure || isPeriodic(structure) || runParts(structure) || structure.calculation_allowed === false) return false;
  const atoms = atomCount(structure);
  return atoms >= 2 && (atoms <= atomLimits.browser || (atoms <= atomLimits.gpu && gpuUsable === true));
}
function defaultMeasureFor(entry) {
  if (!entry || !Array.isArray(entry.elements) || !Array.isArray(entry.coordinates)) return null;
  const n = entry.elements.length;
  if (n < 4 || n > 100 || entry.coordinates.length !== n) return null;
  if (isPeriodic(entry) || entry.recording || runParts(entry) || entry.calculation_allowed === false) return null;
  if (currentResidues >= MIN_CARTOON_RESIDUES || focusIndices || !canScanPes(entry)) return null;
  if (Array.isArray(entry.default_measure) && entry.default_measure.length >= 2 && entry.default_measure.length <= 4) {
    const clean = entry.default_measure.filter(i => Number.isInteger(i) && i >= 0 && i < n);
    if (clean.length === entry.default_measure.length && new Set(clean).size === clean.length) return clean;
  }
  return findDefaultDihedral(entry.elements, entry.coordinates);
}
function makePickDismiss() {
  const btn = node('button', undefined, 'pick-dismiss');
  btn.type = 'button';
  btn.disabled = working;
  btn.setAttribute('aria-label', 'Clear selection');
  btn.title = 'Clear selection (Esc)';
  btn.append(glyph('x'));
  btn.onclick = e => { e.stopPropagation(); scene.clearMeasure(); };
  return btn;
}
function describeAtom(phys = null) {
  const popup=byId('atom-pick');
  if(!molecule || (selectedAtom==null && !(currentMeasure?.atoms?.length>=2))){
    popup.hidden=true; lastAtomPickText=''; lastAtomPickSig=''; return;
  }
  popup.hidden=false;
  if(currentMeasure?.atoms?.length>=2){
    const label=currentMeasure.atoms.map(i=>molecule.elements[i]+(i+1)).join('–');
    const text=label+' · '+currentMeasure.text;
    const trackable=Boolean(shown?.result?.frames?.length>1);
    const scannable=canScanPes(molecule);
    const sig=[label,trackable,scannable,pesRelaxed,working].join('|');
    if(sig!==lastAtomPickSig){
      lastAtomPickSig=sig;
      lastAtomPickText=text;
      const textSpan=node('span',text,'pick-text');
      textSpan.title='Shift+click 2–4 atoms to measure or scan another coordinate (Esc or click canvas to clear)';
      const parts=[textSpan];
      if(trackable){
        const trackBtn=node('button','Track','atom-pick-track');
        trackBtn.type='button';
        trackBtn.disabled=working;
        trackBtn.title='Plot this coordinate across all trajectory frames';
        trackBtn.onclick=e=>{e.stopPropagation();trackMeasuredCv();};
        parts.push(trackBtn);
      }
      if(scannable){
        const tools=node('span',undefined,'pick-scan-tools');
        const toggle=node('span',undefined,'pick-mode-toggle');
        toggle.setAttribute('role','group');
        toggle.setAttribute('aria-label','PES scan mode');
        for(const [isRel,lbl] of [[true,'Relaxed'],[false,'Rigid']]){
          const btn=node('button',lbl,'pick-mode-btn');
          btn.type='button';
          btn.setAttribute('aria-pressed',String(pesRelaxed===isRel));
          btn.disabled=working;
          btn.onclick=e=>{e.stopPropagation();if(pesRelaxed!==isRel){pesRelaxed=isRel;describeAtom();}};
          toggle.append(btn);
        }
        const scanBtn=node('button',undefined,'pick-scan-btn');
        scanBtn.type='button';
        scanBtn.id='scan-pes';
        scanBtn.disabled=working;
        scanBtn.title='Run 24-point 1D '+(pesRelaxed?'relaxed':'rigid')+' PES scan along '+label;
        scanBtn.append(glyph('scan'),node('span','Scan PES'));
        scanBtn.onclick=e=>{e.stopPropagation();runScanPes();};
        tools.append(toggle,scanBtn);
        parts.push(tools);
      }
      parts.push(makePickDismiss());
      popup.replaceChildren(...parts);
    }else if(text!==lastAtomPickText){
      lastAtomPickText=text;
      const span=popup.querySelector('.pick-text');
      if(span)span.textContent=text;
      else popup.textContent=text;
    }
    return;
  }
  const sym=molecule.elements[selectedAtom];
  const active=phys ?? resolveActivePhysics();
  const q=active?.charges?.[selectedAtom];
  const a0=active?.hirshfeld?.[selectedAtom];
  const f=active?.forces?.[selectedAtom];
  const bits=[];
  if(Number.isFinite(q))bits.push('q = '+(q<0?'−':q>0?'+':'')+Math.abs(q).toFixed(3)+' e');
  if(Number.isFinite(a0))bits.push('α/α⁰ = '+a0.toFixed(2));
  if(f)bits.push('|F| = '+Math.hypot(f[0],f[1],f[2]).toFixed(3)+' eV/Å');
  const text=bits.length?(sym+' '+(selectedAtom+1)+' · '+bits.join(' · ')):(elementName(sym)+' '+(selectedAtom+1));
  const sig='atom|'+working;
  if(lastAtomPickSig!==sig){
    lastAtomPickSig=sig;
    lastAtomPickText=text;
    popup.replaceChildren(node('span',text,'pick-text'),makePickDismiss());
  }else if(text!==lastAtomPickText){
    lastAtomPickText=text;
    const span=popup.querySelector('.pick-text');
    if(span)span.textContent=text;
    else popup.replaceChildren(node('span',text,'pick-text'),makePickDismiss());
  }
}
function haltPlayback() {
  cancelAnimationFrame(playback); playback=0;
  playbackElectronicFallback=null;
  byId('atom-pick').removeAttribute('aria-live');
  playButton('play');
}
function playButton(action) {
  const button=byId('animate');
  button.replaceChildren(glyph(action));
  button.title=action==='play'?'Play trajectory':'Pause trajectory';
  button.setAttribute('aria-label',button.title);
}
function clearOutput(syncControls = true) {
  haltPlayback();
  cancelPendingSnapshotProbe();
  shown=null; shownPhysicsScale=null; selectedAtom=null; currentMeasure=null; lastAtomPickText=''; lastAtomPickSig=''; sceneHasDipole=false; analysis.clear(); syncMobility(null); scene.setHighlightedHBond(null); scene.resetProtonTracker(); updateContinue();
  scene.setPhysics(null, false);
  byId('view-status').hidden=true;
  byId('run-input-note').hidden=true;
  byId('replay-peptide').textContent='Open 500 ps recording';
  byId('dipole-control').hidden=true;byId('dipole-toggle').checked=false;
  byId('forces-control').hidden=true;byId('forces-toggle').checked=false;scene.setShowForces(false);
  if(syncControls)syncPhysicsControls();
  byId('atom-pick').hidden=true; byId('result').hidden=true; byId('viewport-player').hidden=true; byId('job-error').hidden=true;
}
function configureMethod() {
  const periodic=!!molecule?.cell;
  byId('charge').readOnly=periodic;
  byId('multiplicity').readOnly=periodic;
  if(periodic)byId('multiplicity').value=1;
  const method=byId('method').value;
  for (const group of document.querySelectorAll('#setup [data-method]')) {
    const enabled=group.dataset.method===method;
    group.hidden=!enabled;
    group.querySelectorAll('input').forEach(input=>input.disabled=!enabled);
  }
  const showEnsemble=method==='md' && periodic && browserForces==='webgpu' && gpuUsable!==false;
  const isNpt=showEnsemble && byId('md-ensemble').value==='npt';
  byId('ensemble-field').hidden=!showEnsemble;
  byId('pressure-field').hidden=!showEnsemble;
  byId('md-ensemble').disabled=!showEnsemble;
  byId('md-pressure').disabled=!isNpt;
  const steps=byId('md-steps').valueAsNumber, dt=byId('md-dt').valueAsNumber, duration=steps*dt;
  byId('duration').textContent=Number.isFinite(duration) && duration>0?formatTime(duration):'—';
}
function visiblePositions(entry,coords,cell) {
  if(!focusIndices)return coords;
  return focusIndices.map((i,n)=>{
    const shift=entry.focus_images?.[n];
    return shift?coords[i].map((v,k)=>v+shift.reduce((sum,s,j)=>sum+s*cell[j][k],0)):coords[i];
  });
}
// A frame as drawn: the atoms in view, or a folded Ala15 turned onto `reference`.
function drawn(structure,coords,cell,reference=structure.coordinates,vector=null,align=structure.id==='ala15_folded',forces=null) {
  return align?alignedView(coords,reference,structure.elements,vector,forces):{positions:visiblePositions(structure,coords,cell),vector,forces:sliceVisible(forces)};
}
// The cartoon is offered, and a new structure opens in it, only for a chain of ten residues or
// more; `fresh` is false when the same structure is shown again (another scope, after a run).
function displayStructure(entry,fresh=false){
  const focused=byId('structure-scope').value==='solute';
  const range=entry.focus_range;
  focusIndices=focused?(entry.focus_indices??(range?Array.from({length:range[1]-range[0]},(_,i)=>range[0]+i):null)):null;
  const elements=focusIndices?focusIndices.map(i=>entry.elements[i]):entry.elements, large=elements.length>LARGE_ATOM_LIMIT;
  const mode=byId('mode');
  const cell=focusIndices?null:entry.cell;
  byId('cell-info').hidden=!entry.cell;
  byId('cell-info').textContent=focusIndices?(entry.focus_label??'Solute')+' · '+elements.length.toLocaleString()+' of '+entry.elements.length.toLocaleString()+' atoms':'Unit cell · periodic in 3D';
  const loaded=scene.load(elements,visiblePositions(entry,entry.coordinates,entry.cell),cell,{given:entry.view==='as-given'&&!focusIndices,coil:entry.cartoon_coil}),residues=loaded.residues;
  currentResidues=residues;currentChains=loaded.chains;lastSecondaryCodes=null;
  otherElements=loaded.otherElements;
  // above LARGE_ATOM_LIMIT atoms only points and the backbone cartoons/tube draw quickly enough; cartoons need >= 10 residues
  for(const option of mode.options)option.disabled=ribbonOnlyModes.has(option.value)?residues<MIN_CARTOON_RESIDUES:(option.value==='tube'?(large && residues<MIN_CARTOON_RESIDUES):(large && option.value!=='points'));
  const colorPicker=byId('color-mode');
  for(const option of colorPicker.options){
    if(['pymol','jmol'].includes(option.value))option.disabled=residues<MIN_CARTOON_RESIDUES;
    else if(option.value==='rmsf')option.disabled=!(shown?.result?.analysis?.rmsf?.per_residue_flat?.length && residues===shown.result.analysis.rmsf.per_residue_flat.length);
  }
  if(colorPicker.selectedOptions[0]?.disabled)colorPicker.value='auto';
  if(startupExplicitStyle && [...mode.options].some(o=>o.value===startupExplicitStyle && !o.disabled)){
    mode.value=startupExplicitStyle;
  } else if(fresh){
    mode.value=residues>=MIN_CARTOON_RESIDUES?preferredBackboneStyle:(large?'points':preferredAtomStyle);
  }
  if(mode.selectedOptions[0]?.disabled)mode.value=residues>=MIN_CARTOON_RESIDUES?preferredBackboneStyle:(large?'points':preferredAtomStyle);
  if(mode.selectedOptions[0]?.disabled)mode.value=large?'points':'illustrative';
  byId('draw-sketch').disabled=large && residues<MIN_CARTOON_RESIDUES;
  const counts=[...new Set(elements)].sort();
  byId('elements').replaceChildren(...counts.map(symbol=>{
    const element=node('span');
    element.title=elementName(symbol);element.dataset.symbol=symbol;
    element.append(swatch(tint(symbol)),symbol);return element;
  }));
  if(fresh){byId('h-toggle').checked=true;scene.setShowHydrogens(true);}
  else scene.setShowHydrogens(byId('h-toggle').checked);
  const canWater=scene.hasSolvatedWater();
  byId('water-control').hidden=!canWater;
  if(!canWater || fresh){byId('water-toggle').checked=true;scene.setShowWater(true);}
  else scene.setShowWater(byId('water-toggle').checked);
  const canHBond=scene.hasHBondPotential();
  byId('hbond-control').hidden=!canHBond;
  if(fresh || !canHBond){
    byId('hbond-toggle').checked=false;
    byId('hbond-label').textContent='H-bonds';
    scene.setShowHBonds(false);
  }else{
    scene.setShowHBonds(byId('hbond-toggle').checked);
  }
  const canProtons=scene.hasProtonWater();
  byId('proton-control').hidden=!canProtons;
  if(!canProtons){
    byId('proton-toggle').checked=false;
    byId('proton-label').textContent='H⁺';
    scene.setShowProtons(false);
  }else if(fresh){
    const autoOn=startupProtons ?? Boolean(entry.default_protons);
    byId('proton-toggle').checked=autoOn;
    if(!autoOn)byId('proton-label').textContent='H⁺';
    scene.setShowProtons(autoOn);
  }else{
    scene.setShowProtons(byId('proton-toggle').checked);
  }
  if(!focusIndices && shown?.result?.analysis?.protons){
    scene.setProtonTrajectory(shown.result.analysis.protons, +byId('scrub').value);
  }
  if(shown?.result?.analysis)syncMobility(shown.result.analysis);
  showStyle();
  selectedAtom=null;currentMeasure=null;describeAtom();
}
byId('structure-scope').onchange=()=>{displayStructure(molecule);if(shown)changeFrame(+byId('scrub').value,true,'immediate');else{applyResolvedPhysics({redraw:true});scheduleSnapshotProbe({immediate:true});}};
function loadMolecule(entry,config,{preselect=true}={}) {
  resetSculptState({ notifyWorker: true });
  const prevMol=molecule;
  molecule=entry; clearOutput(false); showCollaboratorNote(''); byId('share-note').value=''; lastSecondaryLegendKey='';
  if(browserWorker && prevMol && prevMol!==entry)browserWorker.postMessage({releaseProbe:true});
  byId('structure-title').textContent=entry.name;
  byId('structure-title').title=entry.source?.replace('Frame 1 of','Frame '+(entry.source_frame??1)+' of')||'';
  const bar=byId('source-bar'),framePicker=byId('frame-picker'),picker=byId('starting-frame'),sourceLink=byId('source-xyz');
  bar.hidden=!(entry.xyz_file||entry.structure_file||entry.source_url||entry.recording);
  sourceLink.hidden=!(entry.xyz_file||entry.structure_file);
  sourceLink.onclick=null;
  const description=byId('example-description');
  description.hidden=!entry.description;description.textContent=entry.description||'';
  if(entry.structure_file){
    sourceLink.href='#';sourceLink.removeAttribute('download');
    sourceLink.textContent='Save full structure';
    sourceLink.onclick=e=>{
      e.preventDefault();
      const header=['Properties=species:S:1:pos:R:3','pbc="'+(entry.cell?'T T T':'F F F')+'"'];
      if(entry.cell)header.push('Lattice="'+entry.cell.flat().join(' ')+'"');
      if(Number.isInteger(entry.charge))header.push('charge='+entry.charge);
      if(Number.isInteger(entry.multiplicity)&&entry.multiplicity>1)header.push('multiplicity='+entry.multiplicity);
      const body=entry.elements.map((el,i)=>[el,...entry.coordinates[i]].join(' ')).join('\n');
      download(entry.id+'.extxyz',entry.elements.length+'\n'+header.join(' ')+'\n'+body+'\n','text/plain');
    };
  }
  const source=entry.source_url?.startsWith('https://')?entry.source_url:null;
  const dataset=byId('dataset-source');dataset.hidden=!source;
  if(source){dataset.href=source;dataset.title=[entry.source||entry.description,entry.source_file].filter(Boolean).join(' · ')||'Dataset source';}
  framePicker.hidden=!(entry.conformer_count>1);
  byId('replay-peptide').hidden=!entry.recording;
  if(entry.xyz_file){
    sourceLink.href=entry.xyz_file;sourceLink.setAttribute('download','');sourceLink.textContent='Source XYZ';
    if(entry.conformer_count>1){
      if(picker.options.length!==entry.conformer_count)picker.replaceChildren(...Array.from({length:entry.conformer_count},(_,i)=>new Option(String(i+1),String(i+1))));
      picker.value=entry.source_frame??1;
      byId('source-count').textContent='of '+entry.conformer_count;
    }
  }
  byId('molecular-info').replaceChildren(document.createTextNode(prettyFormula(entry.formula)),node('span','·'),document.createTextNode(entry.elements.length+' atoms'));
  const initCharge=config?.charge??entry.charge??0;
  byId('charge').value=initCharge;
  byId('multiplicity').value=entry.cell?1:(config?.multiplicity??entry.multiplicity??defaultMultiplicity(entry.elements,initCharge));
  const periodicMDAllowed=!entry.cell || !engine || browserForces==='webgpu';
  byId('method').querySelector('[value=md]').disabled=!periodicMDAllowed;
  // molecular dynamics unless the example or a restored run asks otherwise; other periodic cells optimize
  const requestedTask=config?.task??entry.default_task??(entry.cell?'relax':'md');
  byId('method').value=requestedTask==='energy'?'energy':(requestedTask==='md' && periodicMDAllowed?'md':'relax');
  byId('environment').closest('.property').hidden=!entry.cell;
  const hasScope=Boolean(entry.focus_range||entry.focus_indices);
  byId('scope-control').hidden=!hasScope;
  byId('structure-scope').options[0].textContent=entry.focus_label??'Solute';
  byId('structure-scope').value=hasScope?(entry.default_scope==='cell'?'cell':'solute'):'cell';
  const forceLimit=byId('force-limit');
  forceLimit.value=config?.fmax??forceLimit.defaultValue;
  byId('max-steps').value=(config?.task==='relax'?config.steps:null)??entry.relax_steps??(entry.default_task==='relax'?entry.default_steps:null)??100;
  const mdSteps=byId('md-steps');
  // 20 ps under 100 atoms, 10 ps from 100 atoms on
  mdSteps.value=(config?.task==='md'?config.steps:null)??(entry.default_task!=='relax'?entry.default_steps:null)??(atomCount(entry)<100?20000:10000);
  byId('md-temp').value=config?.temperature??300;
  byId('md-dt').value=config?.timestep??entry.default_dt??byId('md-dt').defaultValue;
  const defaultEns=entry.default_ensemble??(isPeriodicWater(entry)?'npt':'nvt');
  byId('md-ensemble').value=String(config?.ensemble??defaultEns).toLowerCase()==='npt'?'npt':'nvt';
  byId('md-pressure').value=Number.isFinite(config?.pressure)?config.pressure:1.0;
  if(config?.precision)byId('precision').value=config.precision;
  // the examples start with Tauri M; a structure of one's own with Tauri S, or M over 256 atoms
  const model=config?.model??entry.default_model??(atomCount(entry)>atomLimits.browser?'so3lr-tauri-m':undefined);
  const radio=Array.from(document.querySelectorAll('input[name=potential]')).find(el=>el.value===model);
  (radio??document.querySelector('input[name=potential][checked]')).checked=true;
  setupDevices(hostStatus,config?.device??byId('device').value);
  configureMethod();
  displayStructure(entry,true);
  updateAction();
  applyResolvedPhysics({redraw:true});
  if(preselect){
    const defAtoms=defaultMeasureFor(entry);
    if(defAtoms)scene.setMeasuredAtoms(defAtoms);
  }
  scheduleSnapshotProbe({immediate:true});
  showSnapshotPreview(entry);
}
async function showSnapshotPreview(entry){
  if(shown || entry?.recording || !entry?.cell || !entry?.coordinates?.length)return;
  const analysisOut=await analyzeOffThread(entry,[entry.coordinates],{temperature_K:+byId('md-temp').value||300}).catch(()=>null);
  const hasPeriodic=Boolean(analysisOut?.water || analysisOut?.general_periodic);
  if(shown || molecule!==entry || !hasPeriodic)return;
  analysis.load({frames:[entry.coordinates],cell:entry.cell,analysis:analysisOut,snapshot_preview:true});
  if(!byId('trajectory-analysis').hidden){
    byId('result').hidden=false;
    byId('result-heading').hidden=true;
    byId('measurements').hidden=true;
    byId('share-single').hidden=true;
  }
}
// Enrich results that arrived without Prototype 3 analysis fields (e.g. pre-baked recordings or local-service runs).
async function addWater(structure,result,temperature_K){
  if(result.analysis?._v===3 || !result.frames?.length)return;
  const analysisOut=await analyzeOffThread(structure,result.frames,{
    times_fs:result.times_fs,cells:result.cells,temperature_K,temperatures:result.temperatures,existing:result.analysis,
  }).catch(()=>null);
  if(analysisOut && Object.keys(analysisOut).length)result.analysis=analysisOut;
}
async function enrichShown(entry){
  const r=entry.result;
  if(!r?.frames?.length || r.scan || r.analysis?._v===3)return;
  if(r.frames.length<2 && !(entry.structure.cell || r.cells?.length))return;
  const enriched=await analyzeOffThread(entry.structure,r.frames,{
    times_fs:r.times_fs,cells:r.cells,temperature_K:r.md?.temperature??entry.config?.temperature,
    temperatures:r.temperatures,existing:r.analysis,
  }).catch(()=>null);
  if(!enriched || shown!==entry)return;
  r.analysis=enriched;
  syncMobility(enriched);
  // Seed smoothed cartoon DSSP codes from enriched peptide codes when available (avoids running WASM twice).
  if(!calm && r.frames.length>=3){
    const peps=enriched.peptides?.length?enriched.peptides:(enriched.peptide?[enriched.peptide]:[]);
    const totRes=peps.reduce((s,p)=>s+(p.residue_count??0),0);
    if(peps.length && totRes===currentResidues && peps.every(p=>p.codes?.length===r.frames.length)){
      const joined=Array.from({length:r.frames.length},(_,f)=>peps.map(p=>p.codes[f]).join(''));
      calm={entry,codes:smoothSecondary(joined)};
    }
  }
  const cur=+byId('scrub').value;
  scene.setProtonTrajectory(!focusIndices ? (enriched.protons ?? null) : null, cur);
  analysis.load(r,{preserveCvs:true});
  analysis.frame(cur);
  byId('view-analysis').hidden=byId('trajectory-analysis').hidden;
  if(calm?.entry===entry || (enriched.protons && byId('proton-toggle').checked))changeFrame(cur,true,'none');
}
function liveConfig(entry){
  if(entry.result.recording?.production_duration_fs || entry.config.steps>1000000)
    return {task:'md',temperature:entry.config.temperature};
  return entry.config;
}
async function recording(structure){
  const pending=structure.recording.endsWith('.gz')?loadRecording(structure.recording):request(structure.recording);
  // a newly opened structure shows while its recording downloads
  const early=molecule!==structure;
  if(early){loadMolecule(structure,undefined,{preselect:false});byId('replay-peptide').textContent='Loading the recording…';}
  let saved;
  try{saved=await pending;}catch(error){if(early)clearOutput();throw error;}
  if(!saved)throw Error('The recorded calculation could not be loaded.');
  const {result,id,...config}=saved;
  const entry={result,config,structure,provenance:result.recording?.figure||structure.recording_provenance||'Recorded example'};
  // loading again would reset the view, so only when the recording asks for other settings
  const live=liveConfig(entry);
  if(!early || (live.model && live.model!==document.querySelector('input[name=potential]:checked')?.value) || (live.temperature!==undefined && live.temperature!==+byId('md-temp').value))
    loadMolecule(structure,live,{preselect:false});
  addResult(entry,0);
}
async function buildFromSmiles(smiles,signal) {
  // Without the local service, build in the browser (OpenChemLib instead of RDKit).
  if(!engine)return (await import('./smiles-browser.mjs')).buildInBrowser(smiles);
  return post('api/smiles',{smiles},signal);
}
async function selectExample(item,{replay=!!item.recording,scroll=true,play=false,config}={}){
  if(working)return;
  lock(true);
  try{
    let structure=item.structure_file?{...item,...await request(item.structure_file)}:item;
    if(item.smiles && (await engineCheck)?.engine==='so3lr'){
      const built=await buildFromSmiles(item.smiles);
      structure={...item,...built,id:item.id,name:item.name};
    }
    if(replay)await recording(structure);else loadMolecule(structure,config);
    if(scroll)byId('viewer').scrollIntoView({block:'start',behavior:scrollBehavior()});
    if(play && shown?.result.frames.length>1 && !document.hidden && !reducedMotion())byId('animate').click();
  }catch(error){flash(error.message);}
  finally{lock(false);}
}
byId('replay-peptide').onclick=()=>{
  if(shown?.result.recording?.production_duration_fs){
    haltPlayback();changeFrame(0);return;
  }
  selectExample(molecule,{replay:true,scroll:false});
};
document.addEventListener('visibilitychange',()=>{if(document.hidden)haltPlayback();});
async function saveScript() {
  if (!molecule || molecule.calculation_allowed===false || atomCount(molecule)<2 || atomCount(molecule)>atomLimits.gpu || (isPeriodic(molecule) && (molecule.charge??0)!==0) || !byId('setup').reportValidity()) return;
  const config=settings(), structure={...molecule,charge:config.charge,multiplicity:config.multiplicity};
  try{
    let kernel='';
    if((isPeriodic(structure) && config.task!=='md') || (!isPeriodic(structure) && config.task==='md')){
      const response=await fetch(isPeriodic(structure)?'periodic_job.py':'native_md.py',{cache:'no-cache'});
      if(!response.ok)throw Error('Could not load the calculation source.');
      kernel=await response.text();
    }
    const {makePython}=await loadChemistry();
    const content=makePython(structure,config.model,config.task,config,kernel);
    download(structure.id+'-'+config.task+'.py',content,'text/x-python');
    flash('Python script downloaded.');
  }catch(error){flash(error.message);}
}
function resultModel(config) {return ({'so3lr-tauri-s':'Tauri S','so3lr-tauri-m':'Tauri M','so3lr-tauri-l':'Tauri L'})[config.model]??(config.model||'');}
function metric(label,value) {
  const cell=node('div');cell.append(node('small',label),node('strong',value));return cell;
}
function formatSig(value,sig=4) {
  if(!(value>0))return '0.'+'0'.repeat(sig-1);
  if(value<1)return value.toFixed(sig-1);
  const digits=Math.max(0,sig-1-Math.floor(Math.log10(value)));
  const text=value.toFixed(digits);
  return digits>0 && text.replace('.','').length>sig?value.toFixed(digits-1):text;
}
function formatLiveTime(fs) {
  if(fs>=999950)return formatSig(fs/1e6,4)+' ns';
  if(fs>=999.95)return formatSig(fs/1000,4)+' ps';
  return formatSig(fs,4)+' fs';
}
function formatElapsed(seconds) {
  if(seconds<0.01)return seconds.toFixed(3)+' s';
  if(seconds<9.995)return seconds.toFixed(2)+' s';
  if(seconds<59.95)return seconds.toFixed(1)+' s';
  const total=Math.round(seconds);
  if(total<3600)return Math.floor(total/60)+'m '+String(total%60).padStart(2,'0')+'s';
  return Math.floor(total/3600)+'h '+String(Math.floor((total%3600)/60)).padStart(2,'0')+'m';
}
const formatPace=sPerAtomStep=>sPerAtomStep.toExponential(2);
let frameTimeFormat={scale:1,unit:'fs',decimals:0};
function setFrameTimeFormat(times) {
  if(!times?.length){frameTimeFormat={scale:1,unit:'fs',decimals:0};return;}
  const top=Math.max(0,times.at(-1));
  const scale=top>=1e6?1e6:top>=1000?1000:1;
  const unit=scale===1e6?'ns':scale===1000?'ps':'fs';
  let decimals=0;
  for(let d=0;d<4;d++){
    const p=10**d;
    if(times.every(t=>Math.abs((t/scale)*p-Math.round((t/scale)*p))<1e-4)){decimals=d;break;}
    decimals=d+1;
  }
  frameTimeFormat={scale,unit,decimals};
}
const formatFrameTime=fs=>(fs/frameTimeFormat.scale).toFixed(frameTimeFormat.decimals)+' '+frameTimeFormat.unit;
function liveTimingText(elapsedS,stepsDone,atoms) {
  if(!(elapsedS>0))return '';
  const parts=[formatElapsed(elapsedS)];
  if(stepsDone>0 && atoms>0)parts.push(formatPace(elapsedS/(atoms*stepsDone))+' s/atom/step');
  return parts.join(' · ');
}
function frameView(data,index,phys=null) {
  const cell=data.cells?.[index]??molecule.cell;
  const align=molecule.id==='ala15_folded'||data.analysis?.peptide?.residue_count===15;
  const dipole=phys?phys.dipole:data.dipoles_debye?.[index];
  const forces=phys?phys.forces:frameForces(data,index);
  return {...drawn(molecule,data.frames[index],cell,data.frames[0],dipole,align,forces),cell};
}
function changeFrame(index, drawScene = true, probeMode = 'immediate') {
  if(isSculptedActive()){
    molecule.coordinates=sculptState.originalCoords.map(p=>[...p]);
    resetSculptState({notifyWorker:true});
    byId('view-status').hidden=true;
  }
  const data=shown.result;
  byId('scrub').value=index;
  const phys=resolveActivePhysics(index);
  const vector=phys?.dipole??null;
  byId('dipole-control').hidden=!vector;
  byId('dipole-label').textContent=vector?'Dipole · '+Math.hypot(...vector).toFixed(2)+' D':'Dipole';
  const classes=calm?.entry===shown?calm.codes[index]:null;
  const view=frameView(data,index,phys);
  scene.setPhysics({
    charges: sliceVisible(phys?.charges),
    hirshfeld: sliceVisible(phys?.hirshfeld),
    forces: view.forces,
    scale: phys?.scale,
  }, false);
  syncPhysicsControls(index, phys);
  scene.setProtonFrame(index);
  if(drawScene){
    const shownDipole=byId('dipole-toggle').checked?view.vector:null;
    sceneHasDipole=Boolean(shownDipole);
    scene.positions(view.positions,shownDipole,focusIndices?null:view.cell,classes);
  }
  byId('secondary').title=classes?'Secondary structure (DSSP), smoothed over neighbouring frames for playback':'Secondary structure of this frame (DSSP)';
  analysis.frame(index);
  const step=data.frame_steps?.[index]??index, last=data.frame_steps?.at(-1)??(data.frames.length-1);
  const time=data.times_fs?.[index];
  const scanVal=data.scan?.values?.[index];
  const frameLabel=shown.config.task==='trajectory'?'Frame '+(index+1)+' / '+data.frames.length:'Step '+step+' / '+last;
  const label=Number.isFinite(scanVal)
    ? scanVal.toFixed(data.scan.unit==='Å'?2:1)+data.scan.unit+' · '+(index+1)+' / '+data.frames.length
    : Number.isFinite(time)?formatFrameTime(time)+' / '+formatTime(data.times_fs.at(-1)):frameLabel;
  byId('frame-index').textContent=label;
  byId('scrub').setAttribute('aria-valuetext',label);
  describeAtom(phys);
  if(probeMode==='debounce')scheduleSnapshotProbe({immediate:false,debounceMs:80});
  else if(probeMode==='playback')scheduleSnapshotProbe({playbackMode:true});
  else if(probeMode==='immediate')scheduleSnapshotProbe({immediate:true});
}
function revealResult() {
  const behavior=scrollBehavior();
  if(innerWidth<=650){byId('viewer').scrollIntoView({block:'start',behavior});return;}
  const target=byId('measurements').hidden?byId('result'):byId('measurements');
  const bottom=target.getBoundingClientRect().bottom+scrollY+12;
  if(bottom<=innerHeight){if(scrollY>0)scrollTo({top:0,behavior});}
  else target.scrollIntoView({block:'end',behavior});
}
function addResult(entry,initialFrame) {
  const isBuiltinRecording=Boolean(entry.structure?.recording && entry.result?.recording?.production_duration_fs);
  if(isBuiltinRecording){
    const existing=journal.findIndex(e=>e.structure?.id===entry.structure.id && e.result?.recording?.production_duration_fs);
    if(existing>=0)journal.splice(existing,1);
  }
  journal.unshift(entry);
  if(journal.length>16)journal.pop();
  openResult(entry,initialFrame);
}
function openResult(entry,initialFrame=entry.result.frames.length-1) {
  haltPlayback();shown=entry;byId('result').hidden=false;
  const {result:r,config:c}=entry, multi=r.frames.length>1;
  setFrameTimeFormat(r.times_fs);
  // a saved peptide recording (Ala15, an Ala15+Lys peptide, or the three side by side)
  const recorded=!!entry.structure.recording && !!r.recording?.production_duration_fs;
  if(recorded)byId('replay-peptide').textContent='Restart recording';
  byId('view-status').hidden=true;
  byId('run-input-note').hidden=!canCalculate(molecule);
  const interval=r.times_fs?.[1]-r.times_fs?.[0];
  const uniform=multi && Number.isFinite(interval) && r.times_fs.every((t,i)=>Math.abs(t-r.times_fs[0]-i*interval)<1e-5);
  const sampling=multi?r.frames.length.toLocaleString()+' saved frames'+(uniform?' every '+formatTime(interval):''):'';
  const provenance=byId('provenance');
  byId('result-heading').hidden=recorded || (multi && Boolean(r.analysis?.peptide||r.analysis?.peptides));
  const isNptEns=String(r.md?.ensemble??'').toUpperCase().startsWith('NPT') || Boolean(r.analysis?.water?.density?.is_npt);
  const rawEnsTag=isNptEns
    ?(String(r.md?.ensemble??'').includes('(')?r.md.ensemble:'NPT ('+(r.md?.pressure_bar??c.pressure??1)+' bar)')
    :(entry.structure.cell && c.task==='md'?'NVT':'');
  const ensembleTag=rawEnsTag && String(entry.provenance??'').toUpperCase().includes('NPT') && isNptEns?'':rawEnsTag;
  const multTag=Number.isInteger(c.multiplicity) && c.multiplicity>1?'2S+1 = '+c.multiplicity:'';
  provenance.textContent=[entry.provenance,entry.structure.conformer_count>1?'Geometry '+(entry.structure.source_frame??1):'',resultModel(c),multTag,ensembleTag,r.md?.integrator,r.optimizer??r.periodic?.optimizer,sampling].filter(Boolean).join(' · ');
  byId('result-title').textContent=entry.structure.name+' · '+(taskLabel[c.task]??'Calculation');
  const metrics=[];
  if(r.scan){
    const sc=r.scan, d=sc.unit==='Å'?2:1;
    metrics.push(metric('Barrier height (ΔE‡)',sc.barrier_kcal_mol.toFixed(2)+' kcal/mol'));
    metrics.push(metric('Global minimum',sc.values[sc.min_index].toFixed(d)+sc.unit+' · '+sc.energies_eV[sc.min_index].toFixed(5)+' eV'));
    metrics.push(metric('Peak conformer',sc.values[sc.max_index].toFixed(d)+sc.unit));
    metrics.push(metric('Scan mode',sc.relaxed?'Relaxed (constrained L-BFGS)':'Rigid'));
  }else if(Number.isFinite(r.energy))metrics.push(metric(c.task==='energy'?'Potential energy':'Final potential energy',r.energy.toFixed(5)+' eV'));
  if(!recorded && c.task==='md' && Number.isFinite(r.temperatures?.at(-1)))metrics.push(metric('Final temperature',r.temperatures.at(-1).toFixed(1)+' K'));
  const nptDensity=r.analysis?.water?.density?.is_npt?r.analysis.water.density:(r.analysis?.general_periodic?.density?.is_npt?r.analysis.general_periodic.density:null);
  if(!recorded && nptDensity){
    metrics.push(metric('Mean NPT density',nptDensity.mean_g_cm3.toFixed(3)+' ± '+nptDensity.std_g_cm3.toFixed(3)+' g/cm³'));
  }
  if(['energy','relax'].includes(c.task) && r.forces?.length)metrics.push(metric('Maximum atomic force',Math.max(...r.forces.map(v=>Math.hypot(...v))).toFixed(4)+' eV/Å'));
  if(!recorded && r.times_fs?.length)metrics.push(metric('Simulated time',formatTime(r.recording?.production_duration_fs??(r.times_fs.at(-1)-r.times_fs[0]))));
  if(c.task==='relax' && (typeof r.converged==='boolean'||entry.provenance==='Stopped calculation'))metrics.push(metric('Optimization',r.converged?'Converged':entry.provenance==='Stopped calculation'?'Stopped':'Step limit reached'));
  if(!recorded && Number.isFinite(r.timing?.elapsed_s)){
    metrics.push(metric('Wall time',formatElapsed(r.timing.elapsed_s)));
    if(Number.isFinite(r.timing.s_per_atom_step) && r.timing.s_per_atom_step>0){
      const s=r.timing.s_per_atom_step, cell=metric('Pace (s/atom/step)',formatPace(s));
      const nsDay=c.task==='md' && Number.isFinite(c.timestep) && r.timing.atoms>0
        ?' · '+((86400*c.timestep*1e-6)/(s*r.timing.atoms)).toFixed(1)+' ns/day':'';
      cell.title=s.toExponential(3)+' s/atom/step ('+(s*1e6).toFixed(2)+' µs/atom/step'+nsDay+')';
      metrics.push(cell);
    }
  }
  if(c.task==='trajectory')metrics.push(metric('Saved frames',r.frames.length));
  byId('measurements').replaceChildren(...metrics);
  byId('measurements').hidden=!metrics.length;
  byId('viewport-player').hidden=!multi;
  byId('share-single').hidden=multi;
  byId('trajectory-name').textContent=r.scan?(r.scan.relaxed?'Relaxed ':'Rigid ')+r.scan.label+' scan'
    :recorded?'Saved '+formatTime(r.recording.production_duration_fs)+' trajectory':entry.provenance==='Recorded example'?'Saved example trajectory'
    :entry.provenance==='Imported coordinates'?'Imported trajectory':c.task==='md'?'Dynamics trajectory':'Optimization trajectory';
  byId('scrub').max=r.frames.length-1;
  byId('animate').disabled=!multi;
  shownPhysicsScale=computeResultPhysicsScale(r);
  const fragCoords=r.frames?.[initialFrame]??entry.structure.coordinates;
  r.fragments=detectFragments(entry.structure,fragCoords,c.charge??entry.structure.charge??0,r.partial_charges?.[initialFrame]);
  syncMobility(r.analysis);
  scene.setProtonTrajectory(!focusIndices ? (r.analysis?.protons ?? null) : null, initialFrame);
  analysis.load(r);
  // one zoom for the whole trajectory: the view fits every frame as it will be drawn
  if(multi)scene.cover(r.frames.map((_,i)=>frameView(r,i).positions));
  byId('view-analysis').hidden=byId('trajectory-analysis').hidden;
  if(r.scan){}
  else if(r.analysis?._v===3)smoothShown(entry).catch(()=>{});
  else enrichShown(entry).catch(()=>smoothShown(entry).catch(()=>{}));
  changeFrame(initialFrame);
  if(r.scan?.atoms?.length>=2)scene.setMeasuredAtoms(r.scan.atoms);
  updateContinue();
}
function lock(active) {
  working=active;
  document.body.classList.toggle('working',active);
  document.querySelectorAll('#setup input,#setup button,#setup select,#example,.input-bar button,#runs,#starting-frame,#replay-peptide,#share-result,#share-single,#share-structure,#save-trajectory,#structure-scope,#reset-geometry').forEach(el=>el.disabled=active);
  describeAtom();
  if(!active){
    configureMethod();
    updateAction();
    syncPhysicsControls();
    scheduleSnapshotProbe({immediate:!playback,playbackMode:Boolean(playback)});
  }
}
const sessionKey='so3lr-lab-active-job';
function remember(job){
  try{if(job)sessionStorage.setItem(sessionKey,JSON.stringify(job));else sessionStorage.removeItem(sessionKey);}catch{}
}
function runButtons(pausable=true) {
  const cancel=byId('cancel-job'), pause=byId('pause-job');
  cancel.hidden=false;pause.hidden=!pausable;
  cancel.disabled=pause.disabled=false;
  cancel.textContent='Stop run';pause.textContent='Pause';
  return {cancel,pause};
}
async function monitor(job) {
  activeJob=job;remember(job);
  const pausable=job.config.task!=='energy', {cancel,pause}=runButtons(pausable);
  try{
    let retries=0, lastPreviewStep=-1, firstLiveFrame=true;
    while(true){
      let state;
      try{state=await request(jobRoute(job.id));retries=0;}
      catch(error){
        if(error instanceof TypeError && ++retries<8){
          byId('engine-note').textContent='Reconnecting to local engine…';
          await new Promise(resolve=>setTimeout(resolve,2000));continue;
        }
        if(error instanceof TypeError)throw Error('Connection lost. Reload this tab with the local server running to reconnect.');
        remember(null);throw error;
      }
      if(['done','cancelled','error'].includes(state.status)){
        remember(null);
        if(state.status==='error')throw Error(state.error);
        if(state.status==='cancelled'&&!state.result){showSnapshotPreview(job.structure);flash('Run cancelled.');return;}
        if(state.result)await addWater(job.structure,state.result,job.config?.temperature);
        const entry={result:state.result,structure:job.structure,config:job.config,provenance:state.status==='cancelled'?'Stopped calculation':'Local calculation'};
        addResult(entry);
        revealResult();return;
      }
      const isPaused=state.status==='paused';
      if(pausable){
        pause.hidden=state.status==='cancelling';
        pause.disabled=state.status==='queued';
        pause.textContent=isPaused?'Resume':'Pause';
      }
      const frame=state.preview, p=state.progress, atoms=job.structure.elements.length;
      const timing=p?liveTimingText(p.elapsed_s,p.step,atoms):'';
      if(frame && frame.step>lastPreviewStep){
        lastPreviewStep=frame.step;
        if(firstLiveFrame){firstLiveFrame=false;scene.resetProtonTracker();}
        scene.positions(drawn(molecule,frame.positions,frame.cell).positions,null,focusIndices?null:frame.cell);
      }
      const shownStep=p?.step??(frame?.step>0?frame.step:null);
      if(shownStep!=null){
        const time=job.config.task==='md'?' · '+formatLiveTime(shownStep*job.config.timestep):'';
        byId('view-status').hidden=false;
        byId('view-status').textContent=(job.config.task==='md'?'Dynamics':'Optimization')+(isPaused?' (paused)':'')+' · Step '+shownStep.toLocaleString()+time+(timing?' · '+timing:'');
      }
      byId('engine-note').textContent=state.status==='cancelling'?'Stopping at the next step…':state.status==='queued'?'Waiting for engine':isPaused?'Paused'+(p?' · Step '+p.step.toLocaleString()+' / '+p.total.toLocaleString()+(timing?' · '+timing:''):''):p?'Step '+p.step.toLocaleString()+' / '+p.total.toLocaleString()+(timing?' · '+timing:''):'Running '+resultModel(job.config);
      await new Promise(resolve=>setTimeout(resolve,state.status==='queued'?700:300));
    }
  }finally{activeJob=null;cancel.hidden=true;pause.hidden=true;
    if(!shown){byId('view-status').hidden=true;displayStructure(job.structure);}
  }
}
byId('pause-job').onclick=async()=>{
  if(toggleBrowserPause){toggleBrowserPause();return;}
  if(!activeJob)return;
  const button=byId('pause-job'), resuming=button.textContent==='Resume';
  button.disabled=true;
  try{
    const state=await post(jobRoute(activeJob.id,resuming?'resume':'pause'),{});
    button.textContent=state.status==='paused'?'Resume':'Pause';
  }catch(error){flash(error.message);}
  finally{if(activeJob)button.disabled=false;}
};
byId('cancel-job').onclick=async()=>{
  if(cancelBrowserRun){cancelBrowserRun();return;}
  if(!activeJob)return;
  const button=byId('cancel-job'), pause=byId('pause-job');
  button.disabled=true;pause.disabled=true;button.textContent='Stopping…';
  try{await post(jobRoute(activeJob.id,'cancel'),{});}
  catch(error){flash(error.message);button.disabled=false;pause.disabled=false;button.textContent='Stop run';}
};
function runInBrowser(structure,config,start) {
  const worker=getBrowserWorker();
  const runId=++browserRunId;
  const {cancel,pause}=runButtons(config.task!=='energy');
  byId('engine-note').textContent='Loading SO3LR on this device…';
  announce((taskLabel[config.task]??'Calculation')+' started.');
  // The live view draws the latest frame only, and spends at most a fifth of the time drawing:
  // large structures draw slowly, and drawing competes with the run for the GPU.
  let latest=null, latestCell=null, queued=false, ended=false, paused=false, cancelling=false, cancelTimer=0, nextDraw=0, wake=null, lastStatus=null, firstLiveFrame=true;
  if(config.task==='md'){
    liveMdPull={runId,structure,latestCoords:start??structure.coordinates,latestCell:structure.cell??null,unrotate:null,activeAtom:null,targetWorld:null,targetSim:null,lastSentAt:0};
  }
  const keepAwake=()=>{
    if(ended||paused||config.task!=='md'||document.visibilityState!=='visible'||wake)return;
    navigator.wakeLock?.request('screen').then(w=>{
      if(ended||paused){w.release().catch(()=>{});return;}
      wake=w;w.addEventListener?.('release',()=>{if(wake===w)wake=null;});
    }).catch(()=>{});
  };
  keepAwake();
  if(config.task==='md')document.addEventListener('visibilitychange',keepAwake);
  const renderStatus=()=>{
    if(cancelling){
      byId('engine-note').textContent='Stopping…';
      return;
    }
    if(!lastStatus){
      byId('engine-note').textContent=paused?'Paused · loading SO3LR…':'Loading SO3LR on this device…';
      return;
    }
    if(config.task==='energy'){
      byId('view-status').hidden=false;
      byId('view-status').textContent='Single-point energy';
      byId('engine-note').textContent='Evaluating single-point energy…';
      return;
    }
    byId('view-status').hidden=false;
    // a continued run counts on from the steps before it
    const before=config.start?.step??0, totalStep=before+lastStatus.step, step=totalStep.toLocaleString();
    const simTime=config.task==='md'?' · '+formatLiveTime(totalStep*config.timestep):'';
    const timing=liveTimingText(lastStatus.elapsedS,lastStatus.step,structure.elements.length);
    const kind=config.task==='md'?(before?'Dynamics, continued':'Dynamics'):'Optimization';
    byId('view-status').textContent=kind+(paused?' (paused)':'')+' · Step '+step+simTime+(timing?' · '+timing:'');
    byId('engine-note').textContent=(paused?'Paused · ':'')+'Step '+step+' / '+(before+config.steps).toLocaleString()+(timing?' · '+timing:'');
  };
  const draw=()=>{
    const wait=nextDraw-performance.now();
    if(wait>0){setTimeout(()=>requestAnimationFrame(draw),wait);return;}
    queued=false;
    if(ended||!latest)return;
    const started=performance.now(), frame=latest, drawCell=latestCell??structure.cell;latest=null;
    const view=drawn(structure,frame,drawCell);
    if(liveMdPull && liveMdPull.runId===runId){
      liveMdPull.latestCoords=frame;
      liveMdPull.latestCell=drawCell;
      liveMdPull.unrotate=view.unrotate??null;
      if(liveMdPull.activeAtom!=null && liveMdPull.targetSim){
        const pSim=frame[liveMdPull.activeAtom];
        scene.setTugLabel(formatPullForce(pSim,liveMdPull.targetSim,drawCell));
      }
    }
    if(firstLiveFrame){firstLiveFrame=false;scene.resetProtonTracker();}
    scene.positions(view.positions,null,focusIndices?null:drawCell);
    const drawMult=liveMdPull?.activeAtom!=null?1:4;
    nextDraw=performance.now()+drawMult*(performance.now()-started);
  };
  const hardStop=()=>{
    worker.terminate();
    if(browserWorker===worker)browserWorker=null;
    if(gpuUsable===null)gpuProbe=null;
    if(sculptState){sculptState.inFlight=false;sculptState.pending=false;sculptState.pendingNewDrag=false;sculptState.dragging=false;}
    for(const fn of probeListeners)fn({gpu:false,transient:true});
    failAnalyzeWaiters('Analysis worker stopped.');
  };
  const promise=new Promise((resolve,reject)=>{
    const finish=(fn,val)=>{
      if(activeRunHandler===handler)activeRunHandler=null;
      ended=true;
      fn(val);
    };
    const discard=()=>{hardStop();finish(resolve,null);};
    // The worker answers between steps, and at the end when the frames are analyzed. If that takes long, a
    // second press gives the frames up — but never auto-discard a completed run waiting on analysis.
    const offerDiscard=(allowAutoDiscard=true)=>{
      clearTimeout(cancelTimer);
      cancelTimer=setTimeout(()=>{
        if(!allowAutoDiscard || lastStatus?.step>0){cancel.disabled=false;cancel.textContent='Discard run';}else discard();
      },allowAutoDiscard?2500:8000);
    };
    cancelBrowserRun=()=>{
      if(ended)return;
      if(cancelling){discard();return;}
      cancelling=true;
      cancel.disabled=true;pause.disabled=true;cancel.textContent='Stopping…';
      renderStatus();
      worker.postMessage({control:'cancel',runId});
      offerDiscard(true);
    };
    toggleBrowserPause=()=>{
      if(ended||cancelling)return;
      paused=!paused;
      pause.textContent=paused?'Resume':'Pause';
      worker.postMessage({control:paused?'pause':'resume',runId});
      announce(paused?'Calculation paused.':'Calculation resumed.');
      if(paused){wake?.release().catch(()=>{});wake=null;}
      else keepAwake();
      renderStatus();
    };
    const handler={
      onError(event){finish(reject,Error(event.message||'The browser simulation worker stopped.'));},
      onMessage(data){
        if(data.runId!==undefined && data.runId!==runId)return;
        if(data.cancelled){finish(resolve,null);return;}
        if(data.error){finish(reject,Error(data.error));return;}
        if(data.result){finish(resolve,data.result);return;}
        // its frames follow, once analyzed
        if(data.ended){
          cancelling=true;cancel.disabled=pause.disabled=true;byId('engine-note').textContent='Analyzing…';
          lastStatus={step:data.step};offerDiscard(false);return;
        }
        if(cancelling)return;
        if(data.positions){
          latest=data.positions;
          if(data.cell)latestCell=data.cell;
          if(data.paused)nextDraw=0;
          if(!queued){queued=true;requestAnimationFrame(draw);}
        }
        lastStatus={step:data.step,elapsedS:data.elapsedS};
        renderStatus();
      },
    };
    activeRunHandler=handler;
    const {id,elements,coordinates,cell,pbc,focus_range}=structure;
    worker.postMessage({runId,structure:{id,elements,coordinates:start??coordinates,...(cell?{cell,pbc}:{}),...(focus_range?{focus_range}:{})},config});
  });
  return promise.finally(()=>{
      ended=true;
      if(liveMdPull?.runId===runId){
        clearTimeout(pullThrottleTimer);
        pullThrottleTimer=0;
        liveMdPull=null;
        scene.cancelTug(false);
      }
      clearTimeout(cancelTimer);
      if(config.task==='md')document.removeEventListener('visibilitychange',keepAwake);
      wake?.release().catch(()=>{});wake=null;
      cancel.hidden=true;pause.hidden=true;
      cancelBrowserRun=null;toggleBrowserPause=null;
    });
}
async function runScanPes() {
  if(working || !molecule || !canScanPes(molecule) || !(currentMeasure?.atoms?.length>=2))return;
  const scanAtoms=[...currentMeasure.atoms];
  const cfg=settings();
  const scanConfig={
    task:'scan',
    atoms:scanAtoms,
    relaxed:pesRelaxed,
    points:24,
    model:cfg.model,
    charge:Number.isFinite(cfg.charge)?cfg.charge:(molecule.charge??0),
    multiplicity:cfg.multiplicity??1,
    engine:browserForces,
  };
  const startCoords=(shown?.result?.frames?.length && !isSculptedActive())
    ? shown.result.frames[+byId('scrub').value].map(p=>[...p])
    : molecule.coordinates.map(p=>[...p]);
  const prevShown=shown;
  resetSculptState({notifyWorker:false});
  clearOutput();
  displayStructure(molecule);
  scene.positions(visiblePositions(molecule,startCoords,molecule.cell));
  scene.setMeasuredAtoms(scanAtoms);
  lock(true);
  const worker=getBrowserWorker();
  const runId=++browserRunId;
  const {cancel,pause}=runButtons(false);
  byId('action').textContent='Scanning PES…';
  byId('engine-note').textContent='Preparing 1D PES scan…';
  announce('1D PES scan started.');
  let ended=false, cancelling=false, cancelTimer=0;
  const hardStop=()=>{
    worker.terminate();
    if(browserWorker===worker)browserWorker=null;
    if(gpuUsable===null)gpuProbe=null;
    if(sculptState){sculptState.inFlight=false;sculptState.pending=false;sculptState.pendingNewDrag=false;sculptState.dragging=false;}
    for(const fn of probeListeners)fn({gpu:false,transient:true});
    failAnalyzeWaiters('Analysis worker stopped.');
  };
  try{
    const result=await new Promise((resolve,reject)=>{
      const finish=(fn,val)=>{if(activeRunHandler===handler)activeRunHandler=null;ended=true;fn(val);};
      cancelBrowserRun=()=>{
        if(ended)return;
        if(cancelling){hardStop();finish(resolve,null);return;}
        cancelling=true;cancel.disabled=true;cancel.textContent='Stopping…';
        byId('engine-note').textContent='Stopping scan…';
        worker.postMessage({control:'cancel',runId});
        clearTimeout(cancelTimer);
        cancelTimer=setTimeout(()=>{cancel.disabled=false;cancel.textContent='Discard scan';},2500);
      };
      const handler={
        onError(event){finish(reject,Error(event.message||'The browser simulation worker stopped.'));},
        onMessage(data){
          if(data.runId!==undefined && data.runId!==runId)return;
          if(data.cancelled){finish(resolve,null);return;}
          if(data.error){finish(reject,Error(data.error));return;}
          if(data.result){finish(resolve,data.result);return;}
          if(data.positions){
            scene.positions(visiblePositions(molecule,data.positions,molecule.cell));
          }
          if(data.scanPoint!=null){
            const d=data.coordUnit==='Å'?2:1;
            const coordStr=Number.isFinite(data.coordValue)?data.coordValue.toFixed(d)+data.coordUnit:'';
            const dEStr=Number.isFinite(data.rel_kcal_mol)?` · ΔE = +${data.rel_kcal_mol.toFixed(2)} kcal/mol`:'';
            const tStr=Number.isFinite(data.elapsedS)?' · '+formatElapsed(data.elapsedS):'';
            const kindWord=scanAtoms.length===4?'dihedral':scanAtoms.length===3?'angle':'distance';
            byId('view-status').hidden=false;
            byId('view-status').textContent=`${scanConfig.relaxed?'Relaxed':'Rigid'} ${kindWord} scan · Point ${data.scanPoint} / ${data.scanTotal} (${coordStr})${dEStr}${tStr}`;
            byId('engine-note').textContent=`PES scan ${data.scanPoint} / ${data.scanTotal}${tStr}`;
          }
        },
      };
      activeRunHandler=handler;
      const {id,elements}=molecule;
      worker.postMessage({scan:{runId,structure:{id,elements,coordinates:startCoords},config:scanConfig}});
    });
    if(!result){
      if(prevShown)openResult(prevShown);
      else{displayStructure(molecule);applyResolvedPhysics({redraw:true});}
      scene.setMeasuredAtoms(scanAtoms);
      flash('PES scan cancelled.');
      return;
    }
    addResult({result,structure:molecule,config:scanConfig,provenance:'Browser calculation'},result.scan?.min_index??0);
    scene.setMeasuredAtoms(scanAtoms);
    announce(`1D PES scan complete. Barrier height ${result.scan.barrier_kcal_mol.toFixed(2)} kcal/mol.`);
    revealResult();
  }catch(e){
    if(prevShown)openResult(prevShown);
    else{displayStructure(molecule);applyResolvedPhysics({redraw:true});}
    scene.setMeasuredAtoms(scanAtoms);
    showError(e);
    flash(e.message);
  }finally{
    clearTimeout(cancelTimer);
    cancel.hidden=true;pause.hidden=true;
    cancelBrowserRun=null;toggleBrowserPause=null;
    lock(false);
  }
}
// a run that ended early: how much of it there is, and why
function tellStopped({stopped,frame_steps}) {
  if(!stopped)return;
  const kept='kept the first '+frame_steps.at(-1).toLocaleString()+' of '+stopped.steps.toLocaleString()+' steps.';
  if(stopped.error)showError(Error(stopped.error+' The run ended early; '+kept));
  else flash('Run stopped; '+kept);
}
// a reload or a closed tab ends a run on this device
addEventListener('beforeunload',event=>{if(cancelBrowserRun)event.preventDefault();});
async function calculate(event) {
  event.preventDefault();if(working||!molecule||!canCalculate(molecule)||runParts(molecule))return;
  const config=settings();
  resetSculptState({notifyWorker:false});
  clearOutput();displayStructure(molecule);lock(true);
  try{
    if(config.task==='md')config.seed=Math.floor(Math.random()*101);
    byId('action').textContent='Calculating…';
    if(usesLocalService(molecule, config.task)){
      const {id}=await post('api/calculate',{...config,elements:molecule.elements,coordinates:molecule.coordinates,cell:molecule.cell,pbc:molecule.pbc});
      await monitor({id,config,structure:molecule});
    }else{
      config.precision='float32';config.engine=browserForces;
      const result=await runInBrowser(molecule,config);
      if(!result){clearOutput();displayStructure(molecule);showSnapshotPreview(molecule);flash('Run cancelled.');announce('Calculation cancelled.');return;}
      addResult({result,structure:molecule,config,provenance:result.stopped?'Stopped calculation':'Browser calculation'});
      announce(result.stopped?'Calculation stopped early.':'Calculation complete.');
      if(config.task==='md')offerContinue(config);
      revealResult();
      tellStopped(result);
    }
  }catch(e){clearOutput();displayStructure(molecule);showSnapshotPreview(molecule);showError(e);}
  finally{lock(false);}
}
async function loadText(text,title) {
  const {parseXYZ}=await loadChemistry();
  const item=parseXYZ(text,title);loadMolecule(item);byId('importer').close();flash(item.elements.length+' atoms imported.');
}
async function handleFile(file) {
  if(!file)return;
  try{
    if(file.size>2000000)throw Error('Choose a file smaller than 2 MB.');
    const name=file.name.replace(/\.xyz$/i,'');
    await loadText(await file.text(),name||'Imported molecule');
  }catch(e){byId('file-error').textContent=e.message;}
  finally{byId('input-file').value='';}
}
// The bundled ac.xyz stores positions immediately after the element column.
// Reference forces and Hirshfeld ratios in the source belong to the original dataset.
async function sourceCoordinates(entry) {
  if(sourceFrames.has(entry.xyz_file))return sourceFrames.get(entry.xyz_file);
  const response=await fetch(entry.xyz_file);
  if(!response.ok)throw Error('Could not open the source XYZ.');
  const lines=(await response.text()).trimEnd().split(/\r?\n/), frames=[];
  let cursor=0;
  while(cursor<lines.length){
    const count=Number(lines[cursor].trim());
    if(count!==entry.elements.length)throw Error('Unexpected atom count in the source XYZ.');
    cursor+=2;
    const coordinates=entry.elements.map(symbol=>{
      const [element,...fields]=(lines[cursor++]??'').trim().split(/\s+/);
      const point=fields.slice(0,3).map(Number);
      if(element!==symbol || point.length!==3 || !point.every(Number.isFinite))throw Error('Invalid coordinates in the source XYZ.');
      return point;
    });
    frames.push(coordinates);
  }
  if(frames.length!==entry.conformer_count)throw Error('Unexpected geometry count in the source XYZ.');
  sourceFrames.set(entry.xyz_file,frames);return frames;
}
byId('starting-frame').onchange=async event=>{
  const frame=Number(event.target.value),entry=molecule,config=settings();
  lock(true);
  try{
    const frames=await sourceCoordinates(entry);
    loadMolecule({...entry,source_frame:frame,coordinates:frames[frame-1]},config);
  }catch(error){event.target.value=entry.source_frame??1;flash(error.message);}
  finally{lock(false);}
};
byId('setup').onsubmit=calculate;
byId('continue-run').onclick=continueRun;
byId('continue-length').onchange=updateContinue;
function onPhysicsParamChange(immediate) {
  playbackElectronicFallback=null;
  applyResolvedPhysics({redraw:true});
  scheduleSnapshotProbe(immediate ? {immediate:true} : {immediate:false,debounceMs:120});
}
byId('setup').oninput=event=>{
  if(event.target.id==='precision') {
    setupDevices(hostStatus,byId('device').value);
  }
  if(!molecule)return;
  if(event.target.id==='charge' && !molecule.cell){
    const q=byId('charge').valueAsNumber;
    if(Number.isInteger(q)){
      const curM=byId('multiplicity').valueAsNumber;
      const defM=defaultMultiplicity(molecule.elements,q);
      if(!Number.isInteger(curM) || curM<1 || ((curM - defM) & 1) !== 0){
        byId('multiplicity').value=defM;
      }
    }
  }
  byId('job-error').hidden=true;configureMethod();updateAction();
  if(!shown && event.target.id==='md-temp')showSnapshotPreview(molecule);
  if(event.target.id==='charge' || event.target.id==='multiplicity')onPhysicsParamChange(false);
};
byId('setup').addEventListener('change',event=>{
  if(!molecule)return;
  if(event.target.name==='potential' || event.target.id==='charge' || event.target.id==='multiplicity')onPhysicsParamChange(true);
});
byId('python').onclick=saveScript;
byId('dipole-toggle').onchange=()=>{
  if(shown)changeFrame(+byId('scrub').value,true,'none');
  else applyResolvedPhysics({redraw:true,updateDipole:true});
};
byId('forces-toggle').onchange=()=>{
  scene.setShowForces(byId('forces-toggle').checked);
  renderColorLegend();
  scheduleSnapshotProbe({immediate:true});
};
byId('h-toggle').onchange=()=>{scene.setShowHydrogens(byId('h-toggle').checked);};
byId('water-toggle').onchange=()=>{scene.setShowWater(byId('water-toggle').checked);};
byId('hbond-toggle').onchange=()=>{scene.setShowHBonds(byId('hbond-toggle').checked);};
byId('proton-toggle').onchange=()=>{
  const on=byId('proton-toggle').checked;
  if(!on)byId('proton-label').textContent='H⁺';
  scene.setShowProtons(on);
};
byId('snapshot-png').onclick=async()=>{
  if(!molecule)return;
  try{
    const blob=await scene.snapshotPng();
    download((molecule.id||'so3lr')+'-snapshot.png',blob,'image/png');
    flash('PNG snapshot downloaded.');
    announce('PNG snapshot downloaded.');
  }catch(e){flash(e.message);}
};
byId('mode').onchange=()=>{
  const v=byId('mode').value;
  if(backboneModes.has(v) && currentResidues>=MIN_CARTOON_RESIDUES){
    preferredBackboneStyle=v;
  }else if(!ribbonOnlyModes.has(v) && v!=='points'){
    preferredAtomStyle=v;
  }
  showStyle();
};
byId('color-mode').onchange=()=>{
  applyResolvedPhysics({redraw:false});
  showStyle();
  scheduleSnapshotProbe({immediate:true});
};
byId('tug-mode').onclick=()=>{
  tugEnabled=!tugEnabled;
  byId('tug-mode').setAttribute('aria-pressed',String(tugEnabled));
  scene.setTugMode(tugEnabled);
  if(tugEnabled && molecule && !working && !liveMdPull && !isPeriodic(molecule) && molecule.calculation_allowed!==false && atomCount(molecule)>=2 && atomCount(molecule)<=atomLimits.browser && !runParts(molecule)){
    const {model,charge,multiplicity}=snapshotProbeParams(molecule,null);
    const warmCoords=shown?.result?.frames?.length && !isSculptedActive()
      ? frameView(shown.result,+byId('scrub').value).positions
      : molecule.coordinates;
    getBrowserWorker().postMessage({
      sculptWarmup:{
        structure:{id:molecule.id,elements:molecule.elements,coordinates:warmCoords},
        model,
        charge,
        multiplicity,
        engine:browserForces,
      },
    });
  }
  announce(tugEnabled?'Molecular tweezers active. Drag an atom to steer MD or sculpt geometry.':'Molecular tweezers off.');
};
byId('reset-geometry').onclick=()=>{
  if(working || !molecule || !sculptState)return;
  const orig=sculptState.originalCoords.map(p=>[...p]);
  molecule.coordinates=orig;
  resetSculptState({notifyWorker:true});
  byId('view-status').hidden=true;
  if(shown)changeFrame(+byId('scrub').value,true,'immediate');
  else{displayStructure(molecule);applyResolvedPhysics({redraw:true,updateDipole:true});scheduleSnapshotProbe({immediate:true});}
  flash('Restored original geometry.');
};
byId('draw-sketch').onclick=()=>{
  if(scene.isDrawing()){scene.stopDraw(true);return;}
  scene.cancelTug(true);
  if(playback)haltPlayback();
  const modeSelect=byId('mode');
  if(!drawModes.has(modeSelect.value)){
    const target=currentResidues>=MIN_CARTOON_RESIDUES?'richardson':'illustrative';
    if([...modeSelect.options].some(o=>o.value===target && !o.disabled)){
      modeSelect.value=target;
      if(backboneModes.has(target))preferredBackboneStyle=target;
      else preferredAtomStyle=target;
      showStyle();
    }
  }
  byId('draw-sketch').setAttribute('aria-pressed','true');
  scene.animateDraw();
};
byId('larger').onclick=()=>scene.zoom(1.18);byId('smaller').onclick=()=>scene.zoom(1/1.18);
byId('reset').onclick=()=>scene.reset();
function expand(open) {
  const viewer=byId('viewer');
  const wasOpen=viewer.classList.contains('expanded');
  viewer.classList.toggle('expanded',open);document.body.classList.toggle('focus-mode',open);
  const label=open?'Collapse viewer':'Expand viewer';
  const btn=byId('expand');
  btn.setAttribute('aria-label',label);btn.title=label;btn.setAttribute('aria-pressed',String(open));
  for(const el of [byId('top'),document.querySelector('.settings'),byId('result'),byId('shared-note'),document.querySelector('footer')]){
    if(el)el.inert=open;
  }
  if(wasOpen && !open)btn.focus({preventScroll:true});
}
byId('expand').onclick=()=>expand(!byId('viewer').classList.contains('expanded'));
byId('view-analysis').onclick=()=>expand(false);
document.addEventListener('keydown',e=>{
  if(e.key==='Escape' && !document.querySelector('dialog[open]')){
    if(byId('viewer').classList.contains('expanded')){
      expand(false);return;
    }
    if(!working && !e.target?.closest?.('input,select,textarea') && (currentMeasure?.atoms?.length || selectedAtom!=null)){
      scene.clearMeasure();return;
    }
  }
  if(e.key===' ' && !e.ctrlKey && !e.metaKey && !e.altKey
      && !document.querySelector('dialog[open]') && !byId('viewport-player').hidden
      && !e.target?.closest?.('input,select,textarea,button,a,[role=slider]')){
    e.preventDefault();
    byId('animate').click();
  }
});
for(const dlg of document.querySelectorAll('dialog')){
  let outsideDown=false;
  const isOutside=e=>{const r=dlg.getBoundingClientRect();return e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom;};
  dlg.addEventListener('pointerdown',e=>{outsideDown=e.target===dlg && isOutside(e);});
  dlg.addEventListener('click',e=>{if(outsideDown && e.target===dlg && isOutside(e))dlg.close();outsideDown=false;});
}
byId('runs').onclick=()=>{
  const entries=byId('entries');entries.replaceChildren();
  if(!journal.length)entries.append(node('p','Open an example or run a calculation to start your history.','empty'));
  for(const entry of journal){
    const b=node('button',undefined,'entry');b.append(node('strong',entry.structure.name+(entry.structure.conformer_count>1?' · geometry '+(entry.structure.source_frame??1):'')),node('span',[taskLabel[entry.config.task],resultModel(entry.config),entry.provenance].filter(Boolean).join(' · ')));
    b.onclick=()=>{byId('journal').close();loadMolecule(entry.structure,liveConfig(entry),{preselect:false});openResult(entry);};entries.append(b);
  }
  byId('journal').showModal();
};
byId('open-trajectory').onclick=()=>{
  byId('trajectory-error').textContent='';
  byId('trajectory-file').value='';
  byId('frame-spacing').value='';
  byId('trajectory-import').showModal();
  byId('trajectory-file').focus();
};
byId('importer').addEventListener('close',()=>smilesRequest?.abort());
byId('trajectory-import').addEventListener('close',()=>trajectoryRequest?.abort());
byId('trajectory-pane').onsubmit=async event=>{
  event.preventDefault();
  const file=byId('trajectory-file').files[0], button=byId('analyze-file');
  if(!file||trajectoryRequest)return;
  const controller=new AbortController();trajectoryRequest=controller;
  button.disabled=true;button.textContent='Analyzing frames…';byId('trajectory-error').textContent='';
  try{
    if(file.size>54*1024*1024)throw Error('Choose a trajectory smaller than 54 MiB.');
    const spacing=byId('frame-spacing').valueAsNumber;
    const trajName=file.name.replace(/\.(ext)?xyz$/i,'');
    let structure, result;
    if(engine){
      const payload={name:trajName,xyz:await file.text(),spacing_fs:Number.isFinite(spacing)?spacing:undefined};
      const body=JSON.stringify(payload);
      if(new Blob([body]).size>56*1024*1024)throw Error('The encoded trajectory exceeds the 56 MiB upload limit.');
      const data=await request('api/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body,signal:controller.signal});
      if(controller.signal.aborted)return;
      ({structure,result}=data);
      await addWater(structure,result,result.md?.temperature);
    }else{
      const {parseTrajectoryXYZ}=await loadChemistry();
      const parsed=parseTrajectoryXYZ(await file.text(),{name:trajName,spacingFs:Number.isFinite(spacing)?spacing:undefined});
      if(controller.signal.aborted)return;
      ({structure,result}=parsed);
      try{
        result.analysis=await analyzeOffThread(structure,result.frames,{
          times_fs:result.times_fs,cells:result.cells,temperature_K:result.md?.temperature,temperatures:result.temperatures,
        },controller.signal);
      }catch(err){
        if(err?.name==='AbortError')throw err;
        result.analysis={};
      }
      if(controller.signal.aborted)return;
    }
    const config={task:result.task??'trajectory',model:result.model,charge:structure.charge,multiplicity:structure.multiplicity??1,temperature:result.md?.temperature,timestep:result.md?.timestep,seed:result.md?.seed};
    loadMolecule(structure,undefined,{preselect:false});const entry={structure,result,config,provenance:'Imported coordinates'};
    addResult(entry);byId('trajectory-import').close();
    byId('trajectory-file').value='';byId('frame-spacing').value='';
    byId('trajectory-analysis').scrollIntoView({block:'nearest',behavior:scrollBehavior()});
  }catch(error){if(error.name!=='AbortError')byId('trajectory-error').textContent=error.message;}
  finally{trajectoryRequest=null;button.disabled=false;button.textContent='Analyze trajectory';}
};
function openStructureInput(smiles) {
  byId('file-error').textContent='';byId('coordinates').value='';byId('smiles-error').textContent='';
  byId('import-title').textContent=smiles?'Build from SMILES':'Open XYZ';
  byId('smiles-pane').hidden=!smiles;
  byId('xyz-pane').hidden=smiles;
  byId('importer').showModal();
  byId(smiles?'smiles-text':'input-file').focus();
}
byId('open-xyz').onclick=()=>openStructureInput(false);
byId('open-smiles').onclick=()=>openStructureInput(true);
byId('smiles-pane').onsubmit=async event=>{
  event.preventDefault();
  if(smilesRequest)return;
  const input=byId('smiles-text'),button=byId('build-smiles'),controller=new AbortController();
  smilesRequest=controller;
  const smiles=input.value.trim();byId('smiles-error').textContent='';
  input.disabled=true;button.disabled=true;button.textContent='Building geometry…';
  try {
    await new Promise(resolve=>setTimeout(resolve));

    const built=await buildFromSmiles(smiles,controller.signal);
    if(!controller.signal.aborted && byId('importer').open && !byId('smiles-pane').hidden) {
      loadMolecule(built);byId('importer').close();flash('Built '+built.elements.length+' atoms · total charge '+built.charge+' e.');
    }
  }catch(error){if(error.name!=='AbortError')byId('smiles-error').textContent=error.message;}
  finally{smilesRequest=null;input.disabled=false;button.disabled=false;button.textContent='Build molecule';}
};
document.querySelectorAll('[data-dismiss]').forEach(btn=>btn.onclick=()=>btn.closest('dialog').close());
byId('input-file').onchange=e=>handleFile(e.target.files[0]);
byId('read-paste').onclick=async()=>{try{await loadText(byId('coordinates').value,'Imported molecule');}catch(e){byId('file-error').textContent=e.message;}};
const zone=byId('filezone');zone.ondragover=e=>{e.preventDefault();zone.classList.add('dragging');};zone.ondragleave=()=>zone.classList.remove('dragging');zone.ondrop=e=>{e.preventDefault();zone.classList.remove('dragging');handleFile(e.dataTransfer.files[0]);};
// a file dropped elsewhere on the page opens too, instead of replacing the page
const leaveDrop=e=>e.target.closest?.(e.dataTransfer?.types.includes('Files')?'input[type=file]':'input,textarea');
addEventListener('dragover',e=>{if(!leaveDrop(e))e.preventDefault();});
addEventListener('drop',e=>{
  if(e.defaultPrevented||leaveDrop(e))return;
  e.preventDefault();
  const file=e.dataTransfer?.files[0];
  if(!file)return;
  if(working){flash(cancelBrowserRun||activeJob?'Stop the run to open a file.':'Wait until the structure has loaded.');return;}
  const dialog=document.querySelector('dialog[open]');
  if(dialog?.id==='trajectory-import'){
    try{const dt=new DataTransfer();dt.items.add(file);byId('trajectory-file').files=dt.files;}catch{}
    return;
  }
  if(dialog?.id!=='importer'||byId('xyz-pane').hidden){dialog?.close();openStructureInput(false);}
  handleFile(file);
});
byId('scrub').oninput=e=>{haltPlayback();changeFrame(Number(e.target.value),true,'debounce');};
byId('animate').onclick=()=>{
  if(scene.isDrawing())scene.stopDraw(false);
  if(playback){haltPlayback();changeFrame(+byId('scrub').value,true,'immediate');return;}
  const data=shown.result, end=data.frames.length-1;
  if(+byId('scrub').value>=end)changeFrame(0,true,'playback');
  playButton('pause');
  byId('atom-pick').setAttribute('aria-live','off');
  const scrub=byId('scrub'), speed=byId('playback-speed');
  let position=Number(scrub.value), previous=performance.now();
  let cachedIdx=-1, viewA=null, viewB=null, blended=null;
  const fixedCell=!data.cells && molecule.cell && molecule.elements.length<=LARGE_ATOM_LIMIT?molecule.cell:null;
  const cellLat=fixedCell?lattice(fixedCell):null;
  function advance(now) {
    position+=Math.max(0,now-previous)*30*Number(speed.value)/1000;
    previous=now;
    const index=Math.min(end,Math.floor(position));
    const alpha=position-index;
    const willBlend=index<end && alpha>0.001 && !data.cells && (!molecule.cell || cellLat);
    if(index!==Number(scrub.value))changeFrame(index,!willBlend,'playback');
    if(willBlend){
      if(cachedIdx!==index){
        viewA=cachedIdx+1===index && viewB?viewB:frameView(data,index);
        viewB=frameView(data,index+1);
        cachedIdx=index;
      }
      const pA=viewA.positions, pB=viewB.positions, n=pA.length;
      if(blended?.length!==n)blended=Array.from({length:n},()=>[0,0,0]);
      const wrap=cellLat && !focusIndices;
      for(let i=0;i<n;i++){
        const a=pA[i], b=pB[i], to=blended[i];
        for(let k=0;k<3;k++)to[k]=b[k]-a[k];
        // each atom moves to its nearest image
        const step=wrap?cellLat.cart(cellLat.fractions(to).map(u=>u-Math.round(u))):to;
        for(let k=0;k<3;k++)to[k]=a[k]+alpha*step[k];
      }
      const showDipole=byId('dipole-toggle').checked && viewA.vector && viewB.vector;
      const vec=showDipole?[0,1,2].map(k=>(1-alpha)*viewA.vector[k]+alpha*viewB.vector[k]):null;
      const classes=calm?.entry===shown?calm.codes[index]:null;
      const activeCell=focusIndices?null:fixedCell;
      scene.positions(blended,vec,activeCell,classes,!activeCell);
    }
    if(index===end){haltPlayback();changeFrame(end,true,'immediate');}
    else playback=requestAnimationFrame(advance);
  }
  playback=requestAnimationFrame(advance);
};
function saveTrajectory() {
  if(!shown)return;
  const {result:r,structure:s,config:c}=shown;
  const last=r.frames.length-1, lines=[];
  for(const [index,coordinates] of r.frames.entries()) {
    const forces=index===last?r.forces:null;
    const charges=r.partial_charges?.[index], dipole=r.dipoles_debye?.[index];
    const fields='species:S:1:pos:R:3'+(charges?':partial_charges:R:1':'')+(forces?':forces:R:3':'');
    const cell=r.cells?.[index]??s.cell;
    const meta=['Properties='+fields,'charge='+(c.charge??s.charge??0),'task='+c.task,cell?'pbc="T T T"':'pbc="F F F"'];
    if(Number.isInteger(c.multiplicity) && c.multiplicity>1)meta.push('multiplicity='+c.multiplicity);
    if(cell)meta.push('Lattice="'+cell.flat().join(' ')+'"');
    const optimizer=r.periodic?.optimizer??r.optimizer;
    if(optimizer)meta.push('optimizer='+JSON.stringify(optimizer));
    if(c.model)meta.push('model='+c.model);
    if(r.precision)meta.push('precision='+r.precision);
    if(charges)meta.push('charge_source=so3lr');
    if(dipole)meta.push('dipole_debye="'+dipole.join(' ')+'"');
    if(Number.isFinite(r.energies?.[index]))meta.push('energy='+r.energies[index]);
    if(r.scan){
      meta.push('scan_kind='+r.scan.kind);
      if(Number.isFinite(r.scan.values?.[index]))meta.push('scan_coord='+r.scan.values[index]);
      if(Number.isFinite(r.scan.rel_kcal_mol?.[index]))meta.push('scan_rel_kcal_mol='+r.scan.rel_kcal_mol[index].toFixed(4));
    }
    if(Number.isFinite(r.kinetic_energies?.[index]))meta.push('kinetic_energy_eV='+r.kinetic_energies[index]);
    if(Number.isFinite(r.temperatures?.[index]))meta.push('temperature_K='+r.temperatures[index]);
    if(Number.isFinite(r.pressures_bar?.[index]))meta.push('pressure_bar='+r.pressures_bar[index]);
    if(Number.isFinite(r.times_fs?.[index]))meta.push('time_fs='+r.times_fs[index]);
    if(s.conformer_count>1)meta.push('source_geometry='+(s.source_frame??1));
    if(r.md?.integrator)meta.push('integrator="'+r.md.integrator+'"');
    if(r.md?.engine)meta.push('md_engine='+r.md.engine);
    const backend=r.md?.force_backend??r.force_backend;
    if(backend)meta.push('force_backend="'+backend+'"');
    if(Number.isFinite(r.md?.temperature))meta.push('target_temperature_K='+r.md.temperature);
    if(c.task==='md'){
      meta.push('ensemble='+(r.md?.ensemble??'NVT'));
      if(r.md?.thermostat)meta.push('thermostat="'+r.md.thermostat+'"');
      else if(r.md?.integrator?.includes('Langevin'))meta.push('thermostat=Langevin');
      if(r.md?.barostat)meta.push('barostat='+JSON.stringify(r.md.barostat));
      for(const [name,value] of [['friction_per_fs',r.md?.friction_per_fs],['timestep_fs',c.timestep],['seed',c.seeds?undefined:c.seed],
                                 ['target_pressure_bar',r.md?.pressure_bar],['tau_p_fs',r.md?.tau_p_fs],
                                 ['temperature_dof',r.md?.temperature_dof],['chain_length',r.md?.chain_length],['lr_cutoff_A',r.md?.lr_cutoff_A]]){
        if(Number.isFinite(value))meta.push(name+'='+value);
      }
      if(c.seeds)meta.push('seeds="'+c.seeds.join(',')+'"');
    }
    if(c.task!=='energy' && Number.isInteger(r.frame_steps?.[index]))meta.push('step='+r.frame_steps[index]);
    if(index===last && Number.isFinite(r.timing?.elapsed_s)){
      meta.push('wall_time_s='+r.timing.elapsed_s.toFixed(4));
      if(Number.isFinite(r.timing.s_per_atom_step) && r.timing.s_per_atom_step>0)meta.push('s_per_atom_step='+r.timing.s_per_atom_step.toExponential(4));
    }
    lines.push(String(s.elements.length),meta.join(' '));
    s.elements.forEach((sym,i)=>lines.push([sym,...coordinates[i],...(charges?[charges[i]]:[]),...(forces?forces[i]:[])].join(' ')));
  }
  download(s.id+'-'+c.task+'-trajectory.extxyz',lines.join('\n')+'\n','text/plain');
}
byId('save-trajectory').onclick=saveTrajectory;

async function copyText(text) {
  try {
    if (navigator.clipboard?.writeText) { await navigator.clipboard.writeText(text); return; }
  } catch {}
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.append(ta);
  ta.select();
  document.execCommand('copy');
  ta.remove();
}

function showCollaboratorNote(text) {
  const clean = (text ?? '').trim();
  byId('shared-note').hidden = !clean;
  byId('shared-note-text').textContent = clean;
}
byId('dismiss-shared-note').onclick = () => { byId('shared-note').hidden = true; };

async function currentShareContext() {
  if (!molecule) return null;
  const entry = shown ?? await (async () => {
    const water = molecule?.cell ? (await loadBrowserAnalysis()).analyzeWater(molecule, [molecule.coordinates]) : null;
    return {
      structure: molecule,
      config: { ...settings(), task: 'structure' },
      result: { frames: [molecule.coordinates], energies: [], ...(water ? { analysis: { water }, snapshot_preview: true } : {}) },
      provenance: 'Shared structure',
    };
  })();
  const view = {
    style: byId('mode').value,
    color: byId('color-mode').value,
    paper: paperOverride,
    frame: shown ? +byId('scrub').value : 0,
    dipole: byId('dipole-toggle').checked,
    hbonds: byId('hbond-toggle').checked,
    protons: byId('proton-toggle').checked,
    water: byId('water-toggle').checked,
  };
  const metrics = shown
    ? Array.from(byId('measurements').children, el => [
        el.querySelector('small')?.textContent ?? '',
        el.querySelector('strong')?.textContent ?? '',
      ]).filter(([k, v]) => k && v)
    : [];
  let dsspCodes = calm?.entry === entry ? calm.codes : null;
  if (!dsspCodes && currentResidues >= 3 && entry.result?.frames?.length) {
    try {
      const raw = await scene.secondarySeries(
        entry.result.frames.map((c, k) => visiblePositions(entry.structure, c, entry.result.cells?.[k] ?? entry.structure.cell)),
        focusIndices ? null : entry.result.cells
      );
      if (raw) dsspCodes = raw.length >= 3 ? smoothSecondary(raw) : raw;
    } catch {}
  }
  const note = byId('share-note').value.trim();
  const safeId = String(entry.structure.id || 'so3lr').replace(/[^a-zA-Z0-9._-]+/g, '-').replace(/^-+|-+$/g, '') || 'so3lr';
  const safeTask = String(entry.config?.task || 'report').replace(/[^a-zA-Z0-9._-]+/g, '-') || 'report';
  const slug = safeId + '-' + safeTask + '-report.html';
  return { entry, view, metrics, dsspCodes, note, reportFilename: slug };
}

// What the share buttons do: with what is on screen and share.mjs, progress and errors in the dialog.
let shareSeq = 0;
async function sharing(action) {
  const token = ++shareSeq;
  const hint = byId('share-hint');
  try {
    const [context, share] = await Promise.all([currentShareContext(), loadShare()]);
    if (!context || token !== shareSeq) return;
    const link = () => share.encodeShareUrl(context);
    const message = await action({ context, share, link });
    if (token === shareSeq) hint.textContent = message;
  } catch (error) {
    if (token === shareSeq) hint.textContent = error.message;
  }
}
const kilobytes = bytes => (bytes / 1024).toFixed(1) + ' KB';

function openShareDialog() {
  if (!molecule) return;
  byId('share-hint').textContent = 'Preparing share summary…';
  byId('share-dialog').showModal();
  byId('share-note').focus();
  return sharing(async ({ context, link }) => {
    const frames = context.entry.result?.frames?.length ?? 1, info = await link();
    const longWarn = info.bytes > 32768 ? ' · URL is long; prefer the offline HTML report.' : '';
    return frames > 1
      ? `HTML report includes all ${frames.toLocaleString()} frames offline · Share link (${kilobytes(info.bytes)}${info.subsampled ? `, ${info.keptFrames} key frames` : ''})${longWarn}.`
      : `HTML report & share link (${kilobytes(info.bytes)}) ready${longWarn}.`;
  });
}
byId('share-result').onclick = openShareDialog;
byId('share-single').onclick = openShareDialog;
byId('share-structure').onclick = openShareDialog;

byId('download-report').onclick = async () => {
  const button = byId('download-report');
  button.disabled = true;
  await sharing(async ({ context, share }) => {
    const html = await share.buildInteractiveReportHtml({ ...context, workbenchUrl: share.publicBaseUrl(new URL('.', location.href).href) });
    download(context.reportFilename, html, 'text/html;charset=utf-8');
    flash('Interactive HTML report downloaded.');
    return `Downloaded ${context.reportFilename} (${kilobytes(html.length)}, works 100% offline).`;
  });
  button.disabled = false;
};
byId('copy-share-link').onclick = () => sharing(async ({ link }) => {
  const info = await link();
  await copyText(info.url);
  flash('Share link copied to clipboard.');
  return `Copied shareable URL (${kilobytes(info.bytes)}${info.subsampled ? `, ${info.keptFrames}/${info.totalFrames} frames` : ''}).`;
});
byId('copy-notebook-code').onclick = () => sharing(async ({ context, share, link }) => {
  await copyText(share.makeNotebookSnippet({ reportFilename: context.reportFilename, shareUrl: (await link()).url }));
  flash('Notebook embed snippet copied.');
  return 'Copied JupyterLab / Marimo Python embed snippet to clipboard.';
});

async function restoreSharedDoc(doc) {
  if (!doc?.structure || !doc?.result) return false;
  const v = doc.view ?? {};
  paperOverride = typeof v.paper === 'boolean' ? v.paper : null;
  const vColor = normalizeColorParam(v.color) || 'auto';
  const vStyle = v.style;
  if (vStyle) {
    startupExplicitStyle = vStyle;
    if (backboneModes.has(vStyle)) preferredBackboneStyle = vStyle;
    else if (vStyle !== 'points') preferredAtomStyle = vStyle;
  }
  const entry = {
    structure: doc.structure,
    result: doc.result,
    config: doc.config ?? { task: doc.result.frames?.length > 1 ? 'trajectory' : 'energy' },
    provenance: doc.provenance || 'Shared calculation',
  };
  const temperature = entry.result.md?.temperature ?? entry.config?.temperature;
  if (!entry.result.analysis && entry.result.frames?.length > 1) {
    try { entry.result.analysis = await (await loadBrowserAnalysis()).analyzeFrames(entry.structure, entry.result.frames, { times_fs: entry.result.times_fs, cells: entry.result.cells, temperature_K: temperature, temperatures: entry.result.temperatures }); } catch {}
  } else await addWater(entry.structure, entry.result, temperature);
  const structureOnly = entry.config?.task === 'structure'
    && (entry.result?.frames?.length ?? 0) <= 1
    && !Number.isFinite(entry.result?.energy);
  loadMolecule(entry.structure, structureOnly ? undefined : liveConfig(entry), { preselect: structureOnly });
  startupExplicitStyle = null;
  startupProtons = null;
  const colorPicker = byId('color-mode');
  colorPicker.value = [...colorPicker.options].some(o => o.value === vColor && !o.disabled) ? vColor : 'auto';
  showStyle();
  if (!structureOnly) {
    if (Array.isArray(doc.dsspCodes) && doc.dsspCodes.length === entry.result.frames?.length) {
      calm = { entry, codes: doc.dsspCodes };
    }
    const initialFrame = Number.isInteger(v.frame)
      ? Math.max(0, Math.min(entry.result.frames.length - 1, v.frame))
      : entry.result.frames.length - 1;
    addResult(entry, initialFrame);
    if (vColor === 'rmsf' && [...colorPicker.options].some(o => o.value === 'rmsf' && !o.disabled)) {
      colorPicker.value = 'rmsf';
      showStyle();
    } else if (PHYSICS_COLOR_MODES.has(vColor) && [...colorPicker.options].some(o => o.value === vColor && !o.disabled)) {
      colorPicker.value = vColor;
      showStyle();
      applyResolvedPhysics({ redraw: true });
      scheduleSnapshotProbe({ immediate: true });
    }
    if (v.dipole && byId('dipole-control') && !byId('dipole-control').hidden) {
      byId('dipole-toggle').checked = true;
      changeFrame(initialFrame, true, 'none');
    }
  } else if (PHYSICS_COLOR_MODES.has(colorPicker.value)) {
    applyResolvedPhysics({ redraw: true });
    scheduleSnapshotProbe({ immediate: true });
  }
  if (v.hbonds && byId('hbond-control') && !byId('hbond-control').hidden) {
    byId('hbond-toggle').checked = true;
    scene.setShowHBonds(true);
  }
  if (typeof v.protons === 'boolean' && byId('proton-control') && !byId('proton-control').hidden) {
    byId('proton-toggle').checked = v.protons;
    if (!v.protons) byId('proton-label').textContent = 'H⁺';
    scene.setShowProtons(v.protons);
  }
  if (typeof v.water === 'boolean' && byId('water-control') && !byId('water-control').hidden) {
    byId('water-toggle').checked = v.water;
    scene.setShowWater(v.water);
  }
  showCollaboratorNote(doc.note);
  if (doc.note) byId('share-note').value = doc.note;
  return true;
}
function setupDevices(status,requested='auto') {
  const picker=byId('device'), precision=byId('precision').value;
  const devices=(status?.devices??[]).filter(d=>d.precisions.includes(precision));
  const preferred=devices.find(d=>d.id==='gpu')??devices.find(d=>d.id==='cpu');
  for(const row of document.querySelectorAll('.device-row'))row.hidden=!status?.devices?.some(d=>d.id==='gpu');
  const automatic=new Option(preferred?'Automatic · '+preferred.id.toUpperCase():'Automatic','auto');
  const choices=['cpu','gpu'].map(id=>{
    const found=devices.find(device=>device.id===id);
    const opt=new Option(id.toUpperCase()+(engine&&!found?' unavailable':''),id);
    opt.disabled=engine&&!found;
    if(found)opt.title=found.name;
    return opt;
  });
  picker.replaceChildren(automatic,...choices);
  picker.value=(!engine||devices.some(d=>d.id===requested))?requested:'auto';
  picker.title=engine?'Available for '+precision+' on this host: '+devices.map(d=>d.name).join(', '):'Device requested in the downloaded code';
}
const repoFactsKey='so3lr-github-facts-v1';
function formatRepoCount(n){
  return !(n>=0)?'':n>=1000?(n/1000).toFixed(n>=10000?0:1).replace(/\.0$/,'')+'k':String(n);
}
function applyRepoFacts(facts){
  if(!facts)return;
  if(facts.version)byId('repo-version').textContent=facts.version.startsWith('v')?facts.version:'v'+facts.version;
  if(Number.isFinite(facts.stars))byId('repo-stars').textContent=formatRepoCount(facts.stars);
  if(Number.isFinite(facts.forks))byId('repo-forks').textContent=formatRepoCount(facts.forks);
}
async function refreshRepoFacts(){
  let cached=null;
  try{cached=JSON.parse(localStorage.getItem(repoFactsKey));}catch{}
  if(cached)applyRepoFacts(cached);
  if(navigator.webdriver || (cached?.ts && Date.now()-cached.ts<3600_000))return;
  try{
    const base='https://api.github.com/repos/general-molecular-simulations/so3lr';
    const [repoRes,relRes]=await Promise.all([fetch(base),fetch(base+'/releases/latest')]);
    if(!repoRes.ok)return;
    const repo=await repoRes.json();
    let version=cached?.version||'v0.2.0';
    if(relRes.ok){
      const rel=await relRes.json();
      if(rel?.tag_name)version=rel.tag_name;
    }else{
      const tagsRes=await fetch(base+'/tags?per_page=1');
      if(tagsRes.ok){const tags=await tagsRes.json();if(tags?.[0]?.name)version=tags[0].name;}
    }
    const next={version,stars:repo.stargazers_count,forks:repo.forks_count,ts:Date.now()};
    applyRepoFacts(next);
    try{localStorage.setItem(repoFactsKey,JSON.stringify(next));}catch{}
  }catch{}
}

async function initialize(){
  refreshRepoFacts();
  // DSSP (42 kB) loads with the examples, so the opening recording's helices are coloured from
  // its first frames instead of after the structure has appeared.
  loadDssp().catch(()=>{});
  try{
    const local=['/','/index.html'].includes(location.pathname) && ['127.0.0.1','localhost','[::1]'].includes(location.hostname);
    engineCheck=(local?request('api/status').catch(()=>null):Promise.resolve(null)).then(status=>{
      hostStatus=status;engine=status?.engine==='so3lr';
      byId('trajectory-checking').hidden=true;
      byId('trajectory-local-note').hidden=engine;
      byId('trajectory-pane').hidden=false;
      return status;
    });
    const [core,paper]=await Promise.all(['molecules.json','paper-catalog.json'].map(path=>request(path)));
    const folded=core.find(s=>s.id==='ala15_folded');
    Object.assign(folded,{recording:'ala15-paper.recording.gz',default_task:'md',source_url:'https://arxiv.org/html/2611.06237v1'});
    // Ala15 with a protonated lysine at either end, one run each
    for(const [id,recording] of [['ala15_lys_last','ala15-lys-last.recording.gz'],['ala15_lys_first','ala15-lys-first.recording.gz']]){
      const lys=core.find(s=>s.id===id);
      if(lys)Object.assign(lys,{recording,default_task:'md',view:'as-given',cartoon_coil:.6});
    }
    // the opening page: Ala15 to the left of that pair, three runs side by side (index.html
    // preloads this recording)
    const trio=core.find(s=>s.id==='polyala_trio');
    if(trio)Object.assign(trio,{recording:'polyala-trio.recording.gz',default_task:'md',view:'as-given',cartoon_coil:.6});
    const landing=trio??folded;
    core.forEach(s=>s.group='Molecular examples');
    // a saved recording opens on any device; WebGPU also runs periodic cells and structures up to atomLimits.gpu
    const inCatalog=item=>item.recording||withinLimits(item)||(item.calculation_allowed!==false && atomCount(item)>=2 && atomCount(item)<=atomLimits.gpu && browserForces==='webgpu');
    const items=exampleItems=[...core,...paper].filter(inCatalog);
    for(const item of items)item.default_model??='so3lr-tauri-m';
    items.sort((a,b)=>atomCount(a)-atomCount(b));
    // Group examples by scientific category, smallest-first inside each group, while keeping the
    // picker label "Examples" (the heading names the structure shown).
    const exampleSection = item => {
      if (item.section) return item.section;
      if (isPeriodic(item)) return 'Condensed phase (periodic)';
      if (['ala4', 'ala15_folded', 'ala15_lys_last', 'ala15_lys_first', 'polyala_trio', 'paper-test-lip', 'paper-test-sug'].includes(item.id)) return 'Peptides & biomolecules';
      if (['stacked-gc', 'paper-test-dna', 'paper-test-ion'].includes(item.id)) return 'Nucleic acids & ions';
      return 'Small molecules & non-covalent';
    };
    const sectionOrder = [
      'Small molecules & non-covalent',
      'Metals, spin & catalysis',
      'Peptides & biomolecules',
      'Nucleic acids & ions',
      'Condensed phase (periodic)',
    ];
    const picker=byId('example');
    const optGroups = sectionOrder.map(label => {
      const members = items.filter(item => exampleSection(item) === label);
      if (!members.length) return null;
      const g = document.createElement('optgroup');
      g.label = label;
      g.append(...members.map(item => Object.assign(
        node('option', item.name + ' · ' + atomCount(item).toLocaleString() + ' atoms'),
        { value: item.id, title: item.description || item.source || item.name },
      )));
      return g;
    }).filter(Boolean);
    picker.replaceChildren(Object.assign(node('option','Examples'),{value:'',hidden:true}), ...optGroups);
    picker.onchange=()=>{const item=items.find(e=>e.id===picker.value);picker.value='';if(item)selectExample(item,{scroll:false});};
    let job;try{job=JSON.parse(sessionStorage.getItem(sessionKey));}catch{}
    const query=new URLSearchParams(location.search),example=query.get('example'),remoteTraj=query.get('trajectory');
    let sharedDoc=null;
    if(location.hash.startsWith('#share=')){
      try{sharedDoc=await (await loadShare()).decodeShareHash(location.hash);}catch(e){flash('Could not open shared link: '+e.message);}
    }else if(remoteTraj){
      try{sharedDoc=await (await loadShare()).loadRemoteShared(remoteTraj);}catch(e){flash('Could not load shared trajectory: '+e.message);}
    }
    // older links: ala15, and the two lysine peptides that were one example (now in the opening three)
    const explicitUrl = Boolean(sharedDoc || example || remoteTraj);
    const preset=items.find(item=>item.id===({ala15:'ala15_folded',ala15_lys_pair:'polyala_trio'}[example]??example))??landing;
    const online=await engineCheck;
    if(!engine && job?.id){remember(null);job=null;}
    if(!engine)byId('smiles-help').textContent='Build a 3D starting geometry with explicit hydrogens in your browser. Use @ or @@ to specify a chiral center.';
    const shouldReconnect = Boolean(engine && !explicitUrl && job?.id && job.config && job.structure);
    if(!shouldReconnect && !sharedDoc){
      await selectExample(preset,{replay:query.get('view')!=='structure' && !!preset.recording,scroll:false,play:!example && !query.get('draw') && !query.has('frame')});
    }
    startupExplicitStyle=null;
    startupProtons=null;
    if(sharedDoc){
      await restoreSharedDoc(sharedDoc);
    }else if(!shouldReconnect){
      if(query.has('frame') && shown?.result?.frames?.length){
        const f=Math.max(0,Math.min(shown.result.frames.length-1,Number(query.get('frame'))||0));
        changeFrame(f);
      }
      if(query.get('note')){showCollaboratorNote(query.get('note'));byId('share-note').value=query.get('note');}
    }
    if(query.get('draw')==='1' && !reducedMotion())byId('draw-sketch').click();
    setupDevices(online,byId('device').value);updateAction();
    window.addEventListener('hashchange',async()=>{
      if(working || !location.hash.startsWith('#share='))return;
      lock(true);
      try{
        const doc=await (await loadShare()).decodeShareHash(location.hash);
        if(doc)await restoreSharedDoc(doc);
      }catch(e){flash(e.message);}
      finally{lock(false);}
    });
    if(shouldReconnect){
      loadMolecule(job.structure,job.config,{preselect:false});lock(true);byId('action').textContent='Calculating…';
      try{await monitor(job);}catch(e){showError(e);}
      finally{lock(false);}
    }else if(!molecule){await selectExample(preset,{scroll:false});}

  }catch(err){byId('engine-note').textContent='Could not load workspace';flash(err.message);}
}
initialize();
