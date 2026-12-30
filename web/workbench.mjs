import {createScene,tint,neighbors,LARGE_ATOM_LIMIT,CHARGE_STOPS,HIRSHFELD_STOPS,FORCE_STOPS,DELTA_Q_STOPS,FUKUI_STOPS} from './renderer.mjs';
import {defaultMultiplicity,electronCount,elementName,hillFormula,symbols,validateMultiplicity} from './atomic-data.mjs';
import {lattice} from './cell.mjs';
import {secondaryClasses,cartoonClasses,cartoonClass,cartoonColor,chainColor,nucleicBaseColors,nucleicBaseOrder,MOBILITY_STOPS,smoothSecondary,loadDssp} from './secondary.mjs';
import {alignedView} from './alignment.mjs';
import {createAnalysis,formatTime} from './analysis.mjs';
import {glyph,mountGlyphs} from './glyphs.mjs';
import {decodedBytes} from './download.mjs';
import {createLabTools} from './lab-tools.mjs';

// Match chemistry.mjs atomLimits inline so initial boot does not pull chemistry.mjs.
const atomLimits = { browser: 256, gpu: 10000 };
let chemistryMod = null, browserAnalysisMod = null, shareMod = null;
let omniboxMod = null, reelMod = null, benchMod = null, rfd4Mod = null, protonateMod = null, solvateMod = null;
const loadChemistry = () => (chemistryMod ??= import('./chemistry.mjs'));
const loadBrowserAnalysis = () => (browserAnalysisMod ??= import('./browser-analysis.mjs'));
const loadShare = () => (shareMod ??= import('./share.mjs'));
const loadOmnibox = () => (omniboxMod ??= import('./omnibox.mjs'));
const loadReel = () => (reelMod ??= import('./reel-studio.mjs'));
const loadBench = () => (benchMod ??= import('./benchmark-suite.mjs'));
const loadRfd4 = () => (rfd4Mod ??= import('./rfd4-bridge.mjs'));
const loadProtonate = () => (protonateMod ??= import('./protonate.mjs'));
const loadSolvate = () => (solvateMod ??= import('./solvate.mjs'));

const byId = name => document.getElementById(name);
const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const scrollBehavior = () => reducedMotion() ? 'auto' : 'smooth';
const taskLabel = {energy:'Single-point energy',relax:'Geometry optimization',md:'Molecular dynamics',scan:'1D PES scan',conformers:'Conformer ensemble',trajectory:'Imported trajectory',structure:'Molecular structure'};
function announce(text) {
  const el = byId('sr-status');
  if (!el || !text) return;
  el.textContent = '';
  requestAnimationFrame(() => { el.textContent = text; });
}
const sourceFrames = new Map();
const journal = [];
let activeJob=null;
let cancelBrowserRun=null, toggleBrowserPause=null, runPaused=false, discardPausedRun=null, calcRunSeq=0;
let molecule, engine = false, working = false, shown = null, shownPhysicsScale = null;
// Browser forces: SO3LR on the GPU through WebGPU where it can run, else the so3lr CPU engine's
// kernels (browser-force.mjs); ?engine=kernels picks the CPU kernels.
const browserForces = new URLSearchParams(location.search).get('engine') === 'kernels' ? 'kernels' : 'webgpu';
let focusIndices=null;
// the examples in the menu (a page made of separate peptides runs each on its example's page)
let exampleItems=[], allCatalogItems=[];
let selectedAtom = null, currentMeasure = null, measureIsAuto = false, settingAutoMeasure = false, lastAtomPickText = '', lastAtomPickSig = '', playback = 0, toastTimeout = 0;
let trajectoryRequest = null, hostStatus = null, engineCheck;
let pesRelaxed = true;
let activeMdLatestCoords = null;
let activeDesignAudit = null, showGhostPose0 = true;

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
function elementRangeLabel(elements) {
  if (!elements?.length) return null;
  const zs = [...new Set(elements.map(el => symbols.indexOf(el)).filter(z => z > 0))].sort((a, b) => a - b);
  if (zs.length <= 12) return null;
  let contiguous = true;
  for (let i = 1; i < zs.length; i++) if (zs[i] !== zs[i - 1] + 1) { contiguous = false; break; }
  return contiguous ? `${symbols[zs[0]]}–${symbols[zs[zs.length - 1]]}` : `${zs.length} elements`;
}
const ION_CHARGES = { Na: 1, K: 1, Li: 1, Mg: 2, Ca: 2, Cl: -1, Br: -1, F: -1, I: -1 };
const ION_ORDER = ['Na', 'K', 'Li', 'Mg', 'Ca', 'Cl', 'Br', 'F', 'I'];
function chargeSuffix(q) {
  if (!Number.isInteger(q) || q === 0) return '';
  const abs = Math.abs(q);
  return '^' + (abs > 1 ? String(abs) : '') + (q > 0 ? '+' : '-');
}
function factorEnvIonsAndWater(envElements) {
  const counts = {};
  for (const el of envElements) counts[el] = (counts[el] ?? 0) + 1;
  const nO = counts.O ?? 0, nH = counts.H ?? 0;
  if (nH !== 2 * nO) return null;
  let ionCharge = 0;
  const ionTerms = [];
  for (const sym of Object.keys(counts)) {
    if (sym === 'O' || sym === 'H') continue;
    if (!(sym in ION_CHARGES)) return null;
  }
  for (const sym of ION_ORDER) {
    const cnt = counts[sym] ?? 0;
    if (!cnt) continue;
    const q = ION_CHARGES[sym];
    ionCharge += cnt * q;
    ionTerms.push(`${cnt > 1 ? cnt.toLocaleString('en-US') + ' ' : ''}${sym}${chargeSuffix(q)}`);
  }
  return { ionTerms, ionCharge, nWaters: nO };
}
function resolveChemFormula(entry) {
  const range = elementRangeLabel(entry?.elements);
  if (range) return range;
  if (entry?.display_formula) return entry.display_formula;
  const els = entry?.elements;
  const totalQ = Number.isInteger(entry?.charge) ? entry.charge : 0;
  if (els?.length) {
    if (Array.isArray(entry.focus_range) && entry.focus_range.length === 2) {
      const [s0, s1] = entry.focus_range;
      if (s0 >= 0 && s1 > s0 && s1 < els.length) {
        const env = els.slice(0, s0).concat(els.slice(s1));
        const factored = factorEnvIonsAndWater(env);
        if (factored && (factored.nWaters > 0 || factored.ionTerms.length > 0)) {
          const solFormula = hillFormula(els.slice(s0, s1));
          const solQ = totalQ - factored.ionCharge;
          const terms = [solFormula + chargeSuffix(solQ), ...factored.ionTerms];
          if (factored.nWaters > 0) terms.push(`${factored.nWaters > 1 ? factored.nWaters.toLocaleString('en-US') + ' ' : ''}H2O`);
          return terms.join(' · ');
        }
      }
    }
    const pureEnv = factorEnvIonsAndWater(els);
    if (pureEnv && pureEnv.nWaters >= 2 && pureEnv.ionCharge === totalQ) {
      return [...pureEnv.ionTerms, `${pureEnv.nWaters.toLocaleString('en-US')} H2O`].join(' · ');
    }
  }
  const raw = entry?.formula || (els?.length ? hillFormula(els) : '');
  const normalized = raw === 'H3N' ? 'NH3' : raw;
  return normalized ? normalized + chargeSuffix(totalQ) : '';
}
function renderChemFormulaNode(str) {
  const wrap = node('span', undefined, 'chem-formula');
  if (!str) return wrap;
  const terms = String(str).split(/\s*·\s*/).filter(Boolean);
  terms.forEach((term, idx) => {
    if (idx > 0) wrap.append(node('span', '·', 'chem-dot'));
    let rest = term.trim();
    const coef = /^(\d[\d,]*)\s+(.+)$/.exec(rest);
    if (coef) {
      wrap.append(node('span', coef[1] + '\u2009', 'chem-coef'));
      rest = coef[2];
    }
    let chargeText = '';
    const expQ = /\^(\d*[+-])$/.exec(rest);
    if (expQ) {
      chargeText = expQ[1];
      rest = rest.slice(0, expQ.index);
    } else if (/[A-Za-z)\]](\d*[+-])$/.test(rest)) {
      const bareQ = /(\d*[+-])$/.exec(rest);
      chargeText = bareQ[1];
      rest = rest.slice(0, bareQ.index);
    }
    if (/^[A-Z][a-z]?–[A-Z][a-z]?$/.test(rest) || /^\d+\s+elements$/.test(rest)) {
      wrap.append(document.createTextNode(rest));
    } else {
      const re = /([A-Za-z()[\]–]+)|(\d+)/g;
      let m;
      while ((m = re.exec(rest)) !== null) {
        if (m[1]) wrap.append(document.createTextNode(m[1]));
        else if (m[2]) wrap.append(node('sub', m[2]));
      }
    }
    if (chargeText) wrap.append(node('sup', chargeText.replace('-', '−')));
  });
  return wrap;
}
function renderMolecularInfo(entry) {
  const nAtoms = entry?.elements?.length ?? 0;
  const sep = node('span', undefined, 'formula-sep');
  sep.setAttribute('aria-hidden', 'true');
  byId('molecular-info').replaceChildren(
    renderChemFormulaNode(resolveChemFormula(entry)),
    sep,
    node('span', nAtoms.toLocaleString('en-US') + (nAtoms === 1 ? ' atom' : ' atoms'), 'atom-count'),
  );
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
const backboneModes = new Set(['tube','richardson','3d']);
const ribbonOnlyModes = new Set(['richardson','3d']);
const drawModes = new Set(['tube','richardson','3d','illustrative']);
const normalizeColorParam = c => ({so3lr:'auto',mobility:'rmsf'}[c] ?? c);
const initParams = new URLSearchParams(location.search);
const isEmbedMode = ['1', 'true'].includes(initParams.get('embed'));
if (isEmbedMode) {
  document.body.classList.add('embed-mode');
  const bar = byId('embed-bar');
  if (bar) bar.hidden = false;
}
let paperOverride = initParams.has('paper') ? !['0','false','dark'].includes(initParams.get('paper')) : null;
const rawInitStyle = initParams.get('style');
const initStyle = rawInitStyle && [...byId('mode').options].some(o => o.value === rawInitStyle) ? rawInitStyle : null;
let preferredBackboneStyle = backboneModes.has(initStyle) ? initStyle : 'richardson';
let preferredAtomStyle = initStyle && !ribbonOnlyModes.has(initStyle) ? initStyle : 'illustrative';
let startupExplicitStyle = initStyle;
let startupProtons = initParams.has('protons') ? ['1', 'true'].includes(initParams.get('protons')) : null;
const initColor = normalizeColorParam(initParams.get('color'));
if (initColor && [...byId('color-mode').options].some(o => o.value === initColor)) {
  byId('color-mode').value = initColor;
}
let currentResidues = 0, currentNucleotides = 0, currentNucleicBases = null, currentNucleicChains = 0, currentChains = 0, lastSecondaryCodes = null;
const hasCartoonStructure = () => currentResidues >= MIN_CARTOON_RESIDUES || currentNucleotides >= 3;
// '3d' defaults to black (#000000); all other looks sit on white paper (#ffffff).
const isPaperActive = () => paperOverride !== null ? paperOverride : byId('mode').value !== '3d';
const activeSsePalette = () => {
  const c = byId('color-mode').value;
  return c === 'auto' || c === 'so3lr' ? 'so3lr' : null;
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
    if(!settingAutoMeasure) measureIsAuto=false;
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
  // the heading (title, formula, display options, legends) and floating bottom dock lie over the canvas edges
  insets(){
    const c=byId('structure').getBoundingClientRect(), box=el=>el?el.getBoundingClientRect():{top:c.top,bottom:c.top,left:c.right,right:c.right,height:0};
    const leg=document.querySelector('.view-legends');
    const top=Math.max(0,
      box(byId('structure-title')).bottom-c.top,
      box(byId('molecular-info')).bottom-c.top,
      box(document.querySelector('.view-options')).bottom-c.top,
      leg && leg.offsetHeight>0 ? box(leg).bottom-c.top : 0);
    const bar=document.querySelector('.studio-bottom-bar');
    const cam=box(document.querySelector('.camera'));
    const hasDock=Boolean(document.querySelector('.studio-dock > *:not([hidden])'));
    const bottomEdge=bar && bar.offsetHeight>0 ? Math.max(0,c.bottom-box(bar).top) : Math.max(0,c.bottom-cam.top);
    return {top:top+6,bottom:bottomEdge+8,camWidth:hasDock?c.width:Math.max(0,c.right-cam.left)+8};
  }});
// Residues in each secondary-structure class (and active py2Dmol colour legend) of the frame shown.
let lastSecondaryLegendKey='';
function showSecondary(codes){
  if(codes)lastSecondaryCodes=codes;
  const hasProt=Boolean(lastSecondaryCodes && currentResidues>=MIN_CARTOON_RESIDUES);
  const hasNuc=Boolean(currentNucleicBases && currentNucleotides>=3);
  if(!hasProt && !hasNuc){byId('secondary').replaceChildren();return;}
  const counts={};
  if(hasProt)for(const code of lastSecondaryCodes){const k=cartoonClass(code);counts[k]=(counts[k]||0)+1;}
  const listed=hasProt?cartoonClasses.filter(k=>k==='H'||k==='G'||counts[k]>0):[];
  const nucListed=hasNuc?nucleicBaseOrder.filter(b=>(currentNucleicBases[b]||0)>0):[];
  const pal=activeSsePalette(), colorVal=byId('color-mode').value;
  const legendKey=[pal,colorVal,currentChains,currentNucleotides,molecule?.id,...listed.map(k=>k+':'+(counts[k]??0)),...nucListed.map(b=>b+':'+currentNucleicBases[b]),'C:'+(counts.C??0)].join('|');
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
  if(!pal && colorVal==='chain' && currentChains>1){
    const partNames=molecule?.parts?.length===currentChains?molecule.parts.map(p=>p.name):null;
    const prefix=!hasProt && hasNuc?'Strand ':'Chain ';
    for(let c=0;c<Math.min(currentChains,6);c++)add(swatch(chainColor(c)),partNames?.[c]??prefix+String.fromCharCode(65+c));
  }else if(!pal && colorVal==='rainbow')add(node('i',undefined,'rainbow-bar'),!hasProt && hasNuc?'5′ → 3′':'N → C');
  for(const k of listed)add(pal&&swatch(cartoonColor(k,'so3lr')),secondaryClasses[k].name,counts[k]??0);
  for(const b of nucListed)add(pal&&swatch(nucleicBaseColors[b].color),nucleicBaseColors[b].short,currentNucleicBases[b]);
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
  const onPaper=isPaperActive(), vf=document.querySelector('.viewfield');
  vf.classList.toggle('dark',!onPaper);
  scene.setPaper(onPaper);
  for(const span of byId('elements').children){
    if(span.dataset.symbol)span.querySelector('i').style.background=tint(span.dataset.symbol);
  }
}
const PHYSICS_COLOR_MODES = new Set(['charge', 'hirshfeld', 'force']);
const CUSTOM_LENS_MODES = new Set(['deltaq', 'fukui']);
let customLensState = null;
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
function resolveActivePhysics(frameIdx = activeFrameIndex()) {
  if (!molecule) return null;
  const r = shown?.result;
  const coords = r?.frames?.[frameIdx] ?? molecule.coordinates;
  if (!coords?.length) return null;
  const cell = r?.cells?.[frameIdx] ?? r?.cell ?? molecule.cell ?? null;
  const { model, charge, multiplicity } = snapshotProbeParams(molecule, shown);
  const rCfg = shown?.config;
  const rCharge = rCfg?.charge ?? molecule.charge ?? 0;
  const rMult = molecule.cell ? 1 : (rCfg?.multiplicity ?? molecule.multiplicity ?? defaultMultiplicity(molecule.elements, rCharge));
  const resMatches = Boolean(r) && (!rCfg?.model || rCfg.model === model) && rCharge === charge && rMult === multiplicity;
  const resCharges = resMatches ? (r?.partial_charges?.[frameIdx] ?? null) : null;
  const resHirshfeld = resMatches ? (r?.hirshfeld_ratios?.[frameIdx] ?? null) : null;
  const resForces = resMatches ? (frameForces(r, frameIdx) ?? null) : null;
  const resDipole = resMatches ? (r?.dipoles_debye?.[frameIdx] ?? null) : null;
  const eKey = entryKeyFor(molecule, shown);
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
  if (!molecule || !phys || activeRunHandler || activeJob || working) return false;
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
  const useShown = Boolean(shown);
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
function setCustomLens(mode, values, opts = {}) {
  if (!molecule || !Array.isArray(values) || values.length !== molecule.elements.length) return;
  let computedMax = 0;
  for (const v of values) if (Number.isFinite(v)) computedMax = Math.max(computedMax, Math.abs(v));
  const maxAbs = Number.isFinite(opts.maxAbs) && opts.maxAbs > 0 ? opts.maxAbs : Math.max(0.02, computedMax);
  customLensState = {
    mode,
    values: values.slice(),
    maxAbs,
    diverging: opts.diverging !== false,
    title: opts.title ?? (mode === 'deltaq' ? 'Δq' : 'Δf'),
    unit: opts.unit ?? 'e',
    negLabel: opts.negLabel ?? null,
    posLabel: opts.posLabel ?? null,
  };
  const picker = byId('color-mode');
  for (const opt of picker.options) {
    if (opt.value === mode) { opt.hidden = false; opt.disabled = false; }
  }
  picker.value = mode;
  scene.setCustomScalar(sliceVisible(values), { maxAbs, diverging: customLensState.diverging }, false);
  showStyle();
}
function clearCustomLens() {
  customLensState = null;
  scene.setCustomScalar(null, {}, false);
  const picker = byId('color-mode');
  for (const opt of picker.options) {
    if (CUSTOM_LENS_MODES.has(opt.value)) opt.hidden = true;
  }
  if (CUSTOM_LENS_MODES.has(picker.value)) {
    picker.value = 'auto';
    showStyle();
  }
}
function renderColorLegend(phys = resolveActivePhysics()) {
  const legend = byId('color-legend');
  const color = byId('color-mode').value;
  if (CUSTOM_LENS_MODES.has(color) && customLensState?.mode === color) {
    const cs = customLensState;
    legend.hidden = false;
    legend.classList.remove('loading', 'error');
    const bar = node('i', undefined, 'color-legend-bar' + (cs.diverging ? ' diverging' : ''));
    bar.style.background = rampCss(cs.diverging ? (color === 'deltaq' ? DELTA_Q_STOPS : FUKUI_STOPS) : FORCE_STOPS);
    const loTxt = cs.diverging ? '−' + cs.maxAbs.toFixed(3) + (cs.negLabel ? ' (' + cs.negLabel + ')' : '') : '0';
    const hiTxt = (cs.diverging ? '+' : '') + cs.maxAbs.toFixed(3) + (cs.unit ? ' ' + cs.unit : '') + (cs.posLabel ? ' (' + cs.posLabel + ')' : '');
    legend.replaceChildren(
      node('span', cs.title, 'color-legend-title'),
      node('span', loTxt),
      bar,
      node('span', hiTxt),
    );
    return;
  }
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
  const hidesElements = PHYSICS_COLOR_MODES.has(picker.value) || CUSTOM_LENS_MODES.has(picker.value) || picker.value === 'rmsf';
  const key = [...byId('elements').children];
  if (hidesElements) byId('elements').hidden = true;
  else byId('elements').hidden = key.every(span => span.style.display === 'none');
  syncDisplayBadge();
}
function showStyle(){
  const style=byId('mode').value, color=byId('color-mode').value;
  syncBackdrop();
  scene.setColorMode(color);
  scene.style(style);
  const isBackbone=backboneModes.has(style) && hasCartoonStructure();
  const hidesElements=PHYSICS_COLOR_MODES.has(color) || CUSTOM_LENS_MODES.has(color) || color==='rmsf';
  byId('secondary').hidden=!isBackbone;
  if(isBackbone)showSecondary();
  // Backbone styles draw no protein atoms: their element key lists only the other atoms' elements.
  const key=[...byId('elements').children];
  for(const span of key)span.style.display=isBackbone&&!otherElements?.has(span.dataset.symbol)?'none':'';
  byId('elements').hidden=hidesElements || key.every(span=>span.style.display==='none');
  const hasVisibleH = key.some(span => span.dataset.symbol === 'H' && span.style.display !== 'none');
  byId('h-toggle-control').hidden = !hasVisibleH;
  renderColorLegend();
  syncDisplayBadge();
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
  onGhostToggle(enabled){
    showGhostPose0=Boolean(enabled);
    syncGhostOverlay(+byId('scrub').value);
  },
  onSelectTautomer(item){
    if(!item?.elements?.length || !item?.coordinates?.length)return;
    const savedShown=shown;
    molecule={
      ...item.structure,
      id: item.structure?.id || 'tautomer-item',
      name: item.label || item.smiles || 'Tautomer',
      elements: item.elements,
      coordinates: item.coordinates,
      charge: item.charge ?? 0,
      multiplicity: item.multiplicity ?? 1,
    };
    byId('structure-title').textContent=molecule.name;
    renderMolecularInfo(molecule);
    displayStructure(molecule,false);
    scene.setPhysics({
      charges: item.partial_charges ?? null,
      hirshfeld: item.hirshfeld_ratios ?? null,
      forces: item.forces ?? null,
      scale: shownPhysicsScale,
    }, true);
    shown=savedShown;
  },
  onFindTs(ev){labTools.launchFromBondEvent(ev);},
  onCvRemoved(){syncAnalysisDisclosure();},
});

function syncGhostOverlay(frameIdx){
  const conf=shown?.result?.conformers;
  if(!conf?.poseStrain || !showGhostPose0 || frameIdx===conf.pose0FrameIndex){
    if(!liveLabPinnedCoords)scene.setGhostPositions(null);
    return;
  }
  const item=conf.items?.[frameIdx];
  if(item?.ghost_pose0){
    const rmsd=Number.isFinite(item.rmsd_to_ref)?item.rmsd_to_ref.toFixed(2):'0.00';
    scene.setGhostPositions(item.ghost_pose0, `Ghost: Pose 0 (RMSD ${rmsd} Å)`);
  }else if(!liveLabPinnedCoords){
    scene.setGhostPositions(null);
  }
}

const labTools = createLabTools({
  byId,
  getMolecule:()=>molecule,
  getShown:()=>shown,
  getSettings:()=>settings(),
  getScene:()=>scene,
  getWorker:()=>getBrowserWorker(),
  getBrowserForces:()=>browserForces,
  isWorking:()=>working,
  loadMolecule,
  selectExampleById:async (id, opts = {})=>{
    const item=allCatalogItems.find(e=>e.id===id)||exampleItems.find(e=>e.id===id);
    if(!item)return false;
    await selectExample(item,{replay:false,scroll:false,preserveWorkflow:Boolean(opts.preserveWorkflow)});
    return true;
  },
  selectMethod:(m)=>{
    const sel=byId('method');
    if(sel && [...sel.options].some(o=>o.value===m)){
      sel.value=m;
      configureMethod();
      updateAction();
    }
  },
  onWorkflowBusy:(active, opts = {})=>{
    if(active){
      lock(true);
      const { cancel } = runButtons(false);
      byId('action').textContent = opts.label || 'Running workflow…';
      byId('engine-note').textContent = opts.label || 'Running workflow…';
      cancelBrowserRun = () => {
        cancel.disabled = true;
        cancel.textContent = 'Stopping…';
        opts.cancel?.();
      };
    }else{
      byId('cancel-job').hidden = true;
      cancelBrowserRun = null;
      lock(false);
    }
  },
  onSidebarChange:()=>updateAction(),
  onPanelChange:(open)=>{
    if(open && analysisExpanded)syncAnalysisDisclosure({ expand: false });
    if(open && isDesignPanelOpen())setDesignPanelOpen(false);
    syncWorkflowDockToggle();
  },
  onSwitchToRun:()=>setSidebarCollapsed(false),
  setCustomLens,
  clearCustomLens,
  flash,
  download,
  parseXYZ:async (txt,name)=>(await loadChemistry()).parseXYZ(txt,name),
  parseTrajectoryXYZ:async (txt,opts)=>(await loadChemistry()).parseTrajectoryXYZ(txt,opts),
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

// ---- Studio Shell Controls (Sidebar Drawer, Display Popover, Floating Analysis & Workflow Drawers) ----
let analysisExpanded = false;
let analysisIsSnapshot = false;
let activeAnalysisTab = null;

function isDesignPanelOpen() {
  const prep = byId('design-audit-panel');
  return Boolean(prep && !prep.hidden);
}
function setDesignPanelOpen(open) {
  const prep = byId('design-audit-panel');
  const btn = byId('banner-reopen-audit');
  if (!prep) return;
  const wasOpen = !prep.hidden;
  const focusInside = wasOpen && prep.contains(document.activeElement);
  const want = Boolean(open && activeDesignAudit);
  if (want) {
    if (analysisExpanded) syncAnalysisDisclosure({ expand: false });
    if (labTools.isPanelOpen()) labTools.closePanel();
    renderDesignAuditReport(activeDesignAudit);
  }
  prep.hidden = !want;
  if (btn) btn.setAttribute('aria-expanded', String(want));
  syncInspectorSlot();
  scene.refreshInsets();
  if (want && !wasOpen) {
    if (window.innerWidth <= 820) prep.scrollIntoView({ block: 'nearest', behavior: scrollBehavior() });
    else prep.scrollTop = 0;
  } else if (!want && focusInside && btn && !btn.closest('[hidden]')) {
    btn.focus({ preventScroll: true });
  }
}
function syncInspectorSlot() {
  const result = byId('result');
  const lab = byId('lab-panel');
  const resultOpen = Boolean(result && !result.hidden && !result.classList.contains('drawer-closed'));
  const labOpen = Boolean(lab && !lab.hidden && lab.childElementCount > 0);
  const prepOpen = isDesignPanelOpen();
  document.body.classList.toggle('inspector-open', resultOpen || labOpen || prepOpen);
}
function setSidebarCollapsed(collapsed) {
  document.body.classList.toggle('sidebar-collapsed', collapsed);
  const btn = byId('toggle-sidebar');
  if (btn) {
    btn.setAttribute('aria-expanded', String(!collapsed));
    btn.title = collapsed ? 'Show Run panel' : 'Hide Run panel';
  }
}
byId('toggle-sidebar')?.addEventListener('click', () => {
  setSidebarCollapsed(!document.body.classList.contains('sidebar-collapsed'));
});
byId('close-sidebar')?.addEventListener('click', () => setSidebarCollapsed(true));
byId('result-to-run')?.addEventListener('click', () => {
  syncAnalysisDisclosure({ expand: false });
  setSidebarCollapsed(false);
});
byId('prep-to-run')?.addEventListener('click', () => {
  setDesignPanelOpen(false);
  setSidebarCollapsed(false);
});
byId('prep-close')?.addEventListener('click', () => {
  setDesignPanelOpen(false);
});

function setDisplayMenuOpen(open) {
  const btn = byId('display-menu-btn'), pop = byId('display-popover');
  if (!btn || !pop) return;
  pop.hidden = !open;
  btn.setAttribute('aria-expanded', String(open));
}
function syncDisplayBadge() {
  const dot = byId('display-badge');
  if (!dot) return;
  const active =
    (!byId('hbond-control')?.hidden && byId('hbond-toggle')?.checked) ||
    (!byId('proton-control')?.hidden && byId('proton-toggle')?.checked) ||
    (!byId('forces-control')?.hidden && byId('forces-toggle')?.checked) ||
    (!byId('dipole-control')?.hidden && byId('dipole-toggle')?.checked) ||
    (!byId('h-toggle-control')?.hidden && !byId('h-toggle')?.checked) ||
    (!byId('water-control')?.hidden && !byId('water-toggle')?.checked);
  dot.hidden = !active;
}
byId('display-menu-btn')?.addEventListener('click', (e) => {
  e.stopPropagation();
  const pop = byId('display-popover');
  setDisplayMenuOpen(Boolean(pop?.hidden));
});
document.addEventListener('pointerdown', (e) => {
  const pop = byId('display-popover');
  if (!pop || pop.hidden) return;
  if (!e.target?.closest?.('.display-menu-wrap')) setDisplayMenuOpen(false);
});

function classifyAnalysisCard(card) {
  if (card.classList.contains('pa-population')) return { id: 'ss', label: 'Secondary' };
  if (card.classList.contains('pa-rama-card')) return { id: 'rama', label: 'Ramachandran' };
  if (card.classList.contains('pa-protons')) return { id: 'protons', label: 'Protons' };
  if (card.classList.contains('pa-bond-events')) return { id: 'bonds', label: 'Bond events' };
  if (card.classList.contains('pa-pes')) return { id: 'pes', label: 'PES' };
  if (card.classList.contains('pa-conf')) return { id: 'conf', label: 'Conformers' };
  if (card.classList.contains('pa-cv-card')) return { id: 'cv', label: 'Tracked CVs' };
  if (card.classList.contains('pa-decomp') || card.classList.contains('pa-frag')) return { id: 'physics', label: 'Physics' };
  if (card.classList.contains('pa-water-rdf') || card.classList.contains('pa-water-msd')) return { id: 'rdf', label: 'g(r) & MSD' };
  const h3 = card.querySelector('h3')?.textContent?.trim() || '';
  if (/RMSF|flexibility/i.test(h3)) return { id: 'rmsf', label: 'RMSF' };
  if (/Hydrogen bond|H-bond/i.test(h3)) return { id: 'hbonds', label: 'H-bonds' };
  if (/\b(RDF|MSD)\b|Radial distribution|g\(r\)|Mean-squared|Diffusion|Tetrahedral|Coordination/i.test(h3)) return { id: 'rdf', label: 'g(r) & MSD' };
  return { id: 'series', label: 'Time series' };
}

function applyAnalysisTab(tabId) {
  const root = byId('trajectory-analysis');
  const tabsEl = byId('analysis-tabs');
  if (!root) return;
  activeAnalysisTab = tabId;
  if (tabsEl) {
    for (const btn of tabsEl.querySelectorAll('.analysis-tab')) {
      btn.setAttribute('aria-selected', String(btn.dataset.tab === tabId));
    }
  }
  const showAll = !tabId || tabId === 'all';
  let firstShown = false;
  for (const card of root.querySelectorAll('.pa-group')) {
    const hide = !showAll && card.dataset.paTab !== tabId;
    card.classList.toggle('pa-tab-hidden', hide);
    card.classList.toggle('pa-first-visible', !hide && !firstShown);
    if (!hide) firstShown = true;
  }
  for (const wrap of root.querySelectorAll('.pa-plots, .pa-cv-section')) {
    const anyVisible = Array.from(wrap.querySelectorAll('.pa-group')).some(c => !c.classList.contains('pa-tab-hidden'));
    wrap.classList.toggle('pa-tab-hidden', !anyVisible);
  }
  for (const lbl of root.querySelectorAll('.pa-section-label')) {
    lbl.classList.toggle('pa-tab-hidden', !showAll && tabId !== 'series');
  }
  if (shown) analysis.frame(activeFrameIndex());
}

function rebuildAnalysisTabs({ preferTab = null } = {}) {
  const root = byId('trajectory-analysis');
  const tabsEl = byId('analysis-tabs');
  if (!root || root.hidden || !tabsEl) return { tabCount: 0, cardCount: 0, labels: [] };
  const cards = Array.from(root.querySelectorAll('.pa-group'));
  if (!cards.length) {
    tabsEl.hidden = true;
    tabsEl.replaceChildren();
    return { tabCount: 0, cardCount: 0, labels: [] };
  }
  const bucketMap = new Map();
  for (const card of cards) {
    const { id, label } = classifyAnalysisCard(card);
    card.dataset.paTab = id;
    if (!bucketMap.has(id)) bucketMap.set(id, { id, label, count: 0 });
    bucketMap.get(id).count++;
  }
  const buckets = Array.from(bucketMap.values());
  if (buckets.length <= 1) {
    tabsEl.hidden = true;
    tabsEl.replaceChildren();
    applyAnalysisTab('all');
    return { tabCount: buckets.length, cardCount: cards.length, labels: buckets.map(b => b.label) };
  }
  const chosen = (preferTab && bucketMap.has(preferTab)) ? preferTab
    : (activeAnalysisTab && (activeAnalysisTab === 'all' || bucketMap.has(activeAnalysisTab))) ? activeAnalysisTab
    : buckets[0].id;
  const allTabs = [...buckets, { id: 'all', label: 'All', count: cards.length }];
  tabsEl.replaceChildren(...allTabs.map((t) => {
    const btn = node('button', t.label, 'analysis-tab');
    btn.type = 'button';
    btn.role = 'tab';
    btn.dataset.tab = t.id;
    btn.setAttribute('aria-selected', String(t.id === chosen));
    btn.onclick = () => applyAnalysisTab(t.id);
    return btn;
  }));
  tabsEl.hidden = false;
  applyAnalysisTab(chosen);
  return { tabCount: buckets.length, cardCount: cards.length, labels: buckets.map(b => b.label) };
}

function maxForceNorm(forces) {
  if (!Array.isArray(forces) || !forces.length) return null;
  let max = -1;
  for (const v of forces) {
    if (!Array.isArray(v) || v.length < 3) continue;
    const n = Math.hypot(v[0], v[1], v[2]);
    if (Number.isFinite(n) && n > max) max = n;
  }
  return max >= 0 ? max : null;
}

function summarizeResultForSidebar(entry) {
  if (!entry?.result) return { text: '', title: '', tone: '' };
  const r = entry.result;
  const c = entry.config ?? {};
  const recorded = Boolean(entry.structure?.recording && r.recording?.production_duration_fs);
  const stopped = String(entry.provenance || '').startsWith('Stopped calculation');
  const imported = entry.provenance === 'Imported coordinates';
  const nFrames = r.frames?.length ?? 0;
  const framesLabel = `${nFrames} ${nFrames === 1 ? 'frame' : 'frames'}`;
  if (recorded) {
    const dur = formatTime(r.recording.production_duration_fs);
    return { text: `${dur} recording`, title: `Saved ${dur} trajectory`, tone: '' };
  }
  if (r.conformers?.items?.length) {
    const cf = r.conformers;
    if (cf.poseStrain && Number.isFinite(cf.poseStrain.deltaE_global_kcal)) {
      const dE = Math.max(0, cf.poseStrain.deltaE_global_kcal).toFixed(2);
      return { text: `Strain +${dE} kcal/mol`, title: `Pose-strain audit · ΔE_global +${dE} kcal/mol (${cf.uniqueCount} conformers)`, tone: '' };
    }
    if (cf.mode === 'tautomer') {
      return { text: `${cf.uniqueCount} isomers`, title: `Tautomer / isomer comparison (${cf.uniqueCount} isomers)`, tone: '' };
    }
    return { text: `${cf.uniqueCount} conformers`, title: `Boltzmann conformer ensemble (${cf.uniqueCount} unique)`, tone: '' };
  }
  if (r.scan && Number.isFinite(r.scan.barrier_kcal_mol)) {
    const b = r.scan.barrier_kcal_mol.toFixed(2);
    return { text: `ΔE‡ ${b} kcal/mol`, title: `${r.scan.relaxed ? 'Relaxed' : 'Rigid'} ${r.scan.label} scan · ΔE‡ ${b} kcal/mol`, tone: '' };
  }
  if (c.task === 'energy' && Number.isFinite(r.energy)) {
    const eShort = `${r.energy.toFixed(3)} eV`;
    const fmax = maxForceNorm(r.forces);
    const title = Number.isFinite(fmax)
      ? `Potential energy ${r.energy.toFixed(5)} eV · fmax ${fmax.toFixed(4)} eV/Å`
      : `Potential energy ${r.energy.toFixed(5)} eV`;
    return { text: eShort, title, tone: '' };
  }
  if (c.task === 'relax') {
    const fmax = maxForceNorm(r.forces);
    const fStr = Number.isFinite(fmax) ? `${fmax < 0.1 ? fmax.toFixed(3) : fmax.toFixed(2)} eV/Å` : '';
    const isPreMd = Boolean(entry._mdPartner);
    const status = stopped ? 'Stopped' : r.converged === true ? 'Converged' : isPreMd ? 'Pre-MD opt' : r.converged === false ? 'Step limit' : 'Optimized';
    const steps = r.frame_steps?.at(-1) ?? Math.max(0, nFrames - 1);
    const stepsLabel = `${steps} ${steps === 1 ? 'step' : 'steps'}`;
    const text = fStr ? `${status} · ${fStr}` : (steps > 0 ? `${status} · ${stepsLabel}` : status);
    const title = [status, steps > 0 ? stepsLabel : '', Number.isFinite(fmax) ? `fmax ${fmax.toFixed(4)} eV/Å` : ''].filter(Boolean).join(' · ');
    return { text, title, tone: (!stopped && r.converged === true) ? 'ok' : '' };
  }
  if (c.task === 'md') {
    const durFs = r.times_fs?.length > 1 ? (r.times_fs.at(-1) - r.times_fs[0]) : null;
    const hasDur = Number.isFinite(durFs) && durFs >= 0;
    const dur = hasDur ? formatTime(durFs) : framesLabel;
    const temp = r.temperatures?.at(-1);
    const tempStr = Number.isFinite(temp) ? `${Math.round(temp)} K` : '';
    const text = stopped ? `Stopped · ${dur}` : (tempStr ? `${dur} · ${tempStr}` : (hasDur ? `${dur} MD` : dur));
    const nptDensity = r.analysis?.water?.density?.is_npt ? r.analysis.water.density
      : (r.analysis?.general_periodic?.density?.is_npt ? r.analysis.general_periodic.density : null);
    const densityStr = Number.isFinite(nptDensity?.mean_g_cm3) ? `${nptDensity.mean_g_cm3.toFixed(3)} g/cm³` : '';
    const lead = imported ? 'Imported MD' : (stopped ? 'Stopped MD' : 'MD complete');
    const title = [lead, dur, tempStr, densityStr].filter(Boolean).join(' · ');
    return { text, title, tone: '' };
  }
  return { text: framesLabel, title: `${entry.provenance || 'Trajectory'} · ${framesLabel}`, tone: '' };
}

function syncAnalysisDisclosure({ expand = null, snapshot = null, preferTab = null } = {}) {
  const panel = byId('trajectory-analysis');
  const toggle = byId('analysis-toggle');
  const result = byId('result');
  const measurements = byId('measurements');
  const runBar = byId('run-result-bar');
  const wasExpanded = analysisExpanded;
  const focusInsideResult = Boolean(result && !result.classList.contains('drawer-closed') && result.contains(document.activeElement));
  const focusInsideSettings = Boolean(document.querySelector('.settings')?.contains(document.activeElement));
  const hasCards = Boolean(panel && !panel.hidden && panel.querySelector('.pa-group'));
  const hasMetrics = Boolean(measurements && !measurements.hidden && measurements.childElementCount > 0);
  const hasAnything = Boolean(result && !result.hidden) && (hasCards || hasMetrics);
  if (typeof snapshot === 'boolean') analysisIsSnapshot = snapshot;
  if (typeof expand === 'boolean') analysisExpanded = expand;
  const tabInfo = hasCards ? rebuildAnalysisTabs({ preferTab }) : { tabCount: 0, cardCount: 0, labels: [] };
  if (!hasCards) {
    const tabsEl = byId('analysis-tabs');
    if (tabsEl) { tabsEl.hidden = true; tabsEl.replaceChildren(); }
  }
  if (!hasAnything) {
    analysisExpanded = false;
    activeAnalysisTab = null;
    toggle.hidden = true;
    if (runBar) runBar.hidden = true;
    result.classList.add('drawer-closed');
    syncInspectorSlot();
    scene.refreshInsets();
    return;
  }
  if (analysisExpanded && labTools.isPanelOpen()) {
    labTools.closePanel();
  }
  if (analysisExpanded && isDesignPanelOpen()) {
    setDesignPanelOpen(false);
  }
  toggle.hidden = false;
  result.classList.toggle('drawer-closed', !analysisExpanded);
  toggle.setAttribute('aria-expanded', String(analysisExpanded));
  const titleLabel = analysisIsSnapshot ? 'Snapshot' : (hasCards ? 'Analysis' : 'Results');
  byId('analysis-toggle-title').textContent = titleLabel;
  const badgeText = tabInfo.tabCount > 1
    ? String(tabInfo.tabCount)
    : (analysisIsSnapshot && hasCards ? 'g(r)' : (tabInfo.cardCount > 0 ? String(tabInfo.cardCount) : ''));
  const countEl = byId('analysis-toggle-count');
  if (countEl) {
    countEl.textContent = badgeText;
    countEl.hidden = !badgeText;
  }
  const summaryText = tabInfo.labels.join(' · ');
  byId('analysis-toggle-summary').textContent = summaryText;
  byId('analysis-toggle-verb').textContent = analysisExpanded ? 'Hide' : 'Show';
  toggle.title = summaryText ? `${analysisExpanded ? 'Hide' : 'Show'} analysis (${summaryText})` : 'Toggle calculation results';
  if (runBar) {
    const showRunBar = Boolean(shown && !analysisIsSnapshot);
    runBar.hidden = !showRunBar;
    if (showRunBar) {
      const info = summarizeResultForSidebar(shown);
      const sumEl = byId('run-result-summary');
      const lblEl = byId('run-analysis-label');
      const runCountEl = byId('run-analysis-count');
      const runBtn = byId('run-open-analysis');
      if (sumEl) {
        sumEl.textContent = info.text;
        sumEl.title = info.title || info.text;
        if (info.tone) sumEl.dataset.tone = info.tone;
        else delete sumEl.dataset.tone;
      }
      if (lblEl) lblEl.textContent = titleLabel;
      if (runCountEl) {
        runCountEl.textContent = badgeText;
        runCountEl.hidden = !badgeText;
      }
      if (runBtn) {
        runBtn.setAttribute('aria-expanded', String(analysisExpanded));
        const verb = analysisExpanded ? 'Hide' : 'Open';
        runBtn.title = summaryText ? `${verb} analysis (${summaryText})` : `${verb} calculation results`;
      }
    }
  }
  syncInspectorSlot();
  scene.refreshInsets();
  if (!wasExpanded && analysisExpanded) {
    if (window.innerWidth <= 820) result.scrollIntoView({ block: 'start', behavior: scrollBehavior() });
    else result.scrollTop = 0;
    if (focusInsideSettings && window.innerWidth > 820) {
      byId('close-result')?.focus({ preventScroll: true });
    }
  } else if (wasExpanded && !analysisExpanded && focusInsideResult && !document.body.classList.contains('inspector-open') && !working) {
    const runBtn = byId('run-open-analysis');
    const settingsVisible = !document.body.classList.contains('sidebar-collapsed') && Boolean(runBar && !runBar.hidden);
    if (settingsVisible && runBtn && !runBtn.disabled) {
      runBtn.focus({ preventScroll: true });
    } else if (!toggle.hidden && !toggle.disabled) {
      toggle.focus({ preventScroll: true });
    }
  }
}

function syncWorkflowDockToggle() {
  const lab = byId('lab-panel');
  const btn = byId('workflow-toggle');
  if (!lab || !btn) return;
  const hasContent = labTools.hasPanelContent();
  btn.hidden = !hasContent;
  if (hasContent) {
    const isOpen = labTools.isPanelOpen();
    btn.setAttribute('aria-expanded', String(isOpen));
    const h2 = lab.querySelector('.lab-panel-title h2')?.textContent?.trim();
    byId('workflow-toggle-title').textContent = h2 ? h2.split(' (')[0] : 'Workflow';
  }
  syncInspectorSlot();
  scene.refreshInsets();
}
byId('workflow-toggle')?.addEventListener('click', () => {
  labTools.togglePanel();
});

byId('analysis-toggle').onclick = () => {
  syncAnalysisDisclosure({ expand: !analysisExpanded });
};
byId('run-open-analysis')?.addEventListener('click', () => {
  syncAnalysisDisclosure({ expand: !analysisExpanded });
});
byId('close-result')?.addEventListener('click', () => {
  syncAnalysisDisclosure({ expand: false });
});

function trackMeasuredCv() {
  if(!shown || !molecule || !(currentMeasure?.atoms?.length>=2) || !(shown.result?.frames?.length>1))return;
  const atoms=[...currentMeasure.atoms];
  const label=atoms.map(i=>molecule.elements[i]+(i+1)).join('–');
  const values=computeCvSeries(shown.result.frames, shown.result.cells, molecule.cell, atoms);
  const cv={id:currentMeasure.kind+':'+atoms.join('-'), atoms, label, kind:currentMeasure.kind, unit:currentMeasure.unit, values};
  const card=analysis.addCvTrace(cv);
  if(card){
    byId('result').hidden=false;
    syncAnalysisDisclosure({ expand: true, snapshot: false, preferTab: 'cv' });
    card.scrollIntoView({ block: 'nearest', behavior: scrollBehavior() });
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
let browserWorker=null, browserRunId=0, analyzeReqId=0, fragmentReqId=0, relaxHReqId=0, relaxDesignReqId=0, activeRunHandler=null, activeBenchHandler=null, warmed=null;   // warmed: warmUp's, of this worker
let gpuAdapterInfo=null, gpuHasF16=false, gpuHasSubgroups=false;
const probeListeners=new Set();
const analyzeWaiters=new Map();
const fragmentWaiters=new Map();
const relaxHWaiters=new Map();
const relaxDesignWaiters=new Map();
const snapshotProbeWaiters=new Map();
function failAnalyzeWaiters(reason) {
  for (const { reject } of analyzeWaiters.values()) reject(Error(reason));
  analyzeWaiters.clear();
  for (const { reject } of fragmentWaiters.values()) reject(Error(reason));
  fragmentWaiters.clear();
  for (const { reject } of relaxHWaiters.values()) reject(Error(reason));
  relaxHWaiters.clear();
  for (const { reject } of relaxDesignWaiters.values()) reject(Error(reason));
  relaxDesignWaiters.clear();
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
    if(data?.relaxHProgress){
      const waiter=relaxHWaiters.get(data.reqId);
      waiter?.onProgress?.(data);
      return;
    }
    if(data?.relaxHResult){
      const waiter=relaxHWaiters.get(data.reqId);
      if(waiter){
        relaxHWaiters.delete(data.reqId);
        if(data.error)waiter.reject(Error(data.error));
        else waiter.resolve(data.relaxH);
      }
      return;
    }
    if(data?.relaxDesignProgress){
      const waiter=relaxDesignWaiters.get(data.reqId);
      waiter?.onProgress?.(data);
      return;
    }
    if(data?.relaxDesignResult){
      const waiter=relaxDesignWaiters.get(data.reqId);
      if(waiter){
        relaxDesignWaiters.delete(data.reqId);
        if(data.error)waiter.reject(Error(data.error));
        else waiter.resolve(data.relaxDesign);
      }
      return;
    }
    if(data?.benchmarkProgress || data?.benchmarkFrame || data?.benchmarkResult){
      activeBenchHandler?.onMessage(data);
      return;
    }
    if(labTools.handleWorkerMessage(data))return;
    activeRunHandler?.onMessage(data);
  };
  w.onerror=event=>{
    const h=activeRunHandler;
    const bh=activeBenchHandler;
    if(browserWorker===w)browserWorker=null;
    w.terminate();
    if(gpuUsable===null)gpuProbe=null;
    for(const fn of probeListeners)fn({gpu:false,transient:true});
    failAnalyzeWaiters('Analysis worker stopped.');
    labTools.onWorkerCrash('Simulation worker stopped.');
    bh?.onError(event);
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
    else {
      gpuUsable=data?.gpu===true;
      if(data?.adapterInfo)gpuAdapterInfo=data.adapterInfo;
      if(typeof data?.f16==='boolean')gpuHasF16=data.f16;
      if(typeof data?.subgroups==='boolean')gpuHasSubgroups=data.subgroups;
    }
    if(!working)configureMethod();
    updateAction();
    syncPhysicsControls();
    describeAtom();
  });
}
// Loading a model and compiling the GPU programs for a system of this size takes a second or more: the
// worker starts on it when the run panel is first used, not on landing.
const isLabWorkflow = m => m === 'ts' || m === 'reactivity' || m === 'mof';
function warmUp() {
  if(browserForces!=='webgpu' || working || !molecule || !(canCalculate(molecule)||runParts(molecule)))return;
  const target=runParts(molecule)?.[0].item??molecule;
  if(usesLocalService(target))return;
  const {model,task,ensemble}=settings(), {elements,cell}=target;
  if(task==='conformers' || isLabWorkflow(task))return;
  const key=[model,task,ensemble,elements?.length,cell].join();
  const worker=getBrowserWorker();
  if(key===warmed)return;
  warmed=key;
  worker.postMessage({warmup:{model,task,elements,cell,barostat:ensemble==='npt'}});
}
for(const type of ['pointerenter','focusin','change'])byId('setup').addEventListener(type,warmUp);
// Whether the local Python service handles this structure and task (2-256 atoms, isolated or neutral periodic non-MD).
function usesLocalService(structure, task = byId('method').value) {
  if(task === 'conformers' || isLabWorkflow(task)) return false;
  return Boolean(engine && withinLimits(structure) && !(isPeriodic(structure) && task === 'md'));
}
function onGPU(structure, task = byId('method').value) {
  if(task === 'conformers' || isLabWorkflow(task)) return false;
  const atoms=atomCount(structure);
  if(usesLocalService(structure, task))return false;
  if(isPeriodic(structure) && (structure.charge??0)!==0)return false;
  return structure.calculation_allowed!==false && atoms>=2 && atoms<=atomLimits.gpu
    && (isPeriodic(structure) || atoms>atomLimits.browser) && gpuUsable===true;
}
function isActiveAuditStructure(structure) {
  return Boolean(
    activeDesignAudit && (
      structure === activeDesignAudit.structure
      || structure === activeDesignAudit.unsolvatedStructure
      || structure === activeDesignAudit.solvatedStructure
    )
  );
}
function conformerTargetFor(structure) {
  if(activeDesignAudit?.primaryLigand && isActiveAuditStructure(structure)) {
    return activeDesignAudit.primaryLigand.structure;
  }
  return structure;
}
function canRunConformers(structure) {
  const mode = byId('conf-mode')?.value || 'pose-strain';
  if(mode === 'tautomer') return true;
  if(mode === 'ensemble' && byId('conf-smiles')?.value.trim()) return true;
  const target = conformerTargetFor(structure);
  if(!target || isPeriodic(target) || target.calculation_allowed === false) return false;
  const atoms = atomCount(target);
  return atoms >= 2 && atoms <= atomLimits.browser;
}
function canCalculate(structure, task = byId('method').value) {
  if(task === 'conformers') return canRunConformers(structure);
  if(task === 'ts') return (byId('ts-preset')?.value || 'sn2') !== 'custom' || labTools.hasCustomTsReady();
  if(task === 'reactivity') return true;
  if(task === 'mof') return gpuUsable !== false;
  return usesLocalService(structure, task) || (!engine && withinLimits(structure)) || onGPU(structure, task);
}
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
  const methodVal=byId('method').value;
  const labWf=isLabWorkflow(methodVal);
  const confMode=byId('conf-mode')?.value || 'pose-strain';
  const confBySmiles=methodVal==='conformers' && (confMode==='tautomer' || (confMode==='ensemble' && Boolean(byId('conf-smiles')?.value.trim())));
  const confTargetsLigand=methodVal==='conformers' && !confBySmiles && Boolean(activeDesignAudit?.primaryLigand && isActiveAuditStructure(molecule));
  // separate peptides side by side (the opening page): check before largeNote()/probeGPU()
  // so landing on the 522-atom trio does not spawn and discard a WebGPU probe worker.
  const parts=(confBySmiles || labWf) ? null : runParts(molecule);
  document.querySelector('.settings')?.classList.toggle('parts-only', Boolean(parts));
  const setupTitle=byId('setup-title');
  if(setupTitle)setupTitle.textContent=parts?'Run a peptide':'Run a calculation';
  byId('part-actions').hidden=!parts;
  const hideQMult=Boolean(parts || molecule?.cell || confBySmiles || confTargetsLigand || labWf);
  byId('charge-field').hidden=hideQMult;
  byId('multiplicity-field').hidden=hideQMult;
  byId('charge').disabled=hideQMult;
  byId('multiplicity').disabled=hideQMult;
  syncAdvancedSummary();
  if(parts){
    action.hidden=action.disabled=true;
    byId('python').hidden=true;
    byId('local-guide').hidden=true;
    updateContinue();
    const verb=methodVal==='md'?'Run dynamics':methodVal==='energy'?'Calculate energy':methodVal==='conformers'?'Audit conformers':'Optimize';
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
  if(methodVal==='mof' && gpuUsable===null)probeGPU();
  const supported=canCalculate(molecule), needsService=!labWf && methodVal!=='conformers' && !engine && !!molecule.cell && gpuUsable===false;
  action.hidden=false;
  action.disabled=!supported;
  byId('run-input-note').hidden=!shown || !supported || methodVal==='conformers' || labWf;
  let label, icon='play';
  if(methodVal==='md') label='Run dynamics';
  else if(methodVal==='energy') label='Calculate energy';
  else if(methodVal==='relax') label='Optimize geometry';
  else if(methodVal==='conformers') label=confMode==='tautomer'?'Compare isomers':confMode==='ensemble'?'Search conformers':'Run pose-strain audit';
  else if(methodVal==='ts') label='Find transition state';
  else if(methodVal==='reactivity'){
    const rMode=byId('reactivity-mode')?.value || 'fukui';
    label=rMode==='mecp'?'Find spin crossing':'Map reactive sites';
    icon=rMode==='mecp'?'play':'spark';
  }else if(methodVal==='mof') label='Run gas capture';
  else label='Calculate';
  action.replaceChildren(glyph(icon),node('span',label));
  const localServiceActive=usesLocalService(molecule);
  const showDeviceRows=!labWf && methodVal!=='conformers' && Boolean(hostStatus?.devices?.some(d=>d.id==='gpu') && (!engine || localServiceActive));
  for(const row of document.querySelectorAll('.device-row'))row.hidden=!showDeviceRows;
  const scriptSupported=!labWf && methodVal!=='conformers' && molecule.calculation_allowed!==false && atomCount(molecule)>=2 && atomCount(molecule)<=atomLimits.gpu && (!isPeriodic(molecule) || (molecule.charge??0)===0);
  byId('python').hidden=!scriptSupported;
  byId('local-guide').hidden=!needsService;
  if(methodVal==='conformers'){
    byId('engine-note').textContent=!supported
      ?(isPeriodic(molecule)?'Choose an isolated molecule (≤ 256 atoms), or switch mode to Tautomers / enter SMILES.':'Conformer audit supports up to 256 atoms — open a design or enter SMILES.')
      :(gpuUsable===true?'Runs in browser on this device’s GPU.':'Runs in browser on this device.');
  }else if(methodVal==='ts'){
    byId('engine-note').textContent=!supported
      ?'Capture or upload both Reactant and Product first.'
      :(gpuUsable===true?'Runs in browser on this device’s GPU.':'Runs in browser on this device.');
  }else if(methodVal==='reactivity'){
    byId('engine-note').textContent=gpuUsable===true?'Runs in browser on this device’s GPU.':'Runs in browser on this device.';
  }else if(methodVal==='mof'){
    byId('engine-note').textContent=gpuUsable===false
      ?'Periodic MOF adsorption requires a WebGPU-enabled browser.'
      :(gpuUsable===null?'Checking this device’s GPU…':'Runs periodic Widom on this device’s GPU.');
  }else{
    action.hidden=false;
    action.disabled=!supported;
    const large=molecule.calculation_allowed!==false && (atomCount(molecule)>atomLimits.browser || (isPeriodic(molecule) && (!engine || methodVal==='md')));
    byId('engine-note').textContent=!supported?(isPeriodic(molecule) && (molecule.charge??0)!==0?'Periodic calculations require a neutral cell (charge 0).':large?largeNote(molecule):molecule.calculation_note||'Calculations support 2–256 atoms.')
      :usesLocalService(molecule)?'Runs on the local service.':onGPU(molecule)?'Runs on this device’s GPU.':'Runs on this device.';
  }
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
  setDesignPanelOpen(false);
  clearOutput();displayStructure(molecule);lock(true);
  scene.positions(drawn(molecule,r.coordinates,startCell).positions,null,focusIndices?null:startCell);
  try{
    byId('action').textContent='Calculating…';
    const result=await runInBrowser(runStruct,config,r.coordinates);
    if(!result){openResult(previous);flash('Run cancelled; the trajectory is as it was.');return;}
    const joined=await joinRuns(r,result,molecule);
    const nextEntry={result:joined,structure:molecule,config:{...c,steps,seed,seeds:[...used,seed]},provenance:(result.stopped?'Stopped calculation':'Browser calculation')+' · continued'};
    if(previous._preRelaxEntry){
      nextEntry._preRelaxEntry=previous._preRelaxEntry;
      if(!result.stopped)previous._preRelaxEntry._mdPartner=nextEntry;
    }
    // (stopped early, it may have thinned the earlier frames for nothing: those stay in the history)
    const i=journal.indexOf(previous);if(i>=0 && !result.stopped)journal.splice(i,1);
    addResult(nextEntry);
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

function canScanPes(structure) {
  if (!structure || isPeriodic(structure) || runParts(structure) || structure.calculation_allowed === false) return false;
  const atoms = atomCount(structure);
  return atoms >= 2 && (atoms <= atomLimits.browser || (atoms <= atomLimits.gpu && gpuUsable === true));
}
function defaultMeasureFor(entry) {
  if (!entry || !Array.isArray(entry.elements) || !Array.isArray(entry.coordinates)) return null;
  const n = entry.elements.length;
  if (n < 2 || n > 100 || entry.coordinates.length !== n) return null;
  if (isPeriodic(entry) || entry.recording || runParts(entry) || entry.calculation_allowed === false) return null;
  if (currentResidues >= MIN_CARTOON_RESIDUES || focusIndices) return null;
  if (Array.isArray(entry.default_measure) && entry.default_measure.length >= 2 && entry.default_measure.length <= 4) {
    const clean = entry.default_measure.filter(i => Number.isInteger(i) && i >= 0 && i < n);
    if (clean.length === entry.default_measure.length && new Set(clean).size === clean.length) return clean;
  }
  return null;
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
    const scannable=(!measureIsAuto || currentMeasure.atoms.length===4) && canScanPes(molecule);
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
  if(customLensState && CUSTOM_LENS_MODES.has(byId('color-mode').value)){
    const cv=customLensState.values?.[selectedAtom];
    if(Number.isFinite(cv))bits.push(customLensState.title+' = '+(cv<0?'−':cv>0?'+':'')+Math.abs(cv).toFixed(3)+(customLensState.unit?' '+customLensState.unit:''));
  }
  if(Number.isFinite(a0))bits.push('α/α⁰ = '+a0.toFixed(2));
  if(f)bits.push('|F| = '+Math.hypot(f[0],f[1],f[2]).toFixed(3)+' eV/Å');
  const text=bits.length?(sym+' '+(selectedAtom+1)+' · '+bits.join(' · ')):(elementName(sym)+' '+(selectedAtom+1));
  const sig='atom|'+selectedAtom+'|'+(molecule?.id||'')+'|'+working;
  if(lastAtomPickSig!==sig){
    lastAtomPickSig=sig;
    lastAtomPickText=text;
    popup.replaceChildren(node('span',text,'pick-text'),makePickDismiss());
    labTools.augmentAtomPick(popup,selectedAtom,molecule);
  }else if(text!==lastAtomPickText){
    lastAtomPickText=text;
    const span=popup.querySelector('.pick-text');
    if(span)span.textContent=text;
    else { popup.replaceChildren(node('span',text,'pick-text'),makePickDismiss()); labTools.augmentAtomPick(popup,selectedAtom,molecule); }
  }
}
function haltPlayback() {
  cancelAnimationFrame(playback); playback=0;
  playbackElectronicFallback=null;
  byId('atom-pick').removeAttribute('aria-live');
  playButton('play');
  syncEmbedBar();
}
function playButton(action) {
  const button=byId('animate');
  button.replaceChildren(glyph(action));
  button.title=action==='play'?'Play trajectory':'Pause trajectory';
  button.setAttribute('aria-label',button.title);
}
function setReplayButton(mode) {
  const btn = byId('replay-peptide');
  if (!btn) return;
  if (mode === 'restart') {
    btn.classList.add('is-icon');
    btn.title = 'Restart recording';
    btn.replaceChildren(glyph('undo'), node('span', 'Restart recording', 'sr-only'));
  } else if (mode === 'loading') {
    btn.classList.remove('is-icon');
    btn.title = 'Loading recording…';
    btn.textContent = 'Loading recording…';
  } else {
    btn.classList.remove('is-icon');
    btn.title = 'Open bundled 500 ps recording';
    btn.textContent = 'Open 500 ps recording';
  }
}
function syncAdvancedSummary() {
  const sum = byId('advanced-summary');
  if (!sum) return;
  const method = byId('method').value;
  const parts = [];
  if (method === 'md') {
    const dt = byId('md-dt').valueAsNumber;
    if (Number.isFinite(dt) && dt > 0) parts.push(`${dt} fs`);
    if (!byId('ensemble-field').hidden) {
      const ens = byId('md-ensemble').value;
      parts.push(ens === 'npt' ? `NPT ${byId('md-pressure').value || 1} bar` : 'NVT');
    }
  }
  if (!byId('charge-field').hidden) {
    const q = byId('charge').valueAsNumber;
    if (Number.isInteger(q)) parts.push(`q ${q > 0 ? '+' + q : q}`);
  }
  if (!byId('multiplicity-field').hidden) {
    const m = byId('multiplicity').valueAsNumber;
    if (Number.isInteger(m) && m > 1) parts.push(`2S+1 ${m}`);
  }
  sum.textContent = parts.join(' · ');
}
for (const seg of document.querySelectorAll('.task-seg')) {
  seg.onclick = () => {
    const sel = byId('method');
    if (seg.disabled || sel.value === seg.dataset.task) return;
    sel.value = seg.dataset.task;
    sel.dispatchEvent(new Event('change', { bubbles: true }));
  };
}
function clearOutput(syncControls = true) {
  haltPlayback();
  cancelPendingSnapshotProbe();
  shown=null; shownPhysicsScale=null; selectedAtom=null; currentMeasure=null; lastAtomPickText=''; lastAtomPickSig=''; sceneHasDipole=false; analysis.clear(); syncMobility(null); scene.setHighlightedHBond(null); if(!liveLabPinnedCoords)scene.setGhostPositions(null); scene.resetProtonTracker(); updateContinue();
  scene.setPhysics(null, false);
  byId('view-status').hidden=true;
  byId('run-input-note').hidden=true;
  setReplayButton('open');
  byId('dipole-control').hidden=true;byId('dipole-toggle').checked=false;
  byId('forces-control').hidden=true;byId('forces-toggle').checked=false;scene.setShowForces(false);
  if(syncControls)syncPhysicsControls();
  byId('atom-pick').hidden=true; byId('result').hidden=true; byId('measurements').replaceChildren(); byId('measurements').hidden=true; byId('viewport-player').hidden=true; byId('job-error').hidden=true;
  const optBtn=byId('opt-traj-toggle'); if(optBtn)optBtn.hidden=true;
  syncAnalysisDisclosure({ expand: false, snapshot: false });
}
const WORKFLOW_SHORT_LABELS = { conformers: 'Conformers', ts: 'Barrier', reactivity: 'Reactivity', mof: 'MOF' };
function configureMethod() {
  const periodic=!!molecule?.cell;
  byId('charge').readOnly=periodic;
  byId('multiplicity').readOnly=periodic;
  if(periodic)byId('multiplicity').value=1;
  const method=byId('method').value;
  for (const seg of document.querySelectorAll('.task-seg')) {
    const opt = byId('method').querySelector(`[value=${seg.dataset.task}]`);
    seg.disabled = Boolean(opt?.disabled);
    seg.setAttribute('aria-pressed', String(seg.dataset.task === method));
  }
  const moreWrap = document.querySelector('.task-more');
  const moreLabel = byId('task-more-label');
  if (moreWrap && moreLabel) {
    const isExtra = method in WORKFLOW_SHORT_LABELS;
    moreWrap.classList.toggle('is-active', isExtra);
    moreLabel.textContent = isExtra ? WORKFLOW_SHORT_LABELS[method] : 'More';
  }
  for (const group of document.querySelectorAll('#setup [data-method]')) {
    const enabled=group.dataset.method===method;
    group.hidden=!enabled;
    group.querySelectorAll('input,select,textarea').forEach(input=>input.disabled=!enabled);
  }
  if (method==='conformers') {
    const confMode=byId('conf-mode').value;
    const isTaut=confMode==='tautomer';
    const isEns=confMode==='ensemble';
    byId('conf-count-field').hidden=isTaut;
    byId('conf-count').disabled=isTaut;
    byId('conf-smiles-wrap').hidden=!isEns;
    byId('conf-smiles').disabled=!isEns;
    byId('conf-taut-wrap').hidden=!isTaut;
    byId('conf-tautomers').disabled=!isTaut;
    const targetNote=byId('conf-target-note');
    const smilesVal=isEns ? byId('conf-smiles').value.trim() : '';
    if (!isTaut && !smilesVal && activeDesignAudit?.primaryLigand && isActiveAuditStructure(molecule)) {
      const lig=activeDesignAudit.primaryLigand;
      const ligTitle=ligandDisplayLabel(lig, activeDesignAudit);
      targetNote.hidden=false;
      targetNote.textContent=`Audits bound ligand ${ligTitle} (${lig.atoms} atoms, Q = ${lig.charge > 0 ? '+' : ''}${lig.charge} e).`;
    } else {
      targetNote.hidden=true;
    }
  }
  const showEnsemble=method==='md' && periodic && browserForces==='webgpu' && gpuUsable!==false;
  const isNpt=showEnsemble && byId('md-ensemble').value==='npt';
  byId('ensemble-field').hidden=!showEnsemble;
  byId('pressure-field').hidden=!showEnsemble;
  byId('md-ensemble').disabled=!showEnsemble;
  byId('md-pressure').disabled=!isNpt;
  const steps=byId('md-steps').valueAsNumber, dt=byId('md-dt').valueAsNumber, duration=steps*dt;
  byId('duration').textContent=Number.isFinite(duration) && duration>0?formatTime(duration):'—';
  syncAdvancedSummary();
  labTools.syncSidebarState();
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
  const loaded=scene.load(elements,visiblePositions(entry,entry.coordinates,entry.cell),cell,{given:entry.view==='as-given'&&!focusIndices,solventRange:!focusIndices?(entry.solvation?.solventRange??null):null}),residues=loaded.residues;
  currentResidues=residues;
  currentNucleotides=loaded.nucleotides??0;
  currentNucleicBases=loaded.nucleicBases??null;
  currentNucleicChains=loaded.nucleicChains??0;
  currentChains=loaded.chains;lastSecondaryCodes=null;lastSecondaryLegendKey='';
  otherElements=loaded.otherElements;
  const hasCartoon=hasCartoonStructure();
  // Cartoons need >= 10 aa or >= 3 nt; Tube disables above LARGE_ATOM_LIMIT without a backbone (renderer auto-uses fast points).
  for(const option of mode.options)option.disabled=ribbonOnlyModes.has(option.value)?!hasCartoon:(option.value==='tube' && large && !hasCartoon);
  const colorPicker=byId('color-mode');
  for(const option of colorPicker.options){
    if(option.value==='rmsf')option.disabled=!(shown?.result?.analysis?.rmsf?.per_residue_flat?.length && residues===shown.result.analysis.rmsf.per_residue_flat.length);
  }
  if(colorPicker.selectedOptions[0]?.disabled)colorPicker.value='auto';
  if(startupExplicitStyle && [...mode.options].some(o=>o.value===startupExplicitStyle && !o.disabled)){
    mode.value=startupExplicitStyle;
  } else if(fresh){
    mode.value=hasCartoon?preferredBackboneStyle:preferredAtomStyle;
  }
  if(!mode.selectedOptions[0] || mode.selectedOptions[0].disabled)mode.value=hasCartoon?preferredBackboneStyle:preferredAtomStyle;
  if(!mode.selectedOptions[0] || mode.selectedOptions[0].disabled)mode.value='illustrative';
  const counts=[...new Set(elements)].sort();
  if(counts.length>16){
    const range=elementRangeLabel(elements);
    const pill=node('span');
    pill.title=counts.map(s=>`${s} (${elementName(s)})`).join(', ');
    pill.append(node('i',undefined,'cpk-bar'),range?`${range} (${counts.length} elements)`:`${counts.length} elements`);
    byId('elements').replaceChildren(pill);
  }else{
    byId('elements').replaceChildren(...counts.map(symbol=>{
      const element=node('span');
      element.title=elementName(symbol);element.dataset.symbol=symbol;
      element.append(swatch(tint(symbol)),symbol);return element;
    }));
  }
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
  const hasTrajProtons=Boolean(!focusIndices && shown?.result?.analysis?.protons?.tracks?.length);
  const canProtons=scene.hasProtonWater() && (Boolean(entry.default_protons) || startupProtons===true || hasTrajProtons || scene.hasProtonDefects());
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
const PAGE_REFERENCES = {
  'rfd4:h3pt11-tpo': {
    text: 'RFD4-Proteina (h3pt11_hit09) — Corley et al., bioRxiv (2026)',
    links: [
      { label: 'DOI', href: 'https://doi.org/10.64898/2026.11.12.766037' },
      { label: 'RFD4-Proteina', href: 'https://github.com/RosettaCommons/RFD4-Proteina' },
    ],
  },
  'rfd4:1bpi': {
    text: 'Parkin et al., Acta Cryst. D 52, 18 (1996) · First MD protein: McCammon, Gelin & Karplus, Nature 267, 585 (1977)',
    links: [
      { label: 'Acta Cryst. 1996', href: 'https://doi.org/10.1107/S0907444995008675' },
      { label: 'Nature 1977', href: 'https://doi.org/10.1038/267585a0' },
      { label: 'PDB 1BPI', href: 'https://www.rcsb.org/structure/1BPI' },
    ],
  },
  'rfd4:1ubq': {
    text: 'Vijay-Kumar, Bugg & Cook, J. Mol. Biol. 194, 531 (1987)',
    links: [
      { label: 'DOI', href: 'https://doi.org/10.1016/0022-2836(87)90679-6' },
      { label: 'PDB 1UBQ', href: 'https://www.rcsb.org/structure/1UBQ' },
    ],
  },
  'rfd4:1hrc': {
    text: 'Bushnell, Louie & Brayer, J. Mol. Biol. 214, 585 (1990)',
    links: [
      { label: 'DOI', href: 'https://doi.org/10.1016/0022-2836(90)90200-6' },
      { label: 'PDB 1HRC', href: 'https://www.rcsb.org/structure/1HRC' },
    ],
  },
  'rfd4:1fkb': {
    text: 'Van Duyne et al., J. Am. Chem. Soc. 113, 7433 (1991)',
    links: [
      { label: 'DOI', href: 'https://doi.org/10.1021/ja00019a057' },
      { label: 'PDB 1FKB', href: 'https://www.rcsb.org/structure/1FKB' },
    ],
  },
  'rfd4:1stp-biotin': {
    text: 'Weber et al., Science 243, 85 (1989)',
    links: [
      { label: 'DOI', href: 'https://doi.org/10.1126/science.2911722' },
      { label: 'PDB 1STP', href: 'https://www.rcsb.org/structure/1STP' },
    ],
  },
  'dna-1bna-water': {
    text: 'Drew et al., PNAS 78, 2179 (1981)',
    links: [
      { label: 'DOI', href: 'https://doi.org/10.1073/pnas.78.4.2179' },
      { label: 'PDB 1BNA', href: 'https://www.rcsb.org/structure/1BNA' },
    ],
  },
  'chignolin-water-1514': {
    text: 'Honda et al., Structure 12, 1507 (2004)',
    links: [
      { label: 'DOI', href: 'https://doi.org/10.1016/j.str.2004.05.022' },
      { label: 'PDB 1UAO', href: 'https://www.rcsb.org/structure/1UAO' },
    ],
  },
  'rna-uucg-tetraloop': {
    text: 'Nozinovic et al., Nucleic Acids Res. 38, 683 (2010)',
    links: [
      { label: 'DOI', href: 'https://doi.org/10.1093/nar/gkp956' },
      { label: 'PDB 2KOC', href: 'https://www.rcsb.org/structure/2KOC' },
    ],
  },
  'glycoprotein-calcitonin': {
    text: 'Hashimoto et al., Biochemistry 38, 8377 (1999)',
    links: [
      { label: 'DOI', href: 'https://doi.org/10.1021/bi983018j' },
      { label: 'PDB 1BZB', href: 'https://www.rcsb.org/structure/1BZB' },
    ],
  },
  dha: {
    text: 'Chmiela et al. (MD22), Sci. Adv. 9, eadf0873 (2023)',
    links: [{ label: 'DOI', href: 'https://doi.org/10.1126/sciadv.adf0873' }],
  },
  ala4: {
    text: 'Chmiela et al. (MD22), Sci. Adv. 9, eadf0873 (2023)',
    links: [{ label: 'DOI', href: 'https://doi.org/10.1126/sciadv.adf0873' }],
  },
  'buckycatcher-c60': {
    text: 'Grimme (S12L), Chem. Eur. J. 18, 9955 (2012)',
    links: [{ label: 'DOI', href: 'https://doi.org/10.1002/chem.201200497' }],
  },
  'zif8-co2-300': {
    text: 'Park et al., PNAS 103, 10186 (2006)',
    links: [{ label: 'DOI', href: 'https://doi.org/10.1073/pnas.0602439103' }],
  },
  'paper-benchmark-torsionnet500': {
    text: 'Rai et al. (TorsionNet500), J. Chem. Inf. Model. 62, 785 (2022)',
    links: [{ label: 'DOI', href: 'https://doi.org/10.1021/acs.jcim.1c01346' }],
  },
  'stacked-gc': {
    text: 'Jurečka et al. (JSCH-2005), Phys. Chem. Chem. Phys. 8, 1985 (2006)',
    links: [{ label: 'DOI', href: 'https://doi.org/10.1039/b600027d' }],
  },
  'paper-test-dna': {
    text: 'SO3LR Tauri · QCell held-out test set',
    links: [{ label: 'Zenodo', href: 'https://doi.org/10.5281/zenodo.22920714' }],
  },
  'paper-test-sug': {
    text: 'SO3LR Tauri · QCell held-out test set',
    links: [{ label: 'Zenodo', href: 'https://doi.org/10.5281/zenodo.22920714' }],
  },
  'paper-test-lip': {
    text: 'SO3LR Tauri · QCell held-out test set',
    links: [{ label: 'Zenodo', href: 'https://doi.org/10.5281/zenodo.22920714' }],
  },
  'paper-test-ion': {
    text: 'SO3LR Tauri · QCell held-out test set',
    links: [{ label: 'Zenodo', href: 'https://doi.org/10.5281/zenodo.22920714' }],
  },
};

function updatePageReference(entry) {
  const el = byId('page-ref');
  if (!el) return;
  let ref = entry?.id ? PAGE_REFERENCES[entry.id] : null;
  if (!ref && activeDesignAudit?.presetId) {
    ref = PAGE_REFERENCES['rfd4:' + activeDesignAudit.presetId] || null;
  }
  if (!ref && entry?.biomol && /rfd4/i.test(String(entry.source || entry.name || ''))) {
    ref = PAGE_REFERENCES['rfd4:h3pt11-tpo'];
  }
  if (!ref) {
    el.hidden = true;
    el.replaceChildren();
    return;
  }
  const parts = [node('strong', 'Reference'), document.createTextNode(ref.text)];
  for (const lk of ref.links || []) {
    const a = node('a', lk.label);
    a.href = lk.href;
    a.target = '_blank';
    a.rel = 'noopener';
    parts.push(document.createTextNode(' · '), a);
  }
  el.replaceChildren(...parts);
  el.hidden = false;
}

function loadMolecule(entry,config,{preselect=true,preview=true,keepDesignBanner=false,preserveWorkflow=false,keepOmnibox=false}={}) {
  clearCustomLens();
  if(!keepOmnibox){const oi=byId('omnibox-input'); if(oi && document.activeElement!==oi) oi.value='';}
  if(!keepDesignBanner){
    activeDesignAudit=null;
    setDesignPanelOpen(false);
    const b=byId('design-banner'); if(b)b.hidden=true;
  }
  const prevMol=molecule;
  molecule=entry; clearOutput(false); showCollaboratorNote(''); byId('share-note').value=''; lastSecondaryLegendKey='';
  if(browserWorker && prevMol && prevMol!==entry)browserWorker.postMessage({releaseProbe:true});
  byId('structure-title').textContent=entry.name;
  byId('structure-title').title=entry.source?.replace('Frame 1 of','Frame '+(entry.source_frame??1)+' of')||'';
  const bar=byId('source-bar'),framePicker=byId('frame-picker'),picker=byId('starting-frame'),sourceLink=byId('source-xyz');
  const canSaveFull=Boolean(entry.structure_file||entry.solvation);
  bar.hidden=!(entry.xyz_file||canSaveFull||entry.source_url);
  sourceLink.hidden=!(entry.xyz_file||canSaveFull);
  sourceLink.onclick=null;
  const description=byId('example-description');
  description.hidden=!entry.description;description.textContent=entry.description||'';
  updatePageReference(entry);
  if(canSaveFull){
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
  renderMolecularInfo(entry);
  const initCharge=config?.charge??entry.charge??0;
  byId('charge').value=initCharge;
  byId('multiplicity').value=entry.cell?1:(config?.multiplicity??entry.multiplicity??defaultMultiplicity(entry.elements,initCharge));
  const periodicMDAllowed=!entry.cell || !engine || browserForces==='webgpu';
  byId('method').querySelector('[value=md]').disabled=!periodicMDAllowed;
  if(!preserveWorkflow){
    // molecular dynamics unless the example or a restored run asks otherwise; other periodic cells optimize
    const requestedTask=config?.task??entry.default_task??(entry.cell?'relax':'md');
    byId('method').value=requestedTask==='energy'?'energy'
      :requestedTask==='conformers'?'conformers'
      :(requestedTask==='md' && periodicMDAllowed?'md':'relax');
  }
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
  byId('md-temp').value=config?.temperature??entry.default_temp??300;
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
    if(defAtoms){
      measureIsAuto=true;
      settingAutoMeasure=true;
      try{scene.setMeasuredAtoms(defAtoms);}finally{settingAutoMeasure=false;}
    }
  }
  resetLiveLabForMolecule(entry, config);
  syncEmbedBar();
  if(preview){
    scheduleSnapshotProbe({immediate:true});
    showSnapshotPreview(entry);
  }
  labTools.onMoleculeChanged(entry, { preserveWorkflow });
}
async function showSnapshotPreview(entry){
  if(shown || entry?.recording || !entry?.cell || !entry?.coordinates?.length)return;
  const analysisOut=await analyzeOffThread(entry,[entry.coordinates],{temperature_K:+byId('md-temp').value||300}).catch(()=>null);
  const hasPeriodic=Boolean(analysisOut?.water || analysisOut?.general_periodic);
  if(shown || molecule!==entry || !hasPeriodic)return;
  analysis.load({frames:[entry.coordinates],cell:entry.cell,analysis:analysisOut,snapshot_preview:true});
  if(!byId('trajectory-analysis').hidden){
    byId('result').hidden=false;
    byId('result-heading').hidden=false;
    byId('provenance').textContent='';
    byId('provenance').hidden=true;
    byId('result-title').textContent='Snapshot analysis';
    byId('measurements').hidden=true;
    byId('share-single').hidden=true;
    syncAnalysisDisclosure({ expand: false, snapshot: true });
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
  if(!focusIndices && enriched.protons?.tracks?.length && scene.hasProtonWater())byId('proton-control').hidden=false;
  analysis.load(r,{preserveCvs:true});
  analysis.frame(cur);
  syncAnalysisDisclosure({ preferTab: entry.config?.task === 'relax' && activeAnalysisTab === 'all' ? 'series' : null });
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
  if(early){loadMolecule(structure,undefined,{preselect:false});setReplayButton('loading');}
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
async function selectExample(item,{replay=!!item.recording,scroll=true,play=false,config,preserveWorkflow=false}={}){
  await abortPausedRunIfNeeded();
  if(working)return;
  lock(true);
  try{
    let structure=item.structure_file?{...item,...await request(item.structure_file)}:item;
    if(item.smiles && (await engineCheck)?.engine==='so3lr'){
      const built=await buildFromSmiles(item.smiles);
      structure={...item,...built,id:item.id,name:item.name};
    }
    if(replay)await recording(structure);else loadMolecule(structure,config,{preserveWorkflow});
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
  syncGhostOverlay(index);
  analysis.frame(index);
  const step=data.frame_steps?.[index]??index, last=data.frame_steps?.at(-1)??(data.frames.length-1);
  const time=data.times_fs?.[index];
  const scanVal=data.scan?.values?.[index];
  const confData=data.conformers;
  const frameLabel=shown.config.task==='trajectory'?'Frame '+(index+1)+' / '+data.frames.length:'Step '+step+' / '+last;
  let label;
  if(confData?.items?.length){
    if(index===confData.pose0FrameIndex && confData.poseStrain){
      label=`Pose 0 (input) · ΔE +${confData.poseStrain.deltaE_global_kcal.toFixed(2)} kcal/mol`;
    }else{
      const ci=confData.items[index];
      label=ci?`Conf #${ci.rank} / ${confData.items.length} · ΔE +${ci.rel_kcal_mol.toFixed(2)} kcal/mol`:frameLabel;
    }
  }else{
    label=Number.isFinite(scanVal)
      ? scanVal.toFixed(data.scan.unit==='Å'?2:1)+data.scan.unit+' · '+(index+1)+' / '+data.frames.length
      : Number.isFinite(time)?formatFrameTime(time)+' / '+formatTime(data.times_fs.at(-1)):frameLabel;
  }
  byId('frame-index').textContent=label;
  byId('scrub').setAttribute('aria-valuetext',label);
  describeAtom(phys);
  if(probeMode==='debounce')scheduleSnapshotProbe({immediate:false,debounceMs:80});
  else if(probeMode==='playback')scheduleSnapshotProbe({playbackMode:true});
  else if(probeMode==='immediate')scheduleSnapshotProbe({immediate:true});
}
function revealResult() {
  if (!analysisExpanded) return;
  if(innerWidth>820){
    const res=byId('result');
    if(res)res.scrollTop=0;
    return;
  }
  const behavior=scrollBehavior();
  if(innerWidth<=650){byId('viewer').scrollIntoView({block:'start',behavior});return;}
  const target=byId('measurements').hidden?byId('result'):byId('measurements');
  const bottom=target.getBoundingClientRect().bottom+scrollY+12;
  if(bottom<=innerHeight){if(scrollY>0)scrollTo({top:0,behavior});}
  else target.scrollIntoView({block:'end',behavior});
}
function syncOptTrajToggle() {
  const btn = byId('opt-traj-toggle');
  if (!btn) return;
  if (shown?._preRelaxEntry?.result?.frames?.length > 1) {
    const nSt = shown._preRelaxEntry.result.frame_steps?.at(-1) ?? (shown._preRelaxEntry.result.frames.length - 1);
    btn.textContent = `Optimization (${nSt} st)`;
    btn.title = 'Inspect the pre-MD L-BFGS optimization trajectory';
    btn.hidden = false;
  } else if (shown?._mdPartner) {
    btn.textContent = 'Back to MD';
    btn.title = 'Return to the molecular dynamics trajectory';
    btn.hidden = false;
  } else {
    btn.hidden = true;
  }
}
byId('opt-traj-toggle')?.addEventListener('click', () => {
  if (working) return;
  if (shown?._preRelaxEntry) openResult(shown._preRelaxEntry);
  else if (shown?._mdPartner) {
    const partner = shown._mdPartner;
    if (partner.config?.task === 'md' && byId('method').value !== 'md') {
      const mdOpt = byId('method').querySelector('option[value="md"]');
      if (mdOpt && !mdOpt.disabled) {
        byId('method').value = 'md';
        configureMethod();
        updateAction();
      }
    }
    openResult(partner);
  }
});

function buildRelaxResultEntry(structure, relRes, { model, fmax = 0.05, provenance = 'Geometry relaxation', includeForces = true } = {}) {
  if (!relRes?.frames?.length || relRes.frames.length < 2) return null;
  const finalCoords = relRes.coordinates ?? relRes.frames.at(-1);
  const structSnap = {
    ...structure,
    coordinates: finalCoords.map((p) => [...p]),
  };
  const stepsRun = relRes.stepsRun ?? (relRes.frame_steps?.at(-1) ?? relRes.frames.length - 1);
  const atoms = structure.elements.length;
  const forceBackend = relRes.engine === 'webgpu'
    ? 'SO3LR WebGPU kernels (GPU)'
    : relRes.engine === 'kernels'
      ? 'so3lr CPU-engine kernels (WebAssembly)'
      : undefined;
  return {
    structure: structSnap,
    config: {
      task: 'relax',
      model,
      charge: structure.cell ? 0 : (structure.charge ?? 0),
      multiplicity: structure.cell ? 1 : (structure.multiplicity ?? 1),
      steps: stepsRun,
      fmax,
    },
    provenance,
    result: {
      task: 'relax',
      optimizer: 'LBFGS',
      model,
      precision: 'float32',
      ...(forceBackend ? { force_backend: forceBackend } : {}),
      frames: relRes.frames,
      frame_steps: relRes.frame_steps,
      energies: relRes.energies,
      energy: relRes.finalEnergy ?? relRes.energies?.at(-1),
      forces: includeForces ? (relRes.forces ?? null) : null,
      converged: Boolean(relRes.converged),
      coordinates: finalCoords,
      ...(structure.cell ? { cell: structure.cell, pbc: [true, true, true] } : {}),
      timing: Number.isFinite(relRes.elapsed_s) ? {
        elapsed_s: relRes.elapsed_s,
        steps: stepsRun,
        atoms,
        s_per_atom_step: stepsRun > 0 && atoms > 0 ? relRes.elapsed_s / (atoms * stepsRun) : null,
      } : undefined,
    },
  };
}

function addResult(entry,initialFrame) {
  const isBuiltinRecording=Boolean(entry.structure?.recording && entry.result?.recording?.production_duration_fs);
  if(isBuiltinRecording){
    const existing=journal.findIndex(e=>e.structure?.id===entry.structure.id && e.result?.recording?.production_duration_fs);
    if(existing>=0)journal.splice(existing,1);
  }
  const pre = entry.result?.pre_relax;
  if (pre?.frames?.length > 1 && !entry._preRelaxEntry) {
    const preEntry = {
      result: pre,
      structure: entry.structure,
      config: {
        ...entry.config,
        task: 'relax',
        steps: pre.frame_steps?.at(-1) ?? (pre.frames.length - 1),
        fmax: 0.05,
      },
      provenance: 'Pre-MD optimization',
      _mdPartner: entry,
    };
    entry._preRelaxEntry = preEntry;
    journal.unshift(preEntry);
  }
  journal.unshift(entry);
  while(journal.length>18)journal.pop();
  openResult(entry,initialFrame);
}
function openResult(entry,initialFrame=entry.result.frames.length-1) {
  haltPlayback();shown=entry;byId('result').hidden=false;
  const {result:r,config:c}=entry, multi=r.frames.length>1;
  setFrameTimeFormat(r.times_fs);
  // a saved peptide recording (Ala15, an Ala15+Lys peptide, or the three side by side)
  const recorded=!!entry.structure.recording && !!r.recording?.production_duration_fs;
  if(recorded)setReplayButton('restart');
  byId('view-status').hidden=true;
  byId('run-input-note').hidden=!canCalculate(molecule);
  const interval=r.times_fs?.[1]-r.times_fs?.[0];
  const uniform=multi && Number.isFinite(interval) && r.times_fs.every((t,i)=>Math.abs(t-r.times_fs[0]-i*interval)<1e-5);
  const sampling=multi?r.frames.length.toLocaleString()+' saved frames'+(uniform?' every '+formatTime(interval):''):'';
  const provenance=byId('provenance');
  byId('result-heading').hidden=false;
  const isNptEns=String(r.md?.ensemble??'').toUpperCase().startsWith('NPT') || Boolean(r.analysis?.water?.density?.is_npt);
  const rawEnsTag=isNptEns
    ?(String(r.md?.ensemble??'').includes('(')?r.md.ensemble:'NPT ('+(r.md?.pressure_bar??c.pressure??1)+' bar)')
    :(entry.structure.cell && c.task==='md'?'NVT':'');
  const ensembleTag=rawEnsTag && String(entry.provenance??'').toUpperCase().includes('NPT') && isNptEns?'':rawEnsTag;
  const multTag=Number.isInteger(c.multiplicity) && c.multiplicity>1?'2S+1 = '+c.multiplicity:'';
  provenance.textContent=[entry.provenance,entry.structure.conformer_count>1?'Geometry '+(entry.structure.source_frame??1):'',resultModel(c),multTag,ensembleTag,r.md?.integrator,r.optimizer??r.periodic?.optimizer,sampling].filter(Boolean).join(' · ');
  provenance.hidden=recorded || !provenance.textContent.trim();
  byId('result-title').textContent=recorded ? 'Trajectory analysis' : (entry.structure.name+' · '+(taskLabel[c.task]??'Calculation'));
  const metrics=[];
  if(r.conformers?.items?.length){
    const cf=r.conformers;
    if(cf.poseStrain){
      const ps=cf.poseStrain;
      metrics.push(metric('Global strain (ΔE_global)',`+${ps.deltaE_global_kcal.toFixed(2)} kcal/mol · ${ps.label}`));
      metrics.push(metric('Local strain (ΔE_local)',`+${ps.deltaE_local_kcal.toFixed(2)} kcal/mol`));
      metrics.push(metric('Global heavy RMSD',ps.rmsd_global_A.toFixed(2)+' Å'));
      metrics.push(metric('Unique conformers',`${cf.uniqueCount} (N_eff ${cf.stats.n_eff.toFixed(2)})`));
    }else if(cf.mode==='tautomer'){
      metrics.push(metric('Lowest-energy isomer',cf.items[0].label||cf.items[0].smiles||'#1'));
      metrics.push(metric('Top Boltzmann weight',((cf.stats.weights[0]??1)*100).toFixed(1)+'%'));
      metrics.push(metric('Isomers compared',String(cf.uniqueCount)));
    }else{
      metrics.push(metric('Unique conformers',`${cf.uniqueCount} (N_eff ${cf.stats.n_eff.toFixed(2)})`));
      metrics.push(metric('Conformational entropy',cf.stats.S_conf_cal_mol_K.toFixed(2)+' cal/mol·K'));
      metrics.push(metric('Global minimum',cf.items[0].energy.toFixed(5)+' eV'));
    }
  }else if(r.scan){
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
  const maxForce=maxForceNorm(r.forces);
  if(['energy','relax'].includes(c.task) && Number.isFinite(maxForce))metrics.push(metric('Maximum atomic force',maxForce.toFixed(4)+' eV/Å'));
  if(!recorded && r.times_fs?.length)metrics.push(metric('Simulated time',formatTime(r.recording?.production_duration_fs??(r.times_fs.at(-1)-r.times_fs[0]))));
  if(c.task==='relax' && (typeof r.converged==='boolean'||entry.provenance==='Stopped calculation')){
    const optLabel=r.converged?'Converged':entry.provenance==='Stopped calculation'?'Stopped':entry._mdPartner?'Pre-MD relaxed ('+(r.frame_steps?.at(-1)??(r.frames.length-1))+' steps)':'Step limit reached';
    metrics.push(metric('Optimization',optLabel));
  }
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
  byId('trajectory-name').textContent=r.conformers?(r.conformers.poseStrain?'Pose-strain conformer ensemble':r.conformers.mode==='tautomer'?'Tautomer / isomer comparison':'Boltzmann conformer ensemble')
    :r.scan?(r.scan.relaxed?'Relaxed ':'Rigid ')+r.scan.label+' scan'
    :recorded?'Saved '+formatTime(r.recording.production_duration_fs)+' trajectory':entry.provenance==='Recorded example'?'Saved example trajectory'
    :entry.provenance==='Imported coordinates'?'Imported trajectory':c.task==='md'?'Dynamics trajectory':'Optimization trajectory';
  byId('scrub').max=r.frames.length-1;
  byId('animate').disabled=!multi;
  shownPhysicsScale=computeResultPhysicsScale(r);
  const fragCoords=r.frames?.[initialFrame]??entry.structure.coordinates;
  if(!r.fragments){
    r.fragments=detectFragments(entry.structure,fragCoords,c.charge??entry.structure.charge??0,r.partial_charges?.[initialFrame]);
  }
  r._structure=entry.structure;
  syncMobility(r.analysis);
  scene.setProtonTrajectory(!focusIndices ? (r.analysis?.protons ?? null) : null, initialFrame);
  analysis.load(r);
  // one zoom for the whole trajectory: the view fits every frame as it will be drawn
  if(multi)scene.cover(r.frames.map((_,i)=>frameView(r,i).positions));
  activeAnalysisTab=null;
  const stoppedRun=String(entry.provenance||'').startsWith('Stopped calculation');
  const trajectoryRun=(c.task==='md' || c.task==='relax') && !r.scan && !r.conformers && entry.provenance!=='Imported coordinates';
  const autoOpen=!recorded && !stoppedRun && !trajectoryRun;
  syncAnalysisDisclosure({ expand: autoOpen, snapshot: false, preferTab: c.task === 'relax' ? 'series' : null });
  if(r.scan || r.conformers){}
  else if(r.analysis?._v===3)smoothShown(entry).catch(()=>{});
  else enrichShown(entry).catch(()=>smoothShown(entry).catch(()=>{}));
  changeFrame(initialFrame);
  if(r.scan?.atoms?.length>=2)scene.setMeasuredAtoms(r.scan.atoms);
  syncOptTrajToggle();
  updateContinue();
  syncEmbedBar();
}
const PAUSED_NAV_SELECTOR='#example,#omnibox-input,#open-file-btn,#runs,#open-bench,#starting-frame,#replay-peptide,.design-banner button';
function setPausedNavUnlocked(unlocked) {
  runPaused=Boolean(unlocked);
  document.querySelectorAll(PAUSED_NAV_SELECTOR).forEach(el=>{el.disabled=!unlocked;});
  if(unlocked){
    document.body.classList.remove('working');
    if(activeDesignAudit)renderDesignBanner(activeDesignAudit);
  }else if(working){
    document.body.classList.add('working');
  }
}
async function abortPausedRunIfNeeded() {
  if(!runPaused || !discardPausedRun) return;
  const fn=discardPausedRun;
  discardPausedRun=null;
  runPaused=false;
  await fn();
  // Yield one macrotask/microtask tick so calculate()'s finally { lock(false) } completes first.
  await new Promise(resolve=>setTimeout(resolve,0));
}
function lock(active) {
  working=active;
  if(!active) runPaused=false;
  document.body.classList.toggle('working',active);
  document.querySelectorAll('#setup input,#setup button,#setup select,#setup textarea,#example,.input-bar button,#omnibox-input,.design-banner button,#design-audit-panel .prep-body input,#design-audit-panel .prep-body select,#design-audit-panel .prep-body button,#runs,#open-bench,#starting-frame,#replay-peptide,#opt-traj-toggle,#share-result,#share-single,#share-structure,#save-trajectory,#structure-scope').forEach(el=>el.disabled=active);
  describeAtom();
  if(active && activeMdRunId!=null) syncLiveLabUi(true);
  if(!active){
    configureMethod();
    updateAction();
    if(activeDesignAudit)renderDesignBanner(activeDesignAudit);
    syncPhysicsControls();
    scheduleSnapshotProbe({immediate:!playback,playbackMode:Boolean(playback)});
  }
  syncEmbedBar();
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
  let localDiscarded=false, wakePoll=null, pollTimer=0, resolveDone=null;
  const monitorDone=new Promise(resolve=>{resolveDone=resolve;});
  const waitPoll=ms=>new Promise(resolve=>{
    if(localDiscarded){resolve();return;}
    wakePoll=()=>{clearTimeout(pollTimer);pollTimer=0;wakePoll=null;resolve();};
    pollTimer=setTimeout(()=>{pollTimer=0;wakePoll=null;resolve();},ms);
  });
  discardPausedRun=async()=>{
    localDiscarded=true;
    remember(null);
    wakePoll?.();
    try{await post(jobRoute(job.id,'cancel'),{});}catch{}
    await monitorDone;
  };
  try{
    let retries=0, lastPreviewStep=-1, firstLiveFrame=true;
    while(true){
      if(localDiscarded) return;
      let state;
      try{state=await request(jobRoute(job.id));retries=0;}
      catch(error){
        if(localDiscarded) return;
        if(error instanceof TypeError && ++retries<8){
          byId('engine-note').textContent='Reconnecting to local engine…';
          await waitPoll(2000);continue;
        }
        if(error instanceof TypeError)throw Error('Connection lost. Reload this tab with the local server running to reconnect.');
        remember(null);throw error;
      }
      if(localDiscarded) return;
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
        if(isPaused!==runPaused) setPausedNavUnlocked(isPaused);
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
      await waitPoll(state.status==='queued'?700:300);
    }
  }finally{
    clearTimeout(pollTimer);pollTimer=0;wakePoll=null;
    if(activeJob===job){
      activeJob=null;discardPausedRun=null;runPaused=false;cancel.hidden=true;pause.hidden=true;
      if(!shown && !localDiscarded){byId('view-status').hidden=true;displayStructure(job.structure);}
    }
    resolveDone?.();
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
    activeMdLatestCoords=start??structure.coordinates;
    activeMdRunId=runId;
    liveLabParams.temperature=config.temperature??300;
    liveLabParams.multiplicity=structure.cell?1:(config.multiplicity??structure.multiplicity??defaultMultiplicity(structure.elements,config.charge??structure.charge??0));
    if(liveLabPinnedCoords)scene.setGhostPositions(true);
    syncLiveLabUi(true);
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
    if(activeMdRunId===runId){
      activeMdLatestCoords=frame;
      if(liveLabPinnedCoords){
        updateLiveRmsd(frame, drawCell);
      }
    }
    if(firstLiveFrame){firstLiveFrame=false;scene.resetProtonTracker();}
    scene.positions(view.positions,null,focusIndices?null:drawCell);
    nextDraw=performance.now()+4*(performance.now()-started);
  };
  const hardStop=()=>{
    worker.terminate();
    if(browserWorker===worker)browserWorker=null;
    if(gpuUsable===null)gpuProbe=null;
    for(const fn of probeListeners)fn({gpu:false,transient:true});
    failAnalyzeWaiters('Analysis worker stopped.');
    labTools.onWorkerCrash('Simulation worker stopped.');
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
    discardPausedRun=()=>{
      if(ended)return;
      cancelling=true;
      worker.postMessage({control:'cancel',runId});
      finish(resolve,{_discardedOnSwitch:true});
    };
    toggleBrowserPause=()=>{
      if(ended||cancelling)return;
      paused=!paused;
      pause.textContent=paused?'Resume':'Pause';
      worker.postMessage({control:paused?'pause':'resume',runId});
      announce(paused?'Calculation paused.':'Calculation resumed.');
      if(paused){
        wake?.release().catch(()=>{});wake=null;
        setPausedNavUnlocked(true);
      }else{
        setPausedNavUnlocked(false);
        keepAwake();
      }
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
    if(config.task==='md' && hasNonDefaultLiveParams()){
      worker.postMessage({control:'liveParams',runId,params:liveLabParams});
    }
  });
  return promise.finally(()=>{
      ended=true;
      if(activeMdRunId===runId){
        activeMdRunId=null;
        activeMdLatestCoords=null;
        syncLiveLabUi(false);
      }
      clearTimeout(cancelTimer);
      if(config.task==='md')document.removeEventListener('visibilitychange',keepAwake);
      wake?.release().catch(()=>{});wake=null;
      if(browserRunId===runId){
        cancel.hidden=true;pause.hidden=true;
        cancelBrowserRun=null;toggleBrowserPause=null;discardPausedRun=null;runPaused=false;
      }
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
  const startCoords=shown?.result?.frames?.length
    ? shown.result.frames[+byId('scrub').value].map(p=>[...p])
    : molecule.coordinates.map(p=>[...p]);
  const prevShown=shown;
  setDesignPanelOpen(false);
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
    for(const fn of probeListeners)fn({gpu:false,transient:true});
    failAnalyzeWaiters('Analysis worker stopped.');
    labTools.onWorkerCrash('Simulation worker stopped.');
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
  event.preventDefault();if(working||!molecule)return;
  const config=settings();
  if(isLabWorkflow(config.task)){
    if(labTools.isRunning())return;
    byId('job-error').hidden=true;
    await labTools.runSidebarWorkflow(config.task);
    return;
  }
  if(config.task==='conformers'){
    const mode=byId('conf-mode').value || 'pose-strain';
    const nConformers=Number(byId('conf-count').value) || 32;
    const temperature=Number(byId('conf-temp').value) || 298.15;
    byId('job-error').hidden=true;
    if(mode==='tautomer'){
      const lines=byId('conf-tautomers').value.split(/[\n,]+/).map(s=>s.trim()).filter(Boolean);
      if(lines.length<2 || lines.length>6){
        showError(Error('Enter 2 to 6 isomer SMILES strings (one per line).'));
        return;
      }
      await runConformerAudit({ mode: 'tautomer', smilesList: lines, temperature });
      return;
    }
    const smiles=mode==='ensemble' ? byId('conf-smiles').value.trim() : '';
    const autoLigand=!smiles && activeDesignAudit?.primaryLigand && isActiveAuditStructure(molecule);
    const target=autoLigand ? { ...activeDesignAudit.primaryLigand.structure } : molecule;
    if(!smiles && (!target || isPeriodic(target) || atomCount(target)>atomLimits.browser)){
      showError(Error(isPeriodic(target)
        ? 'Select an isolated molecule (or enter a SMILES string in Conformer ensemble mode).'
        : `Current structure exceeds ${atomLimits.browser} atoms. Open a biomolecular design or enter a SMILES string.`));
      return;
    }
    await runConformerAudit({
      mode,
      structure: smiles ? null : target,
      smiles,
      nConformers,
      temperature,
      keepDesignBanner: Boolean(autoLigand || activeDesignAudit),
    });
    return;
  }
  if(!canCalculate(molecule)||runParts(molecule))return;
  const myCalcSeq=++calcRunSeq;
  labTools.closePanel();
  setDesignPanelOpen(false);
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
      if(result?._discardedOnSwitch)return;
      if(!result){clearOutput();displayStructure(molecule);showSnapshotPreview(molecule);flash('Run cancelled.');announce('Calculation cancelled.');return;}
      addResult({result,structure:molecule,config,provenance:result.stopped?'Stopped calculation':'Browser calculation'});
      announce(result.stopped?'Calculation stopped early.':'Calculation complete.');
      if(config.task==='md')offerContinue(config);
      revealResult();
      tellStopped(result);
    }
  }catch(e){if(myCalcSeq===calcRunSeq){clearOutput();displayStructure(molecule);showSnapshotPreview(molecule);showError(e);}}
  finally{if(myCalcSeq===calcRunSeq)lock(false);}
}
function isPeriodicCrystalCif(text) {
  const s = String(text || '');
  const hasFract = /(?:^|\n)\s*_atom_site_fract_x\b/i.test(s) || /(?:^|\n)\s*_atom_site\.fract_x\b/i.test(s);
  const hasCell = /(?:^|\n)\s*_cell_length_a\b/i.test(s);
  const hasMmCartn = /(?:^|\n)\s*_atom_site\.Cartn_x\b/i.test(s) || /(?:^|\n)\s*_atom_site\.label_comp_id\b/i.test(s);
  return hasCell && hasFract && !hasMmCartn;
}
async function loadText(text,title,filename='') {
  await abortPausedRunIfNeeded();
  const {detectBiomolFormat}=await loadProtonate();
  if(!isPeriodicCrystalCif(text) && detectBiomolFormat(text, filename || title)){
    if(byId('importer').open)byId('importer').close();
    const ok = await openDesignAuditWithText(text, filename || (title + '.cif'));
    if(ok) return;
  }
  const {parseUniversalStructure}=await loadOmnibox();
  const needsOcl = /\.(?:sdf|mol)$/i.test(filename) || (!/\.xyz$/i.test(filename) && /M\s+END|V[23]000/.test(text));
  const OCL = needsOcl ? await import('./smiles-browser.mjs').then(m => m.loadOpenChemLib()).catch(() => null) : null;
  const parsed=parseUniversalStructure(text,filename||title,{OCL});
  if(parsed.kind==='trajectory'){
    const {structure,result}=parsed;
    try{
      result.analysis=await analyzeOffThread(structure,result.frames,{
        times_fs:result.times_fs,cells:result.cells,temperature_K:result.md?.temperature,temperatures:result.temperatures,
      });
    }catch{result.analysis={};}
    const config={task:result.task??'trajectory',model:result.model,charge:structure.charge,multiplicity:structure.multiplicity??1,temperature:result.md?.temperature,timestep:result.md?.timestep,seed:result.md?.seed};
    loadMolecule(structure,undefined,{preselect:false});
    addResult({structure,result,config,provenance:'Imported coordinates'});
    if(byId('importer').open)byId('importer').close();
    flash(`Imported ${result.frames.length}-frame trajectory (${structure.elements.length} atoms).`);
    return;
  }
  const item=parsed.structure;
  loadMolecule(item);
  if(byId('importer').open)byId('importer').close();
  flash(item.warning ? `${item.elements.length} atoms imported. ${item.warning}` : `${item.elements.length} atoms imported.`);
}
async function handleFile(file) {
  if(!file)return;
  try{
    if(file.size>24*1024*1024)throw Error('Choose a file smaller than 24 MB.');
    const name=file.name.replace(/\.(?:extxyz|xyz|sdf|mol|pdb|ent|mmcif|cif|vasp)$/i,'');
    await loadText(await file.text(),name||'Imported molecule',file.name);
  }catch(e){
    byId('file-error').textContent=e.message;
    if(!byId('importer').open)flash(e.message);
  }
  finally{byId('input-file').value='';}
}

// ---- Constrained H-Only & Full-Complex / Solvent GPU Relaxation Worker Helpers ----
async function runConstrainedHRelax(structure, { model, steps = 20, fmax = 0.05, onProgress = null } = {}) {
  const worker = getBrowserWorker();
  const reqId = ++relaxHReqId;
  return new Promise((resolve, reject) => {
    relaxHWaiters.set(reqId, { resolve, reject, onProgress });
    worker.postMessage({
      relaxH: {
        reqId,
        structure: {
          id: structure.id,
          elements: structure.elements,
          coordinates: structure.coordinates,
          ...(structure.cell ? { cell: structure.cell, pbc: structure.pbc } : {}),
          charge: structure.charge,
          multiplicity: structure.multiplicity,
          biomol: structure.biomol ? { fixedMask: structure.biomol.fixedMask } : null,
        },
        config: {
          model: model || document.querySelector('input[name=potential]:checked')?.value || 'so3lr-tauri-s',
          engine: browserForces,
          steps,
          fmax,
        },
      },
    });
  });
}

async function runDesignRelax(structure, {
  model,
  constrainedSteps = 0,
  fixedMask = null,
  steps = 38,
  fmax = 0.05,
  referenceCoords = null,
  onProgress = null,
} = {}) {
  const worker = getBrowserWorker();
  const reqId = ++relaxDesignReqId;
  return new Promise((resolve, reject) => {
    relaxDesignWaiters.set(reqId, { resolve, reject, onProgress });
    worker.postMessage({
      relaxDesign: {
        reqId,
        structure: {
          id: structure.id,
          elements: structure.elements,
          coordinates: structure.coordinates,
          ...(structure.cell ? { cell: structure.cell, pbc: structure.pbc } : {}),
          ...(structure.focus_range ? { focus_range: structure.focus_range } : {}),
          charge: structure.charge,
          multiplicity: structure.multiplicity,
          biomol: structure.biomol ? {
            fixedMask: structure.biomol.fixedMask,
            metalCoordinations: structure.biomol.metalCoordinations ?? [],
          } : null,
        },
        config: {
          model: model || document.querySelector('input[name=potential]:checked')?.value || 'so3lr-tauri-s',
          engine: browserForces,
          constrainedSteps,
          fixedMask,
          steps,
          fmax,
          referenceCoords,
        },
      },
    });
  });
}

// ---- Boltzmann Conformer Search / Pose-Strain Audit / Tautomer Comparator ----
async function runConformerAudit({ mode = 'pose-strain', structure = molecule, smiles = '', smilesList = null, nConformers = 32, temperature = 298.15, keepDesignBanner = false } = {}) {
  if (working) { flash('Wait for the active calculation to finish first.'); return; }
  const cfg = settings();
  const targetStruct = structure ?? molecule;
  if (mode !== 'tautomer' && !(mode === 'ensemble' && smiles)) {
    if (!targetStruct?.elements?.length) { flash('Load a structure first.'); return; }
    if (isPeriodic(targetStruct)) { flash('Conformer search runs on isolated (non-periodic) molecules.'); return; }
    if (atomCount(targetStruct) > atomLimits.browser) { flash(`Conformer search supports up to ${atomLimits.browser} atoms.`); return; }
  }
  const confConfig = {
    task: 'conformers',
    mode,
    model: cfg.model || 'so3lr-tauri-m',
    engine: browserForces,
    charge: mode === 'tautomer' || (mode === 'ensemble' && smiles) ? undefined : (structure ? (structure.charge ?? 0) : (Number.isFinite(cfg.charge) ? cfg.charge : (targetStruct.charge ?? 0))),
    multiplicity: mode === 'tautomer' || (mode === 'ensemble' && smiles) ? undefined : (structure ? (structure.multiplicity ?? 1) : (cfg.multiplicity ?? 1)),
    nConformers,
    temperature,
    ...(smiles ? { smiles } : {}),
    ...(smilesList ? { smilesList } : {}),
  };
  const prevShown = shown;
  labTools.closePanel();
  setDesignPanelOpen(false);
  if (structure && structure !== molecule) {
    loadMolecule(structure, undefined, { preselect: false, keepDesignBanner });
  } else {
    clearOutput();
    if (molecule) displayStructure(molecule);
  }
  lock(true);
  const worker = getBrowserWorker();
  const runId = ++browserRunId;
  const { cancel } = runButtons(false);
  byId('action').textContent = mode === 'tautomer' ? 'Comparing isomers…' : 'Searching conformers…';
  byId('engine-note').textContent = 'Preparing conformer funnel…';
  announce('Conformer search started.');
  let ended = false, cancelling = false, cancelTimer = 0;
  const hardStop = () => {
    worker.terminate();
    if (browserWorker === worker) browserWorker = null;
    if (gpuUsable === null) gpuProbe = null;
    for (const fn of probeListeners) fn({ gpu: false, transient: true });
    failAnalyzeWaiters('Analysis worker stopped.');
    labTools.onWorkerCrash('Simulation worker stopped.');
  };
  try {
    const out = await new Promise((resolve, reject) => {
      const finish = (fn, val) => { if (activeRunHandler === handler) activeRunHandler = null; ended = true; fn(val); };
      cancelBrowserRun = () => {
        if (ended) return;
        if (cancelling) { hardStop(); finish(resolve, null); return; }
        cancelling = true; cancel.disabled = true; cancel.textContent = 'Stopping…';
        byId('engine-note').textContent = 'Stopping conformer search…';
        worker.postMessage({ control: 'cancel', runId });
        clearTimeout(cancelTimer);
        cancelTimer = setTimeout(() => { cancel.disabled = false; cancel.textContent = 'Discard search'; }, 2500);
      };
      const handler = {
        onError(event) { finish(reject, Error(event.message || 'The conformer search worker stopped.')); },
        onMessage(data) {
          if (data.runId !== undefined && data.runId !== runId) return;
          if (data.cancelled) { finish(resolve, null); return; }
          if (data.error) { finish(reject, Error(data.error)); return; }
          if (data.confResult) { finish(resolve, data.confResult); return; }
          if (data.confProgress) {
            const p = data.confProgress;
            if (p.positions && molecule && p.positions.length === molecule.elements.length) {
              scene.positions(visiblePositions(molecule, p.positions, molecule.cell));
            }
            const tStr = Number.isFinite(p.elapsedS) ? ' · ' + formatElapsed(p.elapsedS) : '';
            byId('view-status').hidden = false;
            byId('view-status').textContent = (p.message || 'Running conformer funnel…') + tStr;
            byId('engine-note').textContent = (p.message || 'Conformer search…') + tStr;
          }
        },
      };
      activeRunHandler = handler;
      const sendStruct = targetStruct ? {
        id: targetStruct.id,
        name: targetStruct.name,
        formula: targetStruct.formula,
        elements: targetStruct.elements,
        coordinates: targetStruct.coordinates,
        ...(targetStruct.bonds ? { bonds: targetStruct.bonds } : {}),
        charge: targetStruct.charge ?? 0,
        multiplicity: targetStruct.multiplicity ?? 1,
      } : null;
      worker.postMessage({ conformers: { runId, structure: sendStruct, config: confConfig } });
    });
    if (!out) {
      if (prevShown) openResult(prevShown);
      else if (molecule) { displayStructure(molecule); applyResolvedPhysics({ redraw: true }); }
      flash('Conformer search cancelled.');
      return;
    }
    if (out.structure && (mode === 'tautomer' || (mode === 'ensemble' && smiles))) {
      loadMolecule(out.structure, undefined, { preselect: false, keepDesignBanner });
    }
    showGhostPose0 = Boolean(out.result.conformers?.poseStrain);
    addResult({
      result: out.result,
      structure: out.structure ?? molecule,
      config: { ...confConfig, charge: (out.structure ?? molecule).charge ?? 0, multiplicity: (out.structure ?? molecule).multiplicity ?? 1 },
      provenance: 'Browser calculation',
    }, 0);
    const cf = out.result.conformers;
    if (cf?.poseStrain) {
      const ps = cf.poseStrain;
      const dTors = Number.isFinite(ps.deltaE_torsion_kcal) ? ps.deltaE_torsion_kcal : Math.max(0, ps.deltaE_global_kcal - ps.deltaE_local_kcal);
      announce(`Pose-strain audit complete: ΔE_total +${ps.deltaE_global_kcal.toFixed(2)} kcal/mol (ΔE_local +${ps.deltaE_local_kcal.toFixed(2)}, ΔE_torsion +${dTors.toFixed(2)} kcal/mol).`);
    } else {
      announce(`Found ${cf?.uniqueCount ?? 1} unique conformers.`);
    }
    revealResult();
  } catch (e) {
    if (prevShown) openResult(prevShown);
    else if (molecule) { displayStructure(molecule); applyResolvedPhysics({ redraw: true }); }
    showError(e);
    flash(e.message);
  } finally {
    clearTimeout(cancelTimer);
    cancel.hidden = true;
    cancelBrowserRun = null;
    lock(false);
  }
}

// ---- RFD4-Proteina / AF3 / Boltz-2 Design Physics Auditor UI ----
function ligandDisplayLabel(lig, audit = null) {
  if (!lig) return '';
  if (audit?.ligandLabel) return `${lig.resName} ${audit.ligandLabel}`;
  return lig.resName;
}

function formatIonSummary(ionReports) {
  if (!ionReports?.length) return null;
  const counts = new Map();
  for (const ion of ionReports) {
    const q = ion.charge ?? 0;
    const sup = q === 0 ? '' : (Math.abs(q) > 1 ? String(Math.abs(q)).replace(/./g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+d]) : '') + (q > 0 ? '⁺' : '⁻');
    const key = `${ion.element}${sup}`;
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  return [...counts.entries()].map(([k, n]) => (n > 1 ? `${n} ${k}` : k)).join(' + ');
}

function formatSolvationMeta(solv, { includeCharge = true } = {}) {
  if (!solv) return null;
  const ionBits = [
    solv.addedNa > 0 ? `+${solv.addedNa} Na⁺` : null,
    solv.addedCl > 0 ? `+${solv.addedCl} Cl⁻` : null,
  ].filter(Boolean).join(' / ');
  const boxTxt = solv.boxA.map((v) => v.toFixed(1)).join('×') + ' Å';
  return [
    `+${solv.addedWaters.toLocaleString()} H₂O`,
    ionBits || null,
    boxTxt,
    `ρ = ${solv.densityGcm3.toFixed(2)} g/cm³`,
    includeCharge ? `Q = ${solv.totalCharge > 0 ? '+' : ''}${solv.totalCharge} e` : null,
  ].filter(Boolean).join(' · ');
}

function formatMetalDeltaBrief(before, after, maxItems = 3) {
  if (!before?.length) return '';
  const items = before.map((mc, idx) => {
    const d0 = mc.distA;
    const d1 = after?.[idx]?.distA;
    const delta = Number.isFinite(d1) ? Math.abs(d1 - d0) : 0;
    return {
      text: Number.isFinite(d1)
        ? `${mc.metalElement}–${mc.ligLabel} ${d0.toFixed(2)}→${d1.toFixed(2)} Å`
        : `${mc.metalElement}–${mc.ligLabel} ${d0.toFixed(2)} Å`,
      delta,
      d0,
    };
  });
  items.sort((a, b) => (b.delta - a.delta) || (a.d0 - b.d0));
  return items.slice(0, maxItems).map((it) => it.text).join(' · ');
}

function renderDesignBanner(audit) {
  const banner = byId('design-banner');
  if (!banner) return;
  if (!audit) { banner.hidden = true; return; }
  const s = audit.summary;
  const solv = audit.solvatedStructure?.solvation ?? null;
  const rel = audit.relaxReport;
  banner.hidden = false;
  const polyBadge = [
    s.chainCount ? `${s.totalResidues} res` : null,
    s.nucleicCount ? `${s.nucleicCount} nt` : null,
  ].filter(Boolean).join(' · ') || null;
  const parts = solv
    ? [
        polyBadge,
        formatIonSummary(s.ionReports),
        audit.primaryLigand ? ligandDisplayLabel(audit.primaryLigand, audit) : null,
        formatSolvationMeta(solv),
      ].filter(Boolean)
    : [
        polyBadge,
        formatIonSummary(s.ionReports),
        audit.primaryLigand ? ligandDisplayLabel(audit.primaryLigand, audit) : null,
        s.waterCount ? `${s.waterCount} H₂O` : null,
        `+${s.addedHCount} H`,
        `Q = ${s.charge > 0 ? '+' : ''}${s.charge} e`,
        rel ? `Fmax ${rel.initialFmax.toFixed(1)}→${rel.finalFmax.toFixed(2)} eV/Å (RMSD ${rel.heavyRmsdA.toFixed(2)} Å)` : null,
        s.looksLikePlddt && Number.isFinite(s.meanBfactor) && !rel ? `pLDDT ${s.meanBfactor.toFixed(1)}` : null,
      ].filter(Boolean);
  byId('design-banner-meta').textContent = parts.join(' · ');

  const relaxBtn = byId('banner-relax-complex');
  const solvBtn = byId('banner-solvate-ions');
  const mdBtn = byId('banner-run-md');

  relaxBtn.textContent = audit.isRelaxed ? 'Relaxed' : 'Relax complex';
  relaxBtn.className = 'design-pill' + (!audit.isRelaxed && !solv ? ' primary' : audit.isRelaxed ? ' done' : '');
  relaxBtn.title = audit.isRelaxed && rel
    ? `Fmax ${rel.initialFmax.toFixed(2)} → ${rel.finalFmax.toFixed(2)} eV/Å · heavy RMSD ${rel.heavyRmsdA.toFixed(2)} Å`
    : 'Relax complex geometry (L-BFGS) before solvation or MD';

  const solvDirty = isSolvationDirty(audit);
  const mdTemp = audit.mdPrefs?.temperature ?? 300;
  solvBtn.textContent = solv ? (solvDirty ? 'Re-solvate' : 'Solvated') : 'Solvate & ions';
  solvBtn.className = 'design-pill' + ((audit.isRelaxed && !solv) || solvDirty ? ' primary' : solv ? ' done' : '');
  solvBtn.title = solv && !solvDirty
    ? formatSolvationMeta(solv)
    : 'Build periodic water box with neutralizing ions and relax solvent clashes on GPU';

  mdBtn.textContent = 'Run NPT MD';
  mdBtn.className = 'design-pill' + (solv && !solvDirty ? ' primary' : '');
  mdBtn.title = solv && !solvDirty
    ? `Start ${mdTemp} K periodic NPT molecular dynamics in explicit water (Q = 0 e)`
    : solvDirty
      ? `Rebuild water box with updated settings and start ${mdTemp} K periodic NPT MD`
      : `Solvate with neutralizing ions and start ${mdTemp} K periodic NPT molecular dynamics`;
}

function defaultAuditMdPrefs() {
  return { temperature: 300, steps: 5000, pressure: 1.0, timestep: 1.0, model: 'so3lr-tauri-m' };
}

function updatePrepMdMeta(stepsVal, dtVal = byId('md-dt')?.valueAsNumber) {
  const meta = byId('prep-md-meta');
  if (!meta) return;
  const dt = Number.isFinite(dtVal) && dtVal >= 0.05 && dtVal <= 1.5 ? dtVal : 1.0;
  const steps = Number(stepsVal);
  const dur = Number.isFinite(steps) && steps > 0 ? formatTime(steps * dt) : '—';
  meta.textContent = `${dur} · ${dt} fs`;
}

function writeAuditMdPrefsToSetup(prefs, { forceNpt = false } = {}) {
  if (forceNpt) {
    byId('method').value = 'md';
    byId('md-ensemble').value = 'npt';
  }
  byId('md-temp').value = String(prefs.temperature);
  byId('md-steps').value = String(prefs.steps);
  byId('md-pressure').value = String(prefs.pressure);
  byId('md-dt').value = String(prefs.timestep ?? 1.0);
  const radio = document.querySelector(`input[name=potential][value="${prefs.model}"]`);
  if (radio) radio.checked = true;
  configureMethod();
  updateAction();
}

function syncPrepMdControls(audit, { fromMain = false } = {}) {
  if (!audit) return;
  if (!audit.mdPrefs) audit.mdPrefs = defaultAuditMdPrefs();
  if (fromMain && audit.solvatedStructure && molecule === audit.solvatedStructure) {
    const t = byId('md-temp')?.valueAsNumber;
    const st = byId('md-steps')?.valueAsNumber;
    const pr = byId('md-pressure')?.valueAsNumber;
    const dt = byId('md-dt')?.valueAsNumber;
    const m = document.querySelector('input[name=potential]:checked')?.value;
    if (Number.isFinite(t) && t >= 1 && t <= 2000) audit.mdPrefs.temperature = t;
    if (Number.isFinite(st) && Math.round(st) >= 1 && Math.round(st) <= 1000000) audit.mdPrefs.steps = Math.round(st);
    if (Number.isFinite(pr) && pr >= -1000 && pr <= 50000) audit.mdPrefs.pressure = pr;
    if (Number.isFinite(dt) && dt >= 0.05 && dt <= 1.5) audit.mdPrefs.timestep = dt;
    if (m) audit.mdPrefs.model = m;
  }
  const p = audit.mdPrefs;
  const tEl = byId('prep-md-temp');
  const sEl = byId('prep-md-steps');
  const pEl = byId('prep-md-pressure');
  if (tEl && document.activeElement !== tEl) tEl.value = String(p.temperature);
  if (sEl && document.activeElement !== sEl) sEl.value = String(p.steps);
  if (pEl && document.activeElement !== pEl) pEl.value = String(p.pressure);
  for (const btn of document.querySelectorAll('[data-prep-model]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.prepModel === p.model));
  }
  updatePrepMdMeta(p.steps, p.timestep);
}

function applyPrepMdToMain(audit) {
  if (!audit) return;
  if (!audit.mdPrefs) audit.mdPrefs = defaultAuditMdPrefs();
  const t = byId('prep-md-temp')?.valueAsNumber;
  const st = byId('prep-md-steps')?.valueAsNumber;
  const pr = byId('prep-md-pressure')?.valueAsNumber;
  if (Number.isFinite(t) && t >= 1 && t <= 2000) audit.mdPrefs.temperature = t;
  if (Number.isFinite(st) && Math.round(st) >= 1 && Math.round(st) <= 1000000) audit.mdPrefs.steps = Math.round(st);
  if (Number.isFinite(pr) && pr >= -1000 && pr <= 50000) audit.mdPrefs.pressure = pr;
  updatePrepMdMeta(byId('prep-md-steps')?.value, audit.mdPrefs.timestep);
  if (audit.solvatedStructure && molecule === audit.solvatedStructure) {
    writeAuditMdPrefsToSetup(audit.mdPrefs);
  }
  renderDesignBanner(audit);
}

function setPrepStatus(text, busy = false) {
  const el = byId('design-audit-hrelax-status');
  if (!el) return;
  el.setAttribute('aria-live', busy ? 'off' : 'polite');
  el.textContent = text;
  el.classList.toggle('is-busy', Boolean(busy));
}

function isSolvationDirty(audit) {
  if (!audit?.solvatedStructure || !audit.solvationParams) return false;
  const pad = Number(byId('audit-solvate-pad')?.value) || 5.5;
  const salt = Number(byId('audit-solvate-salt')?.value) || 0;
  return Math.abs(audit.solvationParams.paddingA - pad) > 1e-6
    || Math.abs(audit.solvationParams.saltMolarity - salt) > 1e-6;
}

function renderDesignAuditReport(audit, statusMsg = null) {
  const report = byId('design-audit-report');
  const grid = byId('design-audit-summary');
  const subtitleEl = byId('design-audit-subtitle');
  if (!audit) { report.hidden = true; return; }
  report.hidden = false;
  const s = audit.summary;
  const solv = audit.solvatedStructure?.solvation ?? null;
  const rel = audit.relaxReport;
  const pHVal = Number.isFinite(audit.pH) ? audit.pH : (Number(byId('audit-ph').value) || 7.4);
  if (subtitleEl) {
    subtitleEl.textContent = [audit.displayName || s.name, s.format].filter(Boolean).join(' · ');
  }
  const statBox = (label, val, detail) => {
    const d = node('div', undefined, 'audit-stat');
    d.append(node('small', label), node('strong', val));
    if (detail) d.append(node('span', detail));
    return d;
  };
  const cb = s.chargeBreakdown;
  const qParts = [
    s.chainCount ? `Prot ${cb.protein > 0 ? '+' : ''}${cb.protein}` : null,
    s.nucleicCount ? `Nucleic ${cb.nucleic > 0 ? '+' : ''}${cb.nucleic}` : null,
    s.ligandCount ? `Lig ${cb.ligands > 0 ? '+' : ''}${cb.ligands}` : null,
    s.ionCount ? `Ions ${cb.ions > 0 ? '+' : ''}${cb.ions}` : null,
  ].filter(Boolean);
  const cofactors = [
    formatIonSummary(s.ionReports),
    s.waterCount ? `${s.waterCount} H₂O` : null,
  ].filter(Boolean).join(' · ');
  const chainDetail = [
    s.internalBreakCount ? `${s.internalBreakCount} break${s.internalBreakCount > 1 ? 's' : ''}` : null,
    s.disulfideBonds?.length ? `${s.disulfideBonds.length} S–S` : null,
  ].filter(Boolean).join(' · ');
  const polyVal = s.chainCount && s.nucleicCount
    ? `${s.totalResidues} res · ${s.nucleicCount} nt`
    : s.nucleicCount
      ? `${s.nucleicCount} nt`
      : s.chainCount > 1
        ? `${s.chainCount} chains · ${s.totalResidues} res`
        : `${s.totalResidues} res`;
  const clashNote = s.geometryAudit?.minDistA && s.geometryAudit.minDistA < 0.75
    ? `clash ${s.geometryAudit.minDistA.toFixed(2)} Å`
    : null;
  const protDetail = [
    `${s.totalAtoms.toLocaleString()} atoms`,
    `pH ${pHVal}`,
    clashNote,
  ].filter(Boolean).join(' · ');

  const cards = [
    statBox('Structure', polyVal, chainDetail),
  ];
  if (s.ligandCount || cofactors) {
    const ligAtoms = s.ligandReports.reduce((n, l) => n + (l.atoms || 0), 0);
    cards.push(statBox(
      s.ligandCount ? (cofactors ? 'Ligand & cofactors' : 'Ligand') : 'Cofactors',
      s.ligandCount ? s.ligandReports.map((l) => ligandDisplayLabel(l, audit)).join(', ') : cofactors,
      s.ligandCount ? [`${ligAtoms} atoms`, cofactors || null].filter(Boolean).join(' · ') : '',
    ));
  }
  cards.push(statBox(
    'Protonation',
    s.addedHCount > 0 ? `+${s.addedHCount} H` : `${s.totalAtoms.toLocaleString()} atoms`,
    s.addedHCount > 0 ? protDetail : `Explicit H · pH ${pHVal}`,
  ));
  cards.push(statBox(
    solv ? 'Water box' : 'Charge',
    solv
      ? `${audit.solvatedStructure.elements.length.toLocaleString()} atoms · Q = ${solv.totalCharge > 0 ? '+' : ''}${solv.totalCharge} e`
      : `${s.charge > 0 ? '+' : ''}${s.charge} e${s.multiplicity > 1 ? ` · 2S+1=${s.multiplicity}` : ''}`,
    solv ? formatSolvationMeta(solv, { includeCharge: false }) : (qParts.length >= 2 ? qParts.join(' · ') : ''),
  ));
  if (rel) {
    const metalTxt = formatMetalDeltaBrief(rel.metalBefore, rel.metalAfter, 2);
    cards.push(statBox(
      'Relaxation',
      `${rel.initialFmax.toFixed(1)} → ${rel.finalFmax.toFixed(2)} eV/Å`,
      `RMSD ${rel.heavyRmsdA.toFixed(2)} Å${metalTxt ? ' · ' + metalTxt : ''}`,
    ));
  } else if (s.metalCoordinations?.length) {
    cards.push(statBox(
      'Metal sites',
      `${s.metalCoordinations.length} donor${s.metalCoordinations.length === 1 ? '' : 's'}`,
      formatMetalDeltaBrief(s.metalCoordinations, null, 2),
    ));
  } else if (s.looksLikePlddt && Number.isFinite(s.meanBfactor)) {
    cards.push(statBox('Confidence', `pLDDT ${s.meanBfactor.toFixed(1)}`, ''));
  }
  grid.dataset.count = String(cards.length);
  grid.replaceChildren(...cards);
  if (statusMsg !== null) audit.lastStatus = statusMsg;
  setPrepStatus(audit.lastStatus || '', false);

  syncPrepMdControls(audit, { fromMain: true });

  const solvDirty = isSolvationDirty(audit);
  const relaxBtn = byId('audit-relax-complex');
  const solvBtn = byId('audit-solvate-ions');
  const mdBtn = byId('audit-run-md');
  const mdHint = byId('prep-md-hint');
  relaxBtn.textContent = audit.isRelaxed ? 'Re-relax complex' : 'Relax complex';
  relaxBtn.className = (!audit.isRelaxed && !solv) ? 'action prep-inline-btn' : 'outline prep-inline-btn';
  solvBtn.textContent = solv ? (solvDirty ? 'Apply & re-solvate' : 'Re-solvate & ions') : 'Solvate & ions';
  solvBtn.className = ((audit.isRelaxed && !solv) || solvDirty) ? 'action prep-full-btn' : 'outline prep-full-btn';
  mdBtn.disabled = working;
  mdBtn.className = (solv && !solvDirty) ? 'action' : 'outline';
  if (mdHint) {
    mdHint.textContent = !solv
      ? 'Solvates with the box settings above and starts NPT MD.'
      : solvDirty
        ? 'Rebuilds the water box with updated settings and starts NPT MD.'
        : 'Switches to the Run panel and starts NPT dynamics.';
  }
  renderDesignBanner(audit);
}

async function openDesignAuditWithText(text, filename, { openPanel = false, autoRelax = null, displayName = null, ligandLabel = null, presetId = null, mdPrefs = null } = {}) {
  const errEl = byId('design-audit-error');
  errEl.hidden = true;
  const keepOpen = openPanel || isDesignPanelOpen();
  try {
    const { prepareDesignAudit } = await loadRfd4();
    const rawPh = byId('audit-ph').valueAsNumber;
    const pH = Number.isFinite(rawPh) ? Math.min(13, Math.max(1, rawPh)) : 7.4;
    byId('audit-ph').value = String(pH);
    const t0 = performance.now();
    const audit = prepareDesignAudit(text, filename, { pH, displayName });
    if (ligandLabel) audit.ligandLabel = ligandLabel;
    if (presetId) audit.presetId = presetId;
    audit.mdPrefs = mdPrefs ? { ...defaultAuditMdPrefs(), ...mdPrefs } : defaultAuditMdPrefs();
    audit.lastStatus = '';
    const dtMs = performance.now() - t0;
    const unsolv = audit.unsolvatedStructure;
    activeDesignAudit = audit;
    loadMolecule(audit.structure, { task: 'md', charge: audit.structure.charge, multiplicity: audit.structure.multiplicity }, { preselect: false, keepDesignBanner: true });
    if (keepOpen) setDesignPanelOpen(true);
    else renderDesignAuditReport(audit, '');

    const wantRelax = autoRelax ?? true;
    if (wantRelax && audit.structure.elements.length > atomLimits.browser && gpuUsable === null && browserForces === 'webgpu') {
      probeGPU();
      await gpuProbe?.catch?.(() => {});
    }
    const maxAtoms = gpuUsable === true ? atomLimits.gpu : atomLimits.browser;
    const hRelaxStale = () => activeDesignAudit !== audit || Boolean(audit.solvatedStructure) || audit.isRelaxed || working;
    if (wantRelax && !hRelaxStale() && audit.summary.addedHCount > 0 && Math.abs(audit.structure.charge) <= 10 && audit.structure.elements.length <= maxAtoms) {
      setPrepStatus('Relaxing added hydrogens (heavy atoms fixed)…', true);
      byId('view-status').hidden = false;
      byId('view-status').textContent = `Protonated (+${audit.summary.addedHCount} H) · relaxing hydrogens…`;
      try {
        const hRes = await runConstrainedHRelax(unsolv, {
          model: 'so3lr-tauri-s',
          steps: 18,
          fmax: 0.06,
          onProgress: (p) => {
            if (hRelaxStale()) return;
            const msg = `H-relax step ${p.step}/${p.total} · fmax(H) = ${p.fmaxH.toFixed(2)} eV/Å`;
            setPrepStatus(msg, true);
            if (molecule === unsolv) {
              byId('view-status').hidden = false;
              byId('view-status').textContent = msg;
              if (p.coordinates) scene.positions(visiblePositions(molecule, p.coordinates, molecule.cell));
            }
          },
        });
        if (hRelaxStale()) return false;
        unsolv.coordinates = hRes.coordinates;
        if (hRes.partial_charges) audit.solutePartialCharges = hRes.partial_charges;
        if (audit.primaryLigand?.indices?.length) {
          audit.primaryLigand.structure.coordinates = audit.primaryLigand.indices.map((idx) => [...hRes.coordinates[idx]]);
        }
        if (molecule === unsolv) {
          molecule.coordinates = hRes.coordinates;
          scene.positions(visiblePositions(molecule, hRes.coordinates, molecule.cell));
          byId('view-status').hidden = true;
        }
        audit.hRelaxResult = hRes;
        const hEntry = buildRelaxResultEntry(unsolv, hRes, {
          model: 'so3lr-tauri-s',
          fmax: 0.06,
          provenance: 'Hydrogen relaxation',
          includeForces: false,
        });
        if (hEntry) {
          journal.unshift(hEntry);
          while (journal.length > 18) journal.pop();
        }
        const heavyNote = Number.isFinite(hRes.finalFmaxAll) && hRes.finalFmaxAll > 5.0
          ? ` · heavy Fmax ${hRes.finalFmaxAll.toFixed(1)} eV/Å`
          : '';
        renderDesignAuditReport(
          audit,
          `H-relaxed (${formatElapsed(hRes.elapsed_s)} · Fmax(H) ${hRes.fmaxH.toFixed(2)} eV/Å${heavyNote}).`,
        );
      } catch (hErr) {
        if (!hRelaxStale()) {
          if (molecule === unsolv) byId('view-status').hidden = true;
          renderDesignAuditReport(audit, `H-relax skipped: ${hErr.message}.`);
        }
      }
    }
    if (activeDesignAudit !== audit) return false;
    flash(`Prepared ${audit.summary.name} in ${dtMs.toFixed(0)} ms (+${audit.summary.addedHCount} H, Q = ${audit.summary.charge > 0 ? '+' : ''}${audit.summary.charge} e).`);
    return true;
  } catch (error) {
    if (keepOpen) {
      errEl.hidden = false;
      errEl.textContent = error.message;
    }
    return false;
  }
}

async function runAuditRelaxComplex() {
  if (working && !runPaused) { flash('Wait for the active calculation to finish first.'); return; }
  await abortPausedRunIfNeeded();
  if (!activeDesignAudit) { flash('Open a biomolecular design first.'); return; }
  if (working) { flash('Wait for the active calculation to finish first.'); return; }
  const audit = activeDesignAudit;
  const target = audit.solvatedStructure ?? audit.unsolvatedStructure;
  if (target.elements.length > atomLimits.browser && gpuUsable === null && browserForces === 'webgpu') {
    probeGPU();
    await gpuProbe?.catch?.(() => {});
  }
  if (working || activeDesignAudit !== audit) return;
  const maxAtoms = gpuUsable === true ? atomLimits.gpu : atomLimits.browser;
  if (target.elements.length > maxAtoms) {
    flash(`Complex has ${target.elements.length.toLocaleString()} atoms — WebGPU is required above ${atomLimits.browser} atoms.`);
    return;
  }
  if (molecule !== target) {
    loadMolecule(target, { task: 'relax', charge: target.charge, multiplicity: target.multiplicity }, { preselect: false, keepDesignBanner: true });
  }
  lock(true);
  byId('action').textContent = 'Relaxing complex…';
  byId('view-status').hidden = false;
  byId('view-status').textContent = 'Relaxing complex geometry (L-BFGS)…';
  byId('engine-note').textContent = 'Running GPU L-BFGS relaxation…';
  setPrepStatus('Relaxing complex geometry (L-BFGS)…', true);
  let panelStatus = null;
  try {
    const model = document.querySelector('input[name=potential]:checked')?.value || 'so3lr-tauri-s';
    const refCoords = target === audit.unsolvatedStructure ? audit.rawCoordinates : target.coordinates;
    const res = await runDesignRelax(target, {
      model,
      steps: 40,
      fmax: 0.05,
      referenceCoords: refCoords,
      onProgress: (p) => {
        const msg = `Relax Complex · Step ${p.step}/${p.total} · ΔE ${p.deltaE_kcal.toFixed(1)} kcal/mol · Fmax ${p.fmax.toFixed(2)} eV/Å`;
        byId('view-status').textContent = msg;
        byId('engine-note').textContent = `Step ${p.step}/${p.total} · Fmax ${p.fmax.toFixed(2)} eV/Å`;
        setPrepStatus(msg, true);
        if (molecule === target && p.coordinates) {
          scene.positions(visiblePositions(molecule, p.coordinates, molecule.cell));
        }
      },
    });
    target.coordinates = res.coordinates;
    if (target === audit.solvatedStructure) {
      const nSol = audit.unsolvatedStructure.elements.length;
      audit.unsolvatedStructure.coordinates = res.coordinates.slice(0, nSol).map((p) => [...p]);
    } else if (res.partial_charges) {
      audit.solutePartialCharges = res.partial_charges;
    }
    if (audit.primaryLigand?.indices?.length) {
      audit.primaryLigand.structure.coordinates = audit.primaryLigand.indices.map((idx) => [...audit.unsolvatedStructure.coordinates[idx]]);
    }
    audit.isRelaxed = true;
    audit.relaxReport = res;
    if (molecule === target) {
      molecule.coordinates = res.coordinates;
      scene.positions(visiblePositions(molecule, res.coordinates, molecule.cell));
    }
    const relaxEntry = buildRelaxResultEntry(target, res, {
      model,
      fmax: 0.05,
      provenance: 'Complex relaxation',
    });
    if (relaxEntry && molecule === target) {
      addResult(relaxEntry);
      byId('view-status').hidden = false;
    }
    const metalTxt = formatMetalDeltaBrief(res.metalBefore, res.metalAfter, 3);
    const summaryLine = `Relaxed in ${res.stepsRun} steps (${formatElapsed(res.elapsed_s)}): Fmax ${res.initialFmax.toFixed(1)} → ${res.finalFmax.toFixed(2)} eV/Å · heavy RMSD ${res.heavyRmsdA.toFixed(2)} Å${metalTxt ? ' · ' + metalTxt : ''}.`;
    byId('view-status').textContent = summaryLine;
    panelStatus = `Relaxed in ${res.stepsRun} steps (${formatElapsed(res.elapsed_s)}).`;
    flash(summaryLine);
    announce(summaryLine);
  } catch (e) {
    byId('view-status').hidden = true;
    byId('view-status').textContent = '';
    panelStatus = `Relaxation failed: ${e.message}`;
    showError(e);
    flash(e.message);
  } finally {
    lock(false);
    if (activeDesignAudit === audit) renderDesignAuditReport(audit, panelStatus);
  }
}

async function runAuditSolvateAndIons() {
  if (working && !runPaused) { flash('Wait for the active calculation to finish first.'); return; }
  await abortPausedRunIfNeeded();
  if (!activeDesignAudit) { flash('Open a biomolecular design first.'); return; }
  if (working) { flash('Wait for the active calculation to finish first.'); return; }
  const audit = activeDesignAudit;
  const unsolv = audit.unsolvatedStructure;
  const paddingA = Number(byId('audit-solvate-pad')?.value) || 5.5;
  const saltMolarity = Number(byId('audit-solvate-salt')?.value) || 0;
  const needsIons = (unsolv.charge ?? 0) !== 0 || saltMolarity > 0;

  lock(true);
  byId('action').textContent = 'Solvating…';
  byId('view-status').hidden = false;
  byId('view-status').textContent = 'Building PCA-aligned water box & counter-ions…';
  byId('engine-note').textContent = 'Loading equilibrated water box…';
  setPrepStatus('Building periodic water box & neutralizing ions…', true);
  let panelStatus = null;

  try {
    if (gpuUsable === null && browserForces === 'webgpu') {
      probeGPU();
      await gpuProbe?.catch?.(() => {});
    }
    let partialCharges = audit.solutePartialCharges;
    if (needsIons && (!partialCharges || partialCharges.length !== unsolv.elements.length)) {
      const maxAtoms = gpuUsable === true ? atomLimits.gpu : atomLimits.browser;
      if (Math.abs(unsolv.charge ?? 0) <= 10 && unsolv.elements.length <= maxAtoms) {
        try {
          byId('engine-note').textContent = 'Probing SO3LR electrostatic potential for counter-ions…';
          setPrepStatus('Probing SO3LR electrostatic potential for counter-ions…', true);
          const probe = await runDesignRelax(unsolv, { model: 'so3lr-tauri-s', steps: 0 });
          if (probe.partial_charges?.length === unsolv.elements.length) {
            partialCharges = probe.partial_charges;
            audit.solutePartialCharges = partialCharges;
          }
        } catch {}
      }
    }

    const { solvateStructure } = await loadSolvate();
    const shortLabel = audit.displayName?.length <= 24 ? audit.displayName : (audit.primaryLigand ? 'Active-site complex' : 'Protein');
    const solvated = await solvateStructure(unsolv, {
      paddingA,
      saltMolarity,
      partialCharges,
      focusLabel: shortLabel,
    });
    audit.solvatedStructure = solvated;
    audit.solvationParams = { paddingA, saltMolarity };
    audit.structure = solvated;
    const prefs = audit.mdPrefs || defaultAuditMdPrefs();

    loadMolecule(solvated, {
      task: 'md',
      model: prefs.model,
      ensemble: 'npt',
      pressure: prefs.pressure,
      temperature: prefs.temperature,
      timestep: prefs.timestep ?? 1.0,
      steps: prefs.steps,
      charge: 0,
      multiplicity: 1,
    }, { preselect: false, keepDesignBanner: true });
    // loadMolecule runs configureMethod(), which re-enables #setup fields; keep controls locked during GPU solvent relax.
    lock(true);
    if (byId('color-mode').value !== 'auto' && !PHYSICS_COLOR_MODES.has(byId('color-mode').value)) {
      byId('color-mode').value = 'auto';
      showStyle();
    }

    const sInfo = solvated.solvation;
    const boxSummary = formatSolvationMeta(sInfo);
    const elecTag = sInfo.electrostaticGuided ? ' (electrostatic-guided ions)' : '';
    let finalMsg = `Solvated: ${boxSummary}${elecTag}.`;
    panelStatus = '';

    if (gpuUsable !== false && solvated.elements.length <= atomLimits.gpu && solvated.charge === 0 && solvated.multiplicity === 1) {
      try {
        byId('action').textContent = 'Relaxing solvent…';
        byId('view-status').hidden = false;
        byId('view-status').textContent = `Solvated (${boxSummary}) · relaxing solvent & interface on GPU…`;
        setPrepStatus(`Relaxing solvent & interface on GPU (${solvated.elements.length.toLocaleString()} atoms)…`, true);
        const relRes = await runDesignRelax(solvated, {
          model: 'so3lr-tauri-s',
          constrainedSteps: 15,
          fixedMask: sInfo.soluteHeavyFixedMask,
          steps: 15,
          fmax: 0.15,
          onProgress: (p) => {
            const phaseTxt = p.phase === 'constrained' ? 'Solvent relax' : 'All-atom polish';
            const msg = `${phaseTxt} ${p.step}/${p.total} · Fmax ${p.fmax.toFixed(2)} eV/Å`;
            byId('view-status').textContent = msg;
            byId('engine-note').textContent = msg;
            setPrepStatus(msg, true);
            if (molecule === solvated && p.coordinates) {
              scene.positions(visiblePositions(molecule, p.coordinates, molecule.cell));
            }
          },
        });
        solvated.coordinates = relRes.coordinates;
        const nSol = unsolv.elements.length;
        unsolv.coordinates = relRes.coordinates.slice(0, nSol).map((p) => [...p]);
        if (audit.primaryLigand?.indices?.length) {
          audit.primaryLigand.structure.coordinates = audit.primaryLigand.indices.map((idx) => [...unsolv.coordinates[idx]]);
        }
        audit.isRelaxed = true;
        if (!audit.relaxReport) audit.relaxReport = relRes;
        audit.solvationReport = relRes;
        if (molecule === solvated) {
          molecule.coordinates = relRes.coordinates;
          scene.positions(visiblePositions(molecule, relRes.coordinates, molecule.cell));
        }
        const solvRelaxEntry = buildRelaxResultEntry(solvated, relRes, {
          model: 'so3lr-tauri-s',
          fmax: 0.15,
          provenance: 'Solvent & interface relaxation',
        });
        if (solvRelaxEntry && molecule === solvated) {
          addResult(solvRelaxEntry);
        }
        finalMsg = `Solvated & relaxed (${relRes.stepsRun} GPU steps in ${formatElapsed(relRes.elapsed_s)}): ${boxSummary} · Fmax ${relRes.initialFmax.toFixed(1)} → ${relRes.finalFmax.toFixed(2)} eV/Å${elecTag}.`;
        panelStatus = `Solvent relaxed (${relRes.stepsRun} steps, ${formatElapsed(relRes.elapsed_s)} · Fmax ${relRes.initialFmax.toFixed(1)} → ${relRes.finalFmax.toFixed(2)} eV/Å).`;
      } catch (relErr) {
        finalMsg = `Solvated: ${boxSummary}${elecTag} (GPU solvent relax skipped: ${relErr.message}).`;
        panelStatus = `Solvent relax skipped: ${relErr.message}.`;
      }
    }
    byId('view-status').hidden = true;
    byId('view-status').textContent = '';
    flash(finalMsg);
    announce(finalMsg);
  } catch (e) {
    byId('view-status').hidden = true;
    byId('view-status').textContent = '';
    panelStatus = `Solvation failed: ${e.message}`;
    showError(e);
    flash(e.message);
  } finally {
    lock(false);
    if (activeDesignAudit === audit) renderDesignAuditReport(audit, panelStatus);
  }
}

let nptLaunchBusy = false;
async function loadDesignForNptMd() {
  if (nptLaunchBusy || (working && !runPaused)) {
    flash('Wait for the active calculation to finish first.');
    return;
  }
  nptLaunchBusy = true;
  try {
    await abortPausedRunIfNeeded();
    if (working) { flash('Wait for the active calculation to finish first.'); return; }
    const audit = activeDesignAudit;
    if (!audit) return;
    if (isDesignPanelOpen()) {
      for (const id of ['prep-md-temp', 'prep-md-steps', 'prep-md-pressure']) {
        const inp = byId(id);
        if (inp && !inp.reportValidity()) return;
      }
      applyPrepMdToMain(audit);
    } else if (audit.solvatedStructure && molecule === audit.solvatedStructure) {
      if (byId('viewer').classList.contains('expanded')) expand(false);
      syncAnalysisDisclosure({ expand: false });
      setSidebarCollapsed(false);
      byId('method').value = 'md';
      byId('md-ensemble').value = 'npt';
      configureMethod();
      updateAction();
      for (const id of ['md-temp', 'md-steps', 'md-pressure', 'md-dt']) {
        const inp = byId(id);
        if (inp && !inp.disabled && !inp.reportValidity()) return;
      }
      syncPrepMdControls(audit, { fromMain: true });
    }
    const prefs = audit.mdPrefs || defaultAuditMdPrefs();
    setDesignPanelOpen(false);
    if (!audit.solvatedStructure || isSolvationDirty(audit)) {
      await runAuditSolvateAndIons();
    }
    if (working || activeDesignAudit !== audit) return;
    const solv = audit.solvatedStructure;
    if (!solv) return;
    if (gpuUsable === null && browserForces === 'webgpu') {
      probeGPU();
      await gpuProbe?.catch?.(() => {});
    }
    if (working || activeDesignAudit !== audit) return;
    if (byId('viewer').classList.contains('expanded')) expand(false);
    if (molecule !== solv) {
      loadMolecule(solv, {
        task: 'md',
        model: prefs.model,
        ensemble: 'npt',
        pressure: prefs.pressure,
        temperature: prefs.temperature,
        timestep: prefs.timestep ?? 1.0,
        steps: prefs.steps,
        charge: 0,
        multiplicity: 1,
      }, { preselect: false, keepDesignBanner: true });
    } else {
      writeAuditMdPrefsToSetup(prefs, { forceNpt: true });
    }
    syncAnalysisDisclosure({ expand: false });
    setSidebarCollapsed(false);
    if (!canCalculate(solv, 'md')) {
      flash(largeNote(solv));
      const fallback = [!byId('local-guide').hidden && byId('local-guide'), !byId('python').hidden && byId('python')].find(Boolean);
      fallback?.focus();
      return;
    }
    if (!byId('setup').reportValidity()) return;
    byId('setup').requestSubmit(byId('action'));
  } finally {
    nptLaunchBusy = false;
  }
}

async function selectRfd4PresetById(presetId) {
  await abortPausedRunIfNeeded();
  const { loadRfd4Preset } = await loadRfd4();
  const preset = await loadRfd4Preset(presetId);
  await openDesignAuditWithText(preset.text, preset.filename, {
    displayName: preset.displayName,
    ligandLabel: preset.ligandLabel,
    presetId: preset.id,
  });
}

byId('audit-ph').onchange = () => {
  if (working) return;
  if (activeDesignAudit?.rawText) {
    openDesignAuditWithText(activeDesignAudit.rawText, activeDesignAudit.filename, {
      openPanel: true,
      autoRelax: false,
      displayName: activeDesignAudit.displayName,
      ligandLabel: activeDesignAudit.ligandLabel,
      presetId: activeDesignAudit.presetId ?? null,
      mdPrefs: activeDesignAudit.mdPrefs ?? null,
    });
  }
};
byId('audit-solvate-pad').onchange = () => {
  if (activeDesignAudit) renderDesignAuditReport(activeDesignAudit);
};
byId('audit-solvate-salt').onchange = () => {
  if (activeDesignAudit) renderDesignAuditReport(activeDesignAudit);
};
for (const id of ['prep-md-temp', 'prep-md-steps', 'prep-md-pressure']) {
  byId(id).oninput = () => {
    if (activeDesignAudit) applyPrepMdToMain(activeDesignAudit);
    else updatePrepMdMeta(byId('prep-md-steps')?.value);
  };
}
document.querySelectorAll('[data-prep-model]').forEach((btn) => {
  btn.onclick = () => {
    if (!activeDesignAudit) return;
    if (!activeDesignAudit.mdPrefs) activeDesignAudit.mdPrefs = defaultAuditMdPrefs();
    activeDesignAudit.mdPrefs.model = btn.dataset.prepModel;
    for (const b of document.querySelectorAll('[data-prep-model]')) {
      b.setAttribute('aria-pressed', String(b === btn));
    }
    applyPrepMdToMain(activeDesignAudit);
    if (activeDesignAudit.solvatedStructure && molecule === activeDesignAudit.solvatedStructure) {
      onPhysicsParamChange(true);
    }
  };
});
byId('audit-relax-complex').onclick = runAuditRelaxComplex;
byId('audit-solvate-ions').onclick = runAuditSolvateAndIons;
byId('audit-run-md').onclick = loadDesignForNptMd;
byId('banner-relax-complex').onclick = runAuditRelaxComplex;
byId('banner-solvate-ions').onclick = runAuditSolvateAndIons;
byId('banner-run-md').onclick = loadDesignForNptMd;
byId('banner-reopen-audit').onclick = () => {
  if (!activeDesignAudit) return;
  setDesignPanelOpen(!isDesignPanelOpen());
};
document.querySelectorAll('[data-taut-preset]').forEach((btn) => {
  btn.onclick = () => {
    byId('conf-tautomers').value = btn.dataset.tautPreset === 'pyridone'
      ? 'O=c1cccc[nH]1\nOc1ccccn1'
      : 'CC(=O)CC(=O)C\nCC(=O)C=C(C)O';
    byId('job-error').hidden = true;
    configureMethod();
    updateAction();
  };
});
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
  await abortPausedRunIfNeeded();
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
  byId('job-error').hidden=true;
  if(activeMdRunId!=null){
    if(event.target.id==='md-temp'){
      const t=byId('md-temp').valueAsNumber;
      if(Number.isFinite(t) && t>=1 && t<=2000) pushLiveParams({temperature:t});
      return;
    }
    if(event.target.id==='multiplicity' && !molecule.cell){
      syncAdvancedSummary();
      const m=byId('multiplicity').valueAsNumber;
      const q=Number.isInteger(byId('charge').valueAsNumber)?byId('charge').valueAsNumber:(molecule.charge??0);
      const defM=defaultMultiplicity(molecule.elements,q);
      if(Number.isInteger(m) && m>=1 && m<=11 && m-1<=electronCount(molecule.elements,q) && ((m-defM)&1)===0) pushLiveParams({multiplicity:m});
      return;
    }
  }
  configureMethod();updateAction();
  if(!activeMdRunId){
    if(event.target.id==='md-temp' && Number.isFinite(byId('md-temp').valueAsNumber)){
      liveLabBase.temperature=liveLabParams.temperature=byId('md-temp').valueAsNumber;
      syncLiveLabUi(false);
    }else if(event.target.id==='charge' || event.target.id==='multiplicity'){
      const multVal=byId('multiplicity').valueAsNumber;
      if(Number.isInteger(multVal) && multVal>=1 && multVal<=11){
        liveLabBase.multiplicity=liveLabParams.multiplicity=molecule.cell?1:multVal;
      }
      syncLiveLabUi(false);
    }
  }
  if(!shown && event.target.id==='md-temp')showSnapshotPreview(molecule);
  if(event.target.id==='charge' || event.target.id==='multiplicity')onPhysicsParamChange(false);
  if(activeDesignAudit && ['md-temp','md-steps','md-pressure','md-dt'].includes(event.target.id))syncPrepMdControls(activeDesignAudit,{fromMain:true});
};
byId('setup').addEventListener('change',event=>{
  if(!molecule)return;
  if(['method','conf-mode','ts-preset','reactivity-mode','mof-target'].includes(event.target.id)){
    if(event.target.id==='method')labTools.onMethodChanged(byId('method').value);
    configureMethod();
    updateAction();
  }
  if(event.target.name==='potential' || event.target.id==='charge' || event.target.id==='multiplicity')onPhysicsParamChange(true);
  if(activeDesignAudit && event.target.name==='potential')syncPrepMdControls(activeDesignAudit,{fromMain:true});
});
byId('setup').addEventListener('invalid', (e) => {
  const det = e.target?.closest?.('details');
  if (det && !det.open) det.open = true;
}, true);
byId('python').onclick=saveScript;
byId('dipole-toggle').onchange=()=>{
  syncDisplayBadge();
  if(shown)changeFrame(+byId('scrub').value,true,'none');
  else applyResolvedPhysics({redraw:true,updateDipole:true});
};
byId('forces-toggle').onchange=()=>{
  syncDisplayBadge();
  scene.setShowForces(byId('forces-toggle').checked);
  renderColorLegend();
  scheduleSnapshotProbe({immediate:true});
};
byId('h-toggle').onchange=()=>{syncDisplayBadge();scene.setShowHydrogens(byId('h-toggle').checked);};
byId('water-toggle').onchange=()=>{syncDisplayBadge();scene.setShowWater(byId('water-toggle').checked);};
byId('hbond-toggle').onchange=()=>{syncDisplayBadge();scene.setShowHBonds(byId('hbond-toggle').checked);};
byId('proton-toggle').onchange=()=>{
  syncDisplayBadge();
  const on=byId('proton-toggle').checked;
  if(!on)byId('proton-label').textContent='H⁺';
  scene.setShowProtons(on);
};
byId('snapshot-png').onclick=async()=>{
  if(!molecule)return;
  const transparent=Boolean(byId('png-transparent')?.checked);
  const resolution=byId('png-resolution')?.value||'2x';
  byId('share-dialog')?.close();
  try{
    const blob=await scene.snapshotPng({transparent,resolution});
    const suffix=[resolution!=='1x'?resolution:'',transparent?'transparent':''].filter(Boolean).join('-');
    const filename=(molecule.id||'so3lr')+(suffix?'-'+suffix:'')+'.png';
    download(filename,blob,'image/png');
    const dims=blob.pixelWidth&&blob.pixelHeight?`${blob.pixelWidth}×${blob.pixelHeight}`:'';
    const note=[dims,transparent?'transparent':''].filter(Boolean).join(' · ');
    const msg=note?`PNG saved (${note}).`:'PNG snapshot downloaded.';
    flash(msg);
    announce(msg);
  }catch(e){flash(e.message);}
};
byId('mode').onchange=()=>{
  const v=byId('mode').value;
  if(backboneModes.has(v) && hasCartoonStructure()){
    preferredBackboneStyle=v;
  }else if(!ribbonOnlyModes.has(v)){
    preferredAtomStyle=v;
  }
  showStyle();
};
byId('color-mode').onchange=()=>{
  applyResolvedPhysics({redraw:false});
  showStyle();
  scheduleSnapshotProbe({immediate:true});
  syncEmbedBar();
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
  for(const el of [byId('top'),document.querySelector('.settings')]){
    if(el)el.inert=open;
  }
  scene.refreshInsets();
  if(wasOpen && !open)btn.focus({preventScroll:true});
}
byId('expand').onclick=()=>expand(!byId('viewer').classList.contains('expanded'));
document.addEventListener('keydown',e=>{
  if(e.key==='Escape' && !document.querySelector('dialog[open]')){
    const pop=byId('display-popover');
    if(pop && !pop.hidden){
      setDisplayMenuOpen(false);return;
    }
    if(isDesignPanelOpen()){
      setDesignPanelOpen(false);return;
    }
    if(!isEmbedMode && analysisExpanded && !e.target?.closest?.('input,select,textarea')){
      syncAnalysisDisclosure({ expand: false });return;
    }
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
    b.onclick=async()=>{byId('journal').close();await abortPausedRunIfNeeded();loadMolecule(entry.structure,liveConfig(entry),{preselect:false});openResult(entry);};entries.append(b);
  }
  byId('journal').showModal();
};
function setImportTab(tab) {
  const isTraj = tab === 'trajectory';
  byId('import-tab-struct').setAttribute('aria-selected', String(!isTraj));
  byId('import-tab-traj').setAttribute('aria-selected', String(isTraj));
  byId('xyz-pane').hidden = isTraj;
  byId('trajectory-tab-pane').hidden = !isTraj;
  byId('import-title').textContent = isTraj ? 'Open trajectory' : 'Open file';
}
byId('import-tab-struct').onclick = () => { setImportTab('structure'); };
byId('import-tab-traj').onclick = () => { setImportTab('trajectory'); };
byId('importer').addEventListener('close', () => trajectoryRequest?.abort());
byId('trajectory-pane').onsubmit=async event=>{
  event.preventDefault();
  await abortPausedRunIfNeeded();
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
    addResult(entry);byId('importer').close();
    byId('trajectory-file').value='';byId('frame-spacing').value='';
    byId('trajectory-analysis').scrollIntoView({block:'nearest',behavior:scrollBehavior()});
  }catch(error){if(error.name!=='AbortError')byId('trajectory-error').textContent=error.message;}
  finally{trajectoryRequest=null;button.disabled=false;button.textContent='Analyze trajectory';}
};
function openStructureInput(tab = 'structure') {
  byId('file-error').textContent='';byId('coordinates').value='';byId('trajectory-error').textContent='';
  byId('trajectory-file').value='';byId('frame-spacing').value='';
  setImportTab(tab);
  byId('importer').showModal();
}
byId('open-file-btn').onclick=()=>openStructureInput('structure');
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
  if(dialog?.id==='importer' && !byId('trajectory-tab-pane').hidden){
    try{const dt=new DataTransfer();dt.items.add(file);byId('trajectory-file').files=dt.files;}catch{}
    return;
  }
  if(dialog && dialog.id!=='importer')dialog.close();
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
  byId('share-hint').textContent = 'Preparing share link…';
  byId('share-dialog').showModal();
  return sharing(async ({ context, link }) => {
    const frames = context.entry.result?.frames?.length ?? 1, info = await link();
    const longWarn = info.bytes > 32768 ? ' · URL is long; prefer the offline HTML report.' : '';
    return frames > 1
      ? `HTML report includes all ${frames.toLocaleString()} frames offline · Share link (${kilobytes(info.bytes)}${info.subsampled ? `, ${info.keptFrames} key frames` : ''})${longWarn}.`
      : `HTML report and share link (${kilobytes(info.bytes)}) ready${longWarn}.`;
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
    flash('HTML report downloaded.');
    return `Downloaded ${context.reportFilename} (${kilobytes(html.length)}, works offline).`;
  });
  button.disabled = false;
};
byId('copy-share-link').onclick = () => sharing(async ({ link }) => {
  const info = await link();
  await copyText(info.url);
  flash('Share link copied to clipboard.');
  return `Copied shareable URL (${kilobytes(info.bytes)}${info.subsampled ? `, ${info.keptFrames}/${info.totalFrames} frames` : ''}).`;
});
byId('copy-embed-code').onclick = () => sharing(async ({ share, link }) => {
  const info = await link();
  await copyText(share.makeEmbedSnippet({ shareUrl: info.url }));
  flash('Embed <iframe> tag copied to clipboard.');
  return 'Copied borderless &embed=1 <iframe> tag for docs, blogs, or slides.';
});
byId('copy-notebook-code').onclick = () => sharing(async ({ context, share, link }) => {
  await copyText(share.makeNotebookSnippet({ reportFilename: context.reportFilename, shareUrl: (await link()).url }));
  flash('Notebook embed snippet copied.');
  return 'Copied JupyterLab / Marimo Python embed snippet to clipboard.';
});
byId('share-open-reel').onclick = () => {
  byId('share-dialog').close();
  openReelDialog();
};

async function restoreSharedDoc(doc) {
  if (!doc?.structure || !doc?.result) return false;
  const v = doc.view ?? {};
  paperOverride = typeof v.paper === 'boolean' ? v.paper : null;
  const vColor = normalizeColorParam(v.color) || 'auto';
  const vStyle = v.style;
  if (vStyle) {
    startupExplicitStyle = vStyle;
    if (backboneModes.has(vStyle)) preferredBackboneStyle = vStyle;
    else if ([...byId('mode').options].some(o => o.value === vStyle)) preferredAtomStyle = vStyle;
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
  if(Number.isFinite(facts?.stars) && byId('repo-stars'))byId('repo-stars').textContent=formatRepoCount(facts.stars);
}
async function refreshRepoFacts(){
  if(!byId('repo-stars'))return;
  let cached=null;
  try{cached=JSON.parse(localStorage.getItem(repoFactsKey));}catch{}
  if(cached)applyRepoFacts(cached);
  if(navigator.webdriver || (cached?.ts && Date.now()-cached.ts<3600_000))return;
  try{
    const repoRes=await fetch('https://api.github.com/repos/general-molecular-simulations/so3lr');
    if(!repoRes.ok)return;
    const repo=await repoRes.json();
    const next={stars:repo.stargazers_count,ts:Date.now()};
    applyRepoFacts(next);
    try{localStorage.setItem(repoFactsKey,JSON.stringify(next));}catch{}
  }catch{}
}

// ---- Live MD Controls (Temperature, Ghost Reference ΔRMSD, Conditional Spin) ------------------
let activeMdRunId = null;
let liveLabPinnedCoords = null;
let liveLabBase = { temperature: 300, multiplicity: 1 };
let liveLabParams = { temperature: 300, multiplicity: 1 };

function hasNonDefaultLiveParams() {
  return liveLabParams.temperature !== liveLabBase.temperature
    || liveLabParams.multiplicity !== liveLabBase.multiplicity;
}

function computeDeltaRmsd(coords, refCoords, elements, cell) {
  if (!coords || !refCoords || coords.length !== refCoords.length || !coords.length) return null;
  const n = coords.length;
  const heavy = [];
  for (let i = 0; i < n; i++) if (elements[i] !== 'H') heavy.push(i);
  const idx = heavy.length >= 3 ? heavy : Array.from({ length: n }, (_, i) => i);
  if (cell) {
    let lat;
    try { lat = lattice(cell); } catch { lat = null; }
    let sum2 = 0;
    for (const i of idx) {
      let dx = coords[i][0] - refCoords[i][0];
      let dy = coords[i][1] - refCoords[i][1];
      let dz = coords[i][2] - refCoords[i][2];
      if (lat) [dx, dy, dz] = lat.cart(lat.fractions([dx, dy, dz]).map(u => u - Math.round(u)));
      sum2 += dx * dx + dy * dy + dz * dz;
    }
    return Math.sqrt(sum2 / idx.length);
  }
  const cA = [0, 0, 0], cB = [0, 0, 0];
  for (const i of idx) {
    for (let k = 0; k < 3; k++) { cA[k] += coords[i][k]; cB[k] += refCoords[i][k]; }
  }
  for (let k = 0; k < 3; k++) { cA[k] /= idx.length; cB[k] /= idx.length; }
  let aligned = coords;
  if (heavy.length >= 3) {
    try { aligned = alignedView(coords, refCoords, elements).positions; } catch {}
  }
  const cAl = [0, 0, 0];
  for (const i of idx) for (let k = 0; k < 3; k++) cAl[k] += aligned[i][k];
  for (let k = 0; k < 3; k++) cAl[k] /= idx.length;
  let sum2 = 0;
  for (const i of idx) {
    const dx = (aligned[i][0] - cAl[0]) - (refCoords[i][0] - cB[0]);
    const dy = (aligned[i][1] - cAl[1]) - (refCoords[i][1] - cB[1]);
    const dz = (aligned[i][2] - cAl[2]) - (refCoords[i][2] - cB[2]);
    sum2 += dx * dx + dy * dy + dz * dz;
  }
  return Math.sqrt(sum2 / idx.length);
}

function updateLiveRmsd(coords, cell) {
  const badge = byId('live-rmsd');
  if (!badge || !liveLabPinnedCoords || !molecule) return;
  const val = computeDeltaRmsd(coords, liveLabPinnedCoords, molecule.elements, cell);
  if (Number.isFinite(val)) {
    badge.hidden = false;
    badge.textContent = 'ΔRMSD ' + val.toFixed(2) + ' Å';
  }
}

function setLiveGhostPinned(want) {
  const btn = byId('live-pin-ghost'), badge = byId('live-rmsd');
  if (!want || !molecule) {
    liveLabPinnedCoords = null;
    scene.setGhostPositions(null);
    if (btn) btn.setAttribute('aria-pressed', 'false');
    if (badge) badge.hidden = true;
    return;
  }
  const snap = activeMdLatestCoords
    ?? (shown?.result?.frames?.length ? shown.result.frames[+byId('scrub').value] : null)
    ?? molecule.coordinates;
  if (!snap?.length) return;
  liveLabPinnedCoords = snap.map(p => [p[0], p[1], p[2]]);
  scene.setGhostPositions(true);
  if (btn) btn.setAttribute('aria-pressed', 'true');
  if (badge) { badge.hidden = false; badge.textContent = 'ΔRMSD 0.00 Å'; }
}

function syncLiveLabUi(running = activeMdRunId != null) {
  const strip = byId('md-live-strip');
  const tempEl = byId('md-temp');
  const multEl = byId('multiplicity');
  const liveActive = Boolean(running && !isEmbedMode);
  if (strip) {
    strip.hidden = !liveActive;
    strip.querySelectorAll('button').forEach((b) => { b.disabled = false; });
    strip.querySelectorAll('[data-temp]').forEach((b) =>
      b.classList.toggle('active', Math.abs(Number(b.dataset.temp) - liveLabParams.temperature) < 0.5),
    );
  }
  if (tempEl) {
    if (liveActive) tempEl.disabled = false;
    tempEl.classList.toggle('is-live', liveActive);
  }
  if (multEl && molecule && !molecule.cell) {
    if (liveActive) multEl.disabled = false;
    multEl.classList.toggle('is-live', liveActive);
  } else if (multEl) {
    multEl.classList.remove('is-live');
  }
}

function resetLiveLabForMolecule(entry, cfg = null) {
  setLiveGhostPinned(false);
  const t0 = cfg?.temperature ?? Number(byId('md-temp')?.value) ?? 300;
  const q0 = cfg?.charge ?? entry?.charge ?? 0;
  const m0 = entry?.cell ? 1 : (cfg?.multiplicity ?? entry?.multiplicity ?? defaultMultiplicity(entry?.elements, q0));
  liveLabBase = { temperature: Number.isFinite(t0) ? t0 : 300, multiplicity: m0 };
  liveLabParams = { temperature: liveLabBase.temperature, multiplicity: m0 };
  syncLiveLabUi(false);
}

function pushLiveParams(patch) {
  if (patch && typeof patch === 'object') {
    liveLabParams = { ...liveLabParams, ...patch };
  }
  syncLiveLabUi(activeMdRunId != null);
  if (activeMdRunId != null && browserWorker) {
    browserWorker.postMessage({ control: 'liveParams', runId: activeMdRunId, params: liveLabParams });
  }
}

byId('live-pin-ghost').onclick = () => setLiveGhostPinned(!liveLabPinnedCoords);
byId('md-live-strip').addEventListener('click', (e) => {
  const btn = e.target.closest('button[data-temp]');
  if (!btn) return;
  const t = Number(btn.dataset.temp);
  byId('md-temp').value = t;
  pushLiveParams({ temperature: t });
});

// ---- Unified Molecule Omnibox & Zero-Chrome Embed ---------------------------------------------
let omniboxBusy = false;
async function runOmniboxSearch(rawQuery) {
  await abortPausedRunIfNeeded();
  const q = String(rawQuery || '').trim();
  if (!q || omniboxBusy || working) return;
  const form = byId('omnibox-form'), input = byId('omnibox-input');
  omniboxBusy = true;
  form.classList.add('loading');
  input.disabled = true;
  try {
    const { resolveOmniboxQuery } = await loadOmnibox();
    const res = await resolveOmniboxQuery(q, {
      buildFromSmiles,
      loadOCL: () => import('./smiles-browser.mjs').then(m => m.loadOpenChemLib()),
      catalogItems: exampleItems,
    });
    if (res.kind === 'example') {
      await selectExample(res.item, { scroll: false });
      flash(`Opened ${res.item.name}.`);
    } else if (res.kind === 'structure') {
      if (res.isPdb && res.rawText) {
        const { detectBiomolFormat } = await loadProtonate();
        if (detectBiomolFormat(res.rawText, res.filename)) {
          const ok = await openDesignAuditWithText(res.rawText, res.filename, {
            displayName: res.structure?.name || res.filename,
          });
          if (ok) return;
        }
      }
      loadMolecule(res.structure, undefined, { keepOmnibox: true });
      flash(res.structure.warning
        ? `${res.structure.name} (${res.structure.elements.length} atoms) · ${res.structure.warning}`
        : `Loaded ${res.structure.name} (${res.structure.elements.length} atoms).`);
    }
  } finally {
    omniboxBusy = false;
    form.classList.remove('loading');
    input.disabled = working;
  }
}

byId('omnibox-form').onsubmit = async (e) => {
  e.preventDefault();
  const q = byId('omnibox-input').value.trim();
  if (!q) return;
  try {
    await runOmniboxSearch(q);
  } catch (err) {
    flash(err.message);
  }
};

function syncEmbedBar() {
  if (!isEmbedMode) return;
  const bar = byId('embed-bar');
  if (!bar) return;
  bar.hidden = false;
  const playBtn = byId('embed-play');
  const colorSel = byId('embed-color');
  const openLink = byId('embed-open');

  if (playBtn) {
    const hasTraj = Boolean(shown?.result?.frames?.length > 1);
    const isPlaying = Boolean(playback);
    const isPausedRun = Boolean(working && toggleBrowserPause && byId('pause-job').textContent === 'Resume');
    const isRunning = Boolean(working && !isPausedRun);
    const showPause = isPlaying || isRunning;
    playBtn.replaceChildren(glyph(showPause ? 'pause' : 'play'), node('span', showPause ? 'Pause' : (hasTraj ? 'Play' : 'Run MD')));
    playBtn.disabled = !hasTraj && !toggleBrowserPause && (!molecule || !canCalculate(molecule) || Boolean(runParts(molecule)));
  }
  if (colorSel) {
    const src = byId('color-mode');
    colorSel.replaceChildren(...Array.from(src.options, o => {
      const opt = new Option(o.textContent, o.value, false, o.value === src.value);
      opt.disabled = o.disabled;
      opt.hidden = o.hidden;
      return opt;
    }));
    colorSel.value = src.value;
  }
  if (openLink) {
    const u = new URL(location.href);
    u.searchParams.delete('embed');
    openLink.href = u.href;
  }
}

byId('embed-play').onclick = () => {
  if (shown?.result?.frames?.length > 1) { byId('animate').click(); syncEmbedBar(); return; }
  if (working && toggleBrowserPause) { toggleBrowserPause(); syncEmbedBar(); return; }
  if (molecule && canCalculate(molecule) && !runParts(molecule)) {
    byId('method').value = 'md';
    configureMethod();
    byId('setup').requestSubmit(byId('action'));
  }
};
byId('embed-color').onchange = (e) => {
  byId('color-mode').value = e.target.value;
  byId('color-mode').onchange();
};

// ---- 1-Click "Watercolor-to-Quantum" Reel Studio ----------------------------------------------
let activeLiveReel = null;
let reelAbort = null;

function selectedReelPreset() {
  return document.querySelector('input[name=reel-preset]:checked')?.value || 'reveal';
}
function selectedReelFormat() {
  return document.querySelector('input[name=reel-format]:checked')?.value || 'video';
}
function syncReelDialogUi() {
  const hasTraj = Boolean(shown?.result?.frames?.length > 1);
  const trajRadio = byId('reel-opt-traj')?.querySelector('input');
  if (trajRadio) {
    trajRadio.disabled = !hasTraj;
    if (!hasTraj && trajRadio.checked) {
      document.querySelector('input[name=reel-preset][value=reveal]').checked = true;
    }
  }
  const preset = selectedReelPreset();
  byId('reel-sparkline-wrap').hidden = !(preset === 'trajectory' && shown?.result?.energies?.length > 1);
  const startBtn = byId('reel-start');
  startBtn.replaceChildren(glyph('reel'), node('span', preset === 'live' ? 'Start recording' : 'Export'));
}
for (const el of document.querySelectorAll('input[name=reel-preset],input[name=reel-format]')) {
  el.onchange = syncReelDialogUi;
}

function openReelDialog() {
  if (!molecule) return;
  if (activeLiveReel) { flash('Stop the active live recording first.'); return; }
  byId('reel-error').hidden = true;
  byId('reel-progress-wrap').hidden = true;
  byId('reel-cancel').hidden = true;
  byId('reel-start').disabled = false;
  syncReelDialogUi();
  byId('reel-dialog').showModal();
}

byId('open-reel').onclick = async () => {
  if (!activeLiveReel) { openReelDialog(); return; }
  const rec = activeLiveReel;
  activeLiveReel = null;
  const btn = byId('open-reel');
  btn.hidden = true;
  btn.title = 'Stop live recording';
  const sp = btn.querySelector('span');
  if (sp) sp.textContent = 'Stop recording';
  try {
    flash('Finalizing recording…');
    const out = await rec.stop();
    download((molecule?.id || 'so3lr') + '-live.' + out.ext, out.blob, out.mime);
    flash(`Recording saved (.${out.ext}).`);
  } catch (e) {
    flash('Could not finish recording: ' + e.message);
  }
};
byId('reel-cancel').onclick = () => reelAbort?.abort();
byId('reel-dialog').addEventListener('close', () => reelAbort?.abort());

byId('reel-start').onclick = async () => {
  if (!molecule) return;
  const preset = selectedReelPreset();
  const format = selectedReelFormat();
  const wantPill = byId('reel-watermark').checked;
  const wantSpark = byId('reel-sparkline').checked;
  const modelTag = resultModel(settings()) || 'Tauri-M';
  const pillText = wantPill ? `SO3LR ${modelTag} · ${gpuUsable ? 'WebGPU' : 'Browser'} · so3lr.github.io/gui` : '';
  const errEl = byId('reel-error');
  errEl.hidden = true;

  try {
    const reel = await loadReel();
    if (preset === 'live') {
      byId('reel-dialog').close();
      activeLiveReel = reel.startLiveReelCapture({
        canvas: byId('structure'),
        scene,
        format,
        pillText,
        getDark: () => !isPaperActive(),
        onTick: (sec) => {
          const btn = byId('open-reel');
          if (btn) {
            btn.title = `Stop live capture (${sec.toFixed(1)} s)`;
            const sp = btn.querySelector('span');
            if (sp) sp.textContent = `Stop (${sec.toFixed(0)}s)`;
          }
        },
      });
      byId('open-reel').hidden = false;
      flash('Recording viewport. Click Stop recording at the bottom to save.');
      return;
    }

    if (playback) haltPlayback();
    const ctrl = new AbortController();
    reelAbort = ctrl;
    byId('reel-start').disabled = true;
    byId('reel-cancel').hidden = false;
    byId('reel-progress-wrap').hidden = false;
    byId('reel-bar-fill').style.width = '4%';
    byId('reel-status').textContent = 'Preparing frames…';

    const frameCount = shown?.result?.frames?.length ?? 0;
    const out = await reel.exportDeterministicReel({
      preset,
      format,
      canvas: byId('structure'),
      scene,
      frameCount,
      setFrame: frameCount > 1 ? (fi) => changeFrame(fi, true, 'none') : null,
      energies: wantSpark && shown?.result?.energies?.length > 1 ? shown.result.energies : null,
      ensureDrawStyle: () => {
        const modeSelect = byId('mode');
        if (!drawModes.has(modeSelect.value)) {
          const dst = hasCartoonStructure() ? 'richardson' : 'illustrative';
          if ([...modeSelect.options].some(o => o.value === dst && !o.disabled)) {
            modeSelect.value = dst;
            showStyle();
          }
        }
      },
      pillText,
      dark: !isPaperActive(),
      signal: ctrl.signal,
      onProgress: (frac, label) => {
        byId('reel-bar-fill').style.width = Math.max(4, Math.min(100, Math.round(frac * 100))) + '%';
        byId('reel-status').textContent = label;
      },
    });
    download(`${molecule.id || 'so3lr'}-${preset}.${out.ext}`, out.blob, out.mime);
    byId('reel-dialog').close();
    flash(`Exported animation (.${out.ext}).`);
  } catch (e) {
    if (e?.name !== 'AbortError') {
      errEl.hidden = false;
      errEl.textContent = e.message;
    }
  } finally {
    reelAbort = null;
    byId('reel-start').disabled = false;
    byId('reel-cancel').hidden = true;
    byId('reel-progress-wrap').hidden = true;
  }
};

// ---- Speedtest (?bench=1) ---------------------------------------------------------------------
let benchRunning = false;
let benchCancelRunId = null;
let benchCancelRequested = false;
let benchRunToken = 0;
let benchRunPromise = null;
let benchFeedbackTimer = 0;
let benchMode = 'gpu';
const benchReports = { gpu: null, cpu: null };
const benchCustomNames = { gpu: '', cpu: '' };

function setBenchFeedback(msg = '', { autoClearMs = 3500, tone = 'ok' } = {}) {
  clearTimeout(benchFeedbackTimer);
  const el = byId('bench-feedback');
  if (!el) return;
  if (!msg) { el.hidden = true; el.textContent = ''; el.classList.remove('muted'); return; }
  el.textContent = msg;
  el.classList.toggle('muted', tone === 'muted');
  el.hidden = false;
  if (autoClearMs > 0) {
    benchFeedbackTimer = setTimeout(() => { el.hidden = true; el.textContent = ''; el.classList.remove('muted'); }, autoClearMs);
  }
}

function benchIdleNote(mode) {
  return mode === 'cpu'
    ? 'Measures Aspirin, Ala4, and Ala15 with Tauri-M (1 fs MD, 1 WASM thread).'
    : 'Measures Ala15, Water, and Chignolin in water with Tauri-M (1 fs MD).';
}

function benchDeviceLabel(bench, mode) {
  const fallbackGl = bench.detectWebGLRendererName();
  if (mode === 'cpu') {
    return benchCustomNames.cpu || bench.detectCpuLabel(fallbackGl);
  }
  const resolved = gpuAdapterInfo ? bench.formatAdapterName(gpuAdapterInfo, fallbackGl) : fallbackGl;
  return benchCustomNames.gpu || resolved || '';
}

function benchSubtitleText(label, mode) {
  if (mode === 'cpu') {
    return label ? `${label} · SO3LR Tauri-M CPU (1 WASM thread)` : 'SO3LR Tauri-M · CPU (1 WASM thread)';
  }
  return label ? `${label} · SO3LR Tauri-M WebGPU` : 'SO3LR Tauri-M · WebGPU';
}

function renderBenchRows(bench, systems, stateMap) {
  const container = byId('bench-rows');
  container.replaceChildren(...systems.map(sys => {
    const st = stateMap.get(sys.id) || { status: 'pending' };
    const row = node('div', undefined, 'bench-row' + (st.status === 'running' ? ' active' : st.status === 'done' ? ' done' : ''));
    row.dataset.benchId = sys.id;
    const info = node('div');
    info.append(node('strong', sys.label));
    const sub = node('small');
    const detailSpan = node('span', st.detail || sys.subtitle, 'bench-detail-text');
    sub.append(detailSpan);
    if (st.status === 'done' && Number.isFinite(st.cvPct)) {
      const badge = node(
        'span',
        st.converged ? `converged (CV ${st.cvPct.toFixed(1)}%)` : `CV ${st.cvPct.toFixed(1)}%`,
        'bench-conv' + (st.converged ? '' : ' warn'),
      );
      sub.append(badge);
    }
    info.append(sub);

    const c1 = node('div', undefined, 'bench-num pace');
    const paceText = Number.isFinite(st.sPerAtomStep)
      ? bench.formatPaceWithCv(st.sPerAtomStep, st.cvPct)
      : (st.status === 'running' ? '…' : '—');
    c1.append(node('b', 's/atom/step'), document.createTextNode(paceText));
    if (Number.isFinite(st.sPerAtomStep) && Number.isFinite(st.stdSPerAtomStep)) {
      c1.title = `${bench.formatPace(st.sPerAtomStep, 3)} ± ${bench.formatPace(st.stdSPerAtomStep, 2)} s/atom/step`;
    }
    const c2 = node('div', undefined, 'bench-num');
    c2.append(node('b', 'ms/step'), document.createTextNode(Number.isFinite(st.msPerStep) ? st.msPerStep.toFixed(2) : '—'));
    const c3 = node('div', undefined, 'bench-num');
    c3.append(node('b', 'ns/day'), document.createTextNode(Number.isFinite(st.nsPerDay) ? bench.formatNsPerDay(st.nsPerDay) : '—'));
    row.append(info, c1, c2, c3);
    return row;
  }));
}

function updateBenchRowDetail(sysId, detail) {
  const span = byId('bench-rows')?.querySelector(`.bench-row[data-bench-id="${sysId}"] .bench-detail-text`);
  if (span) span.textContent = detail;
}

function renderBenchBars(bench, deviceName, summary, mode = benchMode, { progress = null } = {}) {
  const kpi = byId('bench-kpi'), kpiPace = byId('bench-kpi-pace'), kpiMeta = byId('bench-kpi-meta');
  const wrap = byId('bench-compare'), barsEl = byId('bench-bars'), speedEl = byId('bench-speedup');
  const hasComplete = Boolean(summary && summary.geoMeanSPerAtomStep > 0 && !progress);
  const entries = bench.buildComparisonBars(deviceName, hasComplete ? summary : null, mode);
  wrap.hidden = entries.length === 0;
  if (hasComplete) {
    kpi.hidden = false;
    kpiPace.textContent = `Best pace: ${bench.formatPace(summary.bestSPerAtomStep)} s/atom/step`;
    kpiMeta.textContent = `Average: ${bench.formatPace(summary.geoMeanSPerAtomStep)} s/atom/step`;
    speedEl.textContent = '3-system average';
  } else {
    kpi.hidden = true;
    speedEl.textContent = progress
      ? `Measuring… (${progress.done}/${progress.total})`
      : '3-system average';
  }

  barsEl.replaceChildren(...entries.map(e => {
    const item = node('div', undefined, 'bench-bar-item');
    const lbl = node('div', undefined, 'bench-bar-label' + (e.kind === 'yours' ? ' yours' : ''));
    lbl.append(node('span', e.name), node('span', e.paceLabel));
    const track = node('div', undefined, 'bench-track');
    const fill = node('div', undefined, 'bench-fill' + (e.kind === 'yours' ? ' yours' : ''));
    fill.style.width = (e.frac * 100).toFixed(1) + '%';
    track.append(fill);
    item.append(lbl, track);
    return item;
  }));
}

function syncBenchDialogForMode(bench, mode = benchMode) {
  benchMode = mode;
  byId('bench-mode-gpu').setAttribute('aria-selected', String(mode === 'gpu'));
  byId('bench-mode-cpu').setAttribute('aria-selected', String(mode === 'cpu'));
  const report = benchReports[mode];
  const systems = bench.systemsForMode(mode);
  const stateMap = new Map();
  if (report?.results?.length) {
    for (const r of report.results) {
      stateMap.set(r.id, {
        status: 'done',
        detail: `${r.atoms.toLocaleString()} atoms · ${r.periodic ? 'Periodic PME' : 'Isolated'}`,
        ...r,
      });
    }
    byId('bench-rows').hidden = false;
    byId('bench-idle-note').hidden = true;
    renderBenchRows(bench, systems, stateMap);
    renderBenchBars(bench, report.gpuName, report.summary, mode);
    byId('bench-submit').hidden = false;
    byId('bench-png').hidden = false;
    byId('bench-copy').hidden = false;
    byId('bench-run').replaceChildren(glyph('play'), node('span', 'Re-run'));
  } else {
    byId('bench-rows').hidden = true;
    byId('bench-idle-note').hidden = false;
    byId('bench-idle-note').textContent = benchIdleNote(mode);
    renderBenchBars(bench, null, null, mode);
    byId('bench-submit').hidden = true;
    byId('bench-png').hidden = true;
    byId('bench-copy').hidden = true;
    byId('bench-run').replaceChildren(glyph('play'), node('span', 'Run speedtest'));
  }
  byId('bench-error').hidden = true;
  setBenchFeedback('');
  const fallbackGl = bench.detectWebGLRendererName();
  const editWrap = byId('bench-gpu-edit'), editInput = byId('bench-gpu-input');
  if (editWrap && editInput) {
    if (mode === 'cpu') {
      const detectedCpu = bench.detectCpuLabel(fallbackGl);
      editWrap.hidden = /^Apple M\d/i.test(detectedCpu);
      editInput.value = benchCustomNames.cpu || (editWrap.hidden ? detectedCpu : '');
      editInput.placeholder = 'e.g. Apple M5 Pro or AMD Ryzen 9 9950X';
    } else {
      const resolvedGpu = gpuAdapterInfo ? bench.formatAdapterName(gpuAdapterInfo, fallbackGl) : fallbackGl;
      const showEdit = !resolvedGpu || bench.isGenericAdapterName(resolvedGpu);
      editWrap.hidden = !showEdit;
      editInput.value = benchCustomNames.gpu || (resolvedGpu && !bench.isGenericAdapterName(resolvedGpu) ? resolvedGpu : '');
      editInput.placeholder = 'e.g. Apple M5 Pro (16-core)';
    }
  }
  byId('bench-gpu-info').textContent = benchSubtitleText(benchDeviceLabel(bench, mode), mode);
}

let benchDialogOpening = false;
async function openBenchmarkDialog(autoStart = false) {
  if (benchDialogOpening) return;
  benchDialogOpening = true;
  try {
    await abortPausedRunIfNeeded();
    if (working) { flash('Wait for the current calculation to finish first.'); return; }
    if (benchRunPromise) {
      benchCancelRequested = true;
      if (benchCancelRunId != null && browserWorker) {
        browserWorker.postMessage({ control: 'cancel', runId: benchCancelRunId });
      }
      await benchRunPromise.catch(() => {});
    }
    if (working) { flash('Wait for the current calculation to finish first.'); return; }
    if (gpuUsable === null && 'gpu' in navigator && browserForces === 'webgpu') {
      probeGPU();
      await gpuProbe?.catch?.(() => {});
    }
    const bench = await loadBench();
    const noWebGpu = !('gpu' in navigator) || browserForces !== 'webgpu' || gpuUsable === false;
    if (noWebGpu && !benchReports.gpu) benchMode = 'cpu';
    syncBenchDialogForMode(bench, benchMode);
    const dlg = byId('bench-dialog');
    if (!dlg.open) dlg.showModal();
    if (autoStart) runBenchmarkGauntlet();
  } finally {
    benchDialogOpening = false;
  }
}

async function runBenchmarkGauntlet() {
  if (benchRunning || working) return;
  benchRunning = true;
  benchCancelRequested = false;
  const myToken = ++benchRunToken;
  let bench;
  try {
    bench = await loadBench();
  } catch (err) {
    if (myToken === benchRunToken) benchRunning = false;
    throw err;
  }
  if (myToken !== benchRunToken) return;
  const mode = benchMode;
  const systems = bench.systemsForMode(mode);
  const engine = mode === 'cpu' ? 'kernels' : 'webgpu';
  benchReports[mode] = null;
  const errEl = byId('bench-error');
  errEl.hidden = true;
  setBenchFeedback('');
  byId('bench-mode-gpu').disabled = true;
  byId('bench-mode-cpu').disabled = true;
  byId('bench-run').disabled = true;
  byId('bench-run').replaceChildren(glyph('play'), node('span', 'Running…'));
  const stopBtn = byId('bench-stop');
  stopBtn.hidden = false;
  stopBtn.disabled = false;
  stopBtn.textContent = 'Stop';
  byId('bench-submit').hidden = true;
  byId('bench-png').hidden = true;
  byId('bench-copy').hidden = true;
  byId('bench-kpi').hidden = true;
  byId('bench-rows').hidden = false;
  byId('bench-idle-note').hidden = true;
  renderBenchBars(bench, null, null, mode, { progress: { done: 0, total: systems.length } });

  const stateMap = new Map();
  const collected = [];
  let detectedAdapter = gpuAdapterInfo;
  let f16Flag = gpuHasF16, sgFlag = gpuHasSubgroups;
  let cancelled = false;
  let runError = null;
  renderBenchRows(bench, systems, stateMap);

  const task = (async () => {
    try {
      const worker = getBrowserWorker();
      for (const sys of systems) {
        if (cancelled || benchCancelRequested) { cancelled = true; break; }
        const item = allCatalogItems.find(e => e.id === sys.id) || exampleItems.find(e => e.id === sys.id);
        if (!item) throw new Error(`Speedtest structure "${sys.id}" is missing from catalog.`);
        stateMap.set(sys.id, {
          status: 'running',
          detail: mode === 'cpu' ? 'Loading WebAssembly CPU kernels…' : 'Loading & compiling WebGPU kernels…',
        });
        renderBenchRows(bench, systems, stateMap);

        const full = item.structure_file ? { ...item, ...await request(item.structure_file) } : item;
        if (cancelled || benchCancelRequested) { cancelled = true; break; }

        const runId = ++browserRunId;
        benchCancelRunId = runId;
        const res = await new Promise((resolve, reject) => {
          activeBenchHandler = {
            onError(ev) { activeBenchHandler = null; reject(Error(ev.message || 'Speedtest worker stopped.')); },
            onMessage(data) {
              if (data.runId !== runId) return;
              if (data.benchmarkProgress) {
                const detail = data.phase === 'compile'
                  ? (mode === 'cpu' ? 'Preparing WASM CPU kernels…' : 'Compiling WebGPU pipelines…')
                  : data.phase === 'warmup'
                    ? (mode === 'cpu' ? 'Warming up CPU kernels…' : 'Warming up shaders & GPU clocks…')
                    : `Block ${data.block}/${data.blocks} · ${data.blockSteps.toLocaleString()} steps…`;
                const cur = stateMap.get(sys.id);
                if (cur) cur.detail = detail;
                updateBenchRowDetail(sys.id, detail);
                return;
              }
              if (data.benchmarkFrame) {
                const detail = `Block ${data.block}/${data.blocks} · ${data.step.toLocaleString()} / ${data.total.toLocaleString()} steps…`;
                const cur = stateMap.get(sys.id);
                if (cur) cur.detail = detail;
                updateBenchRowDetail(sys.id, detail);
                return;
              }
              if (data.benchmarkResult) {
                activeBenchHandler = null;
                if (data.cancelled) resolve({ cancelled: true });
                else if (data.error) reject(Error(data.error));
                else resolve(data);
              }
            },
          };
          const { id, elements, coordinates, charge, multiplicity, cell, pbc } = full;
          worker.postMessage({
            benchmark: {
              runId,
              engine,
              structure: { id, elements, coordinates, charge, multiplicity, ...(cell ? { cell, pbc } : {}) },
              model: 'so3lr-tauri-m',
              minWarmupSteps: sys.minWarmupSteps,
            },
          });
        });

        if (res.cancelled || benchCancelRequested) { cancelled = true; break; }
        const fallbackGl = bench.detectWebGLRendererName();
        let deviceName;
        if (mode === 'gpu') {
          if (res.adapterInfo) { detectedAdapter = gpuAdapterInfo = res.adapterInfo; }
          f16Flag = gpuHasF16 = Boolean(res.f16);
          sgFlag = gpuHasSubgroups = Boolean(res.subgroups);
          const detectedName = bench.formatAdapterName(detectedAdapter, fallbackGl);
          const editWrap = byId('bench-gpu-edit');
          if (editWrap) editWrap.hidden = !(!detectedName || bench.isGenericAdapterName(detectedName));
          deviceName = benchCustomNames.gpu || detectedName;
        } else {
          deviceName = benchCustomNames.cpu || bench.detectCpuLabel(fallbackGl);
        }
        byId('bench-gpu-info').textContent = benchSubtitleText(deviceName, mode);

        const rec = {
          ...sys,
          atoms: res.atoms,
          blocks: res.blocks,
          stepsPerBlock: res.stepsPerBlock,
          totalSteps: res.totalSteps,
          sPerAtomStep: res.sPerAtomStep,
          stdSPerAtomStep: res.stdSPerAtomStep,
          cvPct: res.cvPct,
          converged: res.converged,
          msPerStep: res.msPerStep,
          nsPerDay: res.nsPerDay,
        };
        collected.push(rec);
        stateMap.set(sys.id, {
          status: 'done',
          detail: `${res.atoms.toLocaleString()} atoms · ${sys.periodic ? 'Periodic PME' : 'Isolated'}`,
          ...rec,
        });
        renderBenchRows(bench, systems, stateMap);
        if (collected.length < systems.length) {
          renderBenchBars(bench, deviceName, null, mode, { progress: { done: collected.length, total: systems.length } });
        }
      }

      if (!cancelled && collected.length === systems.length) {
        const fallbackGl = bench.detectWebGLRendererName();
        const detectedName = mode === 'cpu'
          ? bench.detectCpuLabel(fallbackGl)
          : bench.formatAdapterName(detectedAdapter, fallbackGl);
        const deviceName = (mode === 'cpu' ? benchCustomNames.cpu : benchCustomNames.gpu) || detectedName;
        const summary = bench.summarizeBenchmark(collected);
        const env = bench.detectClientEnv();
        benchReports[mode] = {
          mode,
          gpuName: deviceName,
          detectedName,
          results: collected,
          summary,
          f16: mode === 'gpu' ? f16Flag : false,
          subgroups: mode === 'gpu' ? sgFlag : false,
          browser: env.browser,
          os: env.os,
          date: new Date().toISOString().slice(0, 10),
        };
        if (myToken === benchRunToken) {
          renderBenchBars(bench, deviceName, summary, mode);
          byId('bench-submit').hidden = false;
          byId('bench-png').hidden = false;
          byId('bench-copy').hidden = false;
          setBenchFeedback(`Complete · Best pace ${bench.formatPace(summary.bestSPerAtomStep)} s/atom/step`, { autoClearMs: 0 });
        }
      }
    } catch (e) {
      runError = e;
    } finally {
      if (myToken === benchRunToken) {
        benchRunning = false;
        benchCancelRunId = null;
        benchCancelRequested = false;
        activeBenchHandler = null;
        benchRunPromise = null;
        byId('bench-mode-gpu').disabled = false;
        byId('bench-mode-cpu').disabled = false;
        byId('bench-run').disabled = false;
        const stopBtn = byId('bench-stop');
        stopBtn.hidden = true;
        stopBtn.disabled = false;
        stopBtn.textContent = 'Stop';
        if (!benchReports[mode]) {
          syncBenchDialogForMode(bench, mode);
          if (runError) {
            errEl.hidden = false;
            errEl.textContent = runError.message;
          } else if (cancelled && byId('bench-dialog').open) {
            setBenchFeedback('Speedtest stopped.', { tone: 'muted' });
          }
        } else {
          byId('bench-run').replaceChildren(glyph('play'), node('span', 'Re-run'));
        }
      }
    }
  })();
  benchRunPromise = task;
  await task;
}

byId('open-bench').onclick = () => openBenchmarkDialog(false);
byId('bench-mode-gpu').onclick = async () => { if (!benchRunning) syncBenchDialogForMode(await loadBench(), 'gpu'); };
byId('bench-mode-cpu').onclick = async () => { if (!benchRunning) syncBenchDialogForMode(await loadBench(), 'cpu'); };
byId('bench-run').onclick = runBenchmarkGauntlet;
byId('bench-stop').onclick = () => {
  benchCancelRequested = true;
  const stopBtn = byId('bench-stop');
  stopBtn.disabled = true;
  stopBtn.textContent = 'Stopping…';
  if (benchCancelRunId != null && browserWorker) {
    browserWorker.postMessage({ control: 'cancel', runId: benchCancelRunId });
  }
};
byId('bench-dialog').addEventListener('close', () => {
  if (benchRunning) benchCancelRequested = true;
  if (benchCancelRunId != null && browserWorker) {
    browserWorker.postMessage({ control: 'cancel', runId: benchCancelRunId });
  }
});
byId('bench-gpu-input').oninput = async (e) => {
  const bench = await loadBench();
  const custom = e.target.value.trim();
  benchCustomNames[benchMode] = custom;
  const fallbackGl = bench.detectWebGLRendererName();
  const fallback = benchReports[benchMode]?.detectedName || (benchMode === 'cpu'
    ? bench.detectCpuLabel(fallbackGl)
    : bench.formatAdapterName(gpuAdapterInfo, fallbackGl));
  const nextName = custom || fallback;
  if (benchReports[benchMode]) {
    benchReports[benchMode].gpuName = nextName;
    renderBenchBars(bench, nextName, benchReports[benchMode].summary, benchMode);
  }
  byId('bench-gpu-info').textContent = benchSubtitleText(nextName, benchMode);
};
byId('bench-submit').onclick = async () => {
  const report = benchReports[benchMode];
  if (!report) return;
  const bench = await loadBench();
  const url = bench.buildLeaderboardIssueUrl(report);
  window.open(url, '_blank', 'noopener,noreferrer');
};
byId('bench-png').onclick = async () => {
  const report = benchReports[benchMode];
  if (!report) return;
  try {
    const bench = await loadBench();
    const blob = await bench.renderScorecardPng(report);
    download(`so3lr-${benchMode}-speedtest.png`, blob, 'image/png');
    setBenchFeedback('Speedtest PNG saved.');
  } catch (e) {
    byId('bench-error').hidden = false;
    byId('bench-error').textContent = e.message;
  }
};
byId('bench-copy').onclick = async () => {
  const report = benchReports[benchMode];
  if (!report) return;
  const bench = await loadBench();
  await copyText(bench.formatScoreForSocial(report));
  setBenchFeedback('Speedtest score copied.');
};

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
      if(lys)Object.assign(lys,{recording,default_task:'md',view:'as-given'});
    }
    // the opening page: Ala15 to the left of that pair, three runs side by side (index.html
    // preloads this recording)
    const trio=core.find(s=>s.id==='polyala_trio');
    if(trio)Object.assign(trio,{recording:'polyala-trio.recording.gz',default_task:'md',view:'as-given'});
    const landing=trio??folded;
    core.forEach(s=>s.group='Molecular examples');
    // a saved recording opens on any device; WebGPU also runs periodic cells and structures up to atomLimits.gpu
    const inCatalog=item=>item.recording||withinLimits(item)||(item.calculation_allowed!==false && atomCount(item)>=2 && atomCount(item)<=atomLimits.gpu && browserForces==='webgpu');
    allCatalogItems=[...core,...paper];
    const items=exampleItems=allCatalogItems.filter(inCatalog);
    for(const item of items)item.default_model??='so3lr-tauri-m';
    items.sort((a,b)=>atomCount(a)-atomCount(b));
    // Group examples by chemical/biological system type, smallest-first inside each group,
    // while keeping the picker label "Examples" (the heading names the structure shown).
    const exampleSection = item => {
      if (item.section) return item.section;
      if (['ala4', 'ala15_folded', 'ala15_lys_last', 'ala15_lys_first', 'polyala_trio', 'chignolin-water-1514', 'glycoprotein-calcitonin'].includes(item.id)) return 'Proteins & peptides';
      if (['stacked-gc', 'paper-test-dna', 'rna-uucg-tetraloop', 'dna-1bna-water'].includes(item.id)) return 'Nucleic acids';
      if (['paper-test-sug', 'paper-test-lip', 'dmpc-bilayer-water'].includes(item.id)) return 'Lipids & carbohydrates';
      if (['paper-test-ion', 'water-box-501', 'lipf6-ec-dmc-420', 'hcl-water-497'].includes(item.id)) return 'Liquids, ions & electrolytes';
      if (['pd-oxidative-addition', 'fe-bpy3-spin', 'zif8-co2-300'].includes(item.id)) return 'Metals, catalysis & frameworks';
      return 'Small organic & host–guest';
    };
    const sectionOrder = [
      'Proteins & peptides',
      'Nucleic acids',
      'Lipids & carbohydrates',
      'Small organic & host–guest',
      'Liquids, ions & electrolytes',
      'Metals, catalysis & frameworks',
    ];
    const extraProteinEntries = [
      {
        sortCount: 898,
        option: Object.assign(node('option', 'BPTI (1BPI · 58 res)'), { value: 'rfd4:1bpi', title: 'RCSB PDB 1BPI bovine pancreatic trypsin inhibitor — first protein simulated by MD (58 residues, 3 disulfides)' }),
      },
      {
        sortCount: 1231,
        option: Object.assign(node('option', 'Ubiquitin (1UBQ · 76 res)'), { value: 'rfd4:1ubq', title: 'RCSB PDB 1UBQ human ubiquitin (76 residues)' }),
      },
      {
        sortCount: 1749,
        option: Object.assign(node('option', 'Cytochrome c + heme (1HRC · 104 res)'), { value: 'rfd4:1hrc', title: 'RCSB PDB 1HRC horse heart cytochrome c with covalent Fe-heme c (104 residues)' }),
      },
      {
        sortCount: 1775,
        option: Object.assign(node('option', 'Streptavidin–biotin (1STP · 121 res)'), { value: 'rfd4:1stp-biotin', title: 'RCSB PDB 1STP streptavidin β-barrel bound to biotin (121 residues)' }),
      },
      {
        sortCount: 1807,
        option: Object.assign(node('option', 'FKBP12–rapamycin (1FKB · 107 res)'), { value: 'rfd4:1fkb', title: 'RCSB PDB 1FKB immunophilin FKBP12 bound to macrocyclic drug rapamycin (107 residues)' }),
      },
      {
        sortCount: 1870,
        option: Object.assign(node('option', 'RFD4 Phospho-H3 binder (TPO · 113 res)'), { value: 'rfd4:h3pt11-tpo', title: 'RFD4-Proteina de novo binder recognizing phosphothreonine (TPO) histone H3 tail (113 residues)' }),
      },
    ];
    const picker=byId('example');
    const optGroups = sectionOrder.map(label => {
      const members = items.filter(item => exampleSection(item) === label).map(item => ({
        sortCount: atomCount(item),
        option: Object.assign(
          node('option', item.name + ' · ' + atomCount(item).toLocaleString() + ' atoms'),
          { value: item.id, title: item.description || item.source || item.name },
        ),
      }));
      if (label === 'Proteins & peptides') members.push(...extraProteinEntries);
      if (!members.length) return null;
      members.sort((a, b) => a.sortCount - b.sortCount);
      const g = document.createElement('optgroup');
      g.label = label;
      g.append(...members.map(m => m.option));
      return g;
    }).filter(Boolean);
    picker.replaceChildren(Object.assign(node('option','Examples'),{value:'',hidden:true}), ...optGroups);
    picker.onchange=async()=>{
      const val=picker.value;
      picker.value='';
      await abortPausedRunIfNeeded();
      if(val.startsWith('rfd4:')){
        selectRfd4PresetById(val.slice(5)).catch(e=>flash(e.message));
        return;
      }
      const item=items.find(e=>e.id===val);
      if(item)selectExample(item,{scroll:false});
    };
    let job;try{job=JSON.parse(sessionStorage.getItem(sessionKey));}catch{}
    const query=new URLSearchParams(location.search),example=query.get('example'),remoteTraj=query.get('trajectory');
    const omniboxQuery=query.get('q') || (query.get('pdb') ? 'pdb:' + query.get('pdb') : '') || (query.get('cod') ? 'cod:' + query.get('cod') : '') || query.get('smiles') || '';
    const wantRun=query.get('run'), wantTemp=Number(query.get('temp')), wantBench=['1','true'].includes(query.get('bench'));
    let sharedDoc=null, cifHandoff=null;
    if(location.hash.startsWith('#share=')){
      try{sharedDoc=await (await loadShare()).decodeShareHash(location.hash);}catch(e){flash('Could not open shared link: '+e.message);}
    }else if(location.hash.startsWith('#cif=') || query.get('cif_url')){
      try{cifHandoff=await (await loadRfd4()).readCifHandoff(location);}catch(e){flash('Could not load CIF handoff: '+e.message);}
    }else if(remoteTraj){
      try{sharedDoc=await (await loadShare()).loadRemoteShared(remoteTraj);}catch(e){flash('Could not load shared trajectory: '+e.message);}
    }
    // older links: ala15, and the two lysine peptides that were one example (now in the opening three)
    const explicitUrl = Boolean(sharedDoc || cifHandoff || example || remoteTraj || omniboxQuery);
    const preset=items.find(item=>item.id===({ala15:'ala15_folded',ala15_lys_pair:'polyala_trio'}[example]??example))??landing;
    const online=await engineCheck;
    if(!engine && job?.id){remember(null);job=null;}
    const shouldReconnect = Boolean(engine && !explicitUrl && job?.id && job.config && job.structure);
    if(!shouldReconnect && !sharedDoc && !cifHandoff){
      if(omniboxQuery){
        byId('omnibox-input').value = omniboxQuery;
        try{
          await runOmniboxSearch(omniboxQuery);
        }catch(e){
          flash(e.message);
          await selectExample(preset,{replay:query.get('view')!=='structure' && !!preset.recording,scroll:false,play:false});
        }
      }else if(example?.startsWith('rfd4:')){
        await selectRfd4PresetById(example.slice(5));
      }else{
        await selectExample(preset,{replay:query.get('view')!=='structure' && !!preset.recording,scroll:false,play:!example && !query.get('draw') && !query.has('frame') && !wantRun && !wantBench});
      }
    }
    startupExplicitStyle=null;
    startupProtons=null;
    if(sharedDoc){
      await restoreSharedDoc(sharedDoc);
    }else if(cifHandoff){
      await openDesignAuditWithText(cifHandoff.text, cifHandoff.filename);
    }else if(!shouldReconnect){
      if(query.has('frame') && shown?.result?.frames?.length){
        const f=Math.max(0,Math.min(shown.result.frames.length-1,Number(query.get('frame'))||0));
        changeFrame(f);
      }
      if(query.get('note')){showCollaboratorNote(query.get('note'));byId('share-note').value=query.get('note');}
    }
    if(Number.isFinite(wantTemp) && wantTemp>=1 && wantTemp<=2000){
      byId('md-temp').value=wantTemp;
      liveLabParams.temperature=wantTemp;
      syncLiveLabUi(false);
    }
    if(query.get('draw')==='1' && !reducedMotion() && drawModes.has(byId('mode').value))scene.animateDraw();
    setupDevices(online,byId('device').value);updateAction();
    syncEmbedBar();
    if(wantBench && !isEmbedMode){
      setTimeout(() => openBenchmarkDialog(true), 120);
    }else if(wantRun && ['md','relax','energy'].includes(wantRun) && molecule && !runParts(molecule)){
      if(gpuUsable===null && browserForces==='webgpu'){
        probeGPU();
        await gpuProbe?.catch?.(()=>{});
      }
      if(!byId('method').querySelector(`[value=${wantRun}]`)?.disabled){
        byId('method').value=wantRun;
        configureMethod();
        updateAction();
        if(canCalculate(molecule))byId('setup').requestSubmit(byId('action'));
      }
    }
    window.addEventListener('hashchange',async()=>{
      if(working)return;
      if(location.hash.startsWith('#cif=')){
        try{
          const handoff=await (await loadRfd4()).decodeCifHash(location.hash);
          if(handoff)await openDesignAuditWithText(handoff.text, handoff.filename);
        }catch(e){flash(e.message);}
        return;
      }
      if(!location.hash.startsWith('#share='))return;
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
