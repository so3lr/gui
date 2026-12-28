// Unified Sparse Workflows UI Controller — driven cleanly from the inline 2D Omnibox button
// and the right sidebar Calculation type (#method: ts, reactivity, mof).
// Powers:
// 1. Edit in 2D / Mutate (sketchpad.mjs: OpenChemLib 2D -> MMFF94 -> SO3LR GPU snap, 3D click-to-mutate Δq)
// 2. Reaction Barrier (TS) (neb.mjs: IDPP -> Auto-CI-NEB -> Dimer TS -> IRC -> Bickelhaupt ASM)
// 3. Reactivity & Spin (electronic.mjs: 20-ms Fukui Δf, Marcus λ, Spin Ladder, Harvey MECP + LIIC)
// 4. Gas Capture (MOF) (widom.mjs: 0.5 Å pore analysis + Stratified Polarizable Widom + 3D pore cloud)
import { glyph } from './glyphs.mjs';
import {
  availableMutations,
  computeDeltaQ,
  EV_TO_KCAL_MOL,
  kabschAlignAndRmsd,
  loadOpenChemLib,
  mutateStructure,
  oclMoleculeTo3D,
  structureToOclMolecule,
} from './sketchpad.mjs';
import {
  buildPdOxAddDemo,
  exportMepExtxyz,
  exportOrcaOptTs,
  exportPyscfOptTs,
  exportTsXyz,
  makeFormicDimerDemo,
  makeSn2Demo,
} from './neb.mjs';
import {
  computeMetalLigandStats,
  enumerateSpinMultiplicities,
  exportMecpXyz,
  makeBenzoquinoneDemo,
  spinLabel,
} from './electronic.mjs';
import {
  exportGaussianCube,
  exportWidomCsv,
  GUEST_PROBES,
  parseCIF,
} from './widom.mjs';
import { findDefaultDihedral, dihedralWithGradient } from './pes-scan.mjs';

const NS = 'http://www.w3.org/2000/svg';
const CURATED_GRAFT_ORDER = ['F', 'CF3', 'NO2', 'OH', 'Me'];
const HETEROATOMS = new Set(['N', 'O', 'S', 'P']);

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

function svgEl(tag, attrs = {}, text) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (text !== undefined) n.textContent = text;
  return n;
}

function fmtSigned(v, dec = 2) {
  if (!Number.isFinite(v)) return '—';
  return (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(dec);
}

function fmtNum(v, dec = 2) {
  return Number.isFinite(v) ? v.toFixed(dec) : '—';
}

function fmtKh(v) {
  if (!Number.isFinite(v) || v <= 0) return '0';
  if (v >= 100 || v < 0.01) return v.toExponential(2);
  return v.toFixed(3);
}

function isPeptideOrMultiPart(mol) {
  if (!mol) return true;
  if (mol.parts?.length > 1) return true;
  if (mol.recording) return true;
  const id = String(mol.id || '').toLowerCase();
  return /^(ala\d|polyala|chignolin)/.test(id);
}

function needsSmallMolecule(mol) {
  return !mol || Boolean(mol.cell) || mol.elements.length > 80 || isPeptideOrMultiPart(mol);
}

function cloneStructure(mol) {
  if (!mol) return null;
  return {
    ...mol,
    elements: mol.elements ? mol.elements.slice() : [],
    coordinates: mol.coordinates ? mol.coordinates.map((p) => [p[0], p[1], p[2]]) : [],
    cell: mol.cell ? mol.cell.map((r) => [...r]) : undefined,
  };
}

function niceScale(lo, hi, divs = 4) {
  let min = lo, max = hi;
  if (!Number.isFinite(min) || !Number.isFinite(max)) { min = 0; max = 1; }
  if (Math.abs(max - min) < 1e-6) { min -= 1; max += 1; }
  const span = max - min;
  const pow = 10 ** Math.floor(Math.log10(span / divs));
  const step = ([1, 2, 2.5, 5, 10].find((m) => m * pow >= span / divs) ?? 10) * pow;
  const start = Math.floor(min / step) * step;
  const end = Math.ceil(max / step) * step;
  const ticks = [];
  for (let v = start; v <= end + step * 1e-6; v += step) {
    const clean = Math.abs(v) < step * 1e-6 ? 0 : Number(v.toPrecision(10));
    ticks.push(clean);
    if (ticks.length > 12) break;
  }
  return { range: [ticks[0], ticks[ticks.length - 1]], ticks, step };
}

function fmtTick(v, step) {
  if (Math.abs(v) < 1e-9) return '0';
  if (step >= 1) return String(Math.round(v));
  const dec = Math.min(3, Math.max(1, Math.ceil(-Math.log10(step))));
  return v.toFixed(dec);
}

// Reusable clean SVG multi-series line chart with click/drag scrubbing and marker.
function renderLineChart({
  width = 840,
  height = 240,
  xVals,
  series,
  xLabel = '',
  yLabel = 'ΔE (kcal/mol)',
  activeIdx = -1,
  highlightIdx = -1,
  highlightLabel = '',
  onSelectIndex = null,
}) {
  const m = { t: 24, r: 22, b: 36, l: 54 };
  const pw = width - m.l - m.r;
  const ph = height - m.t - m.b;
  const svg = svgEl('svg', { class: 'lab-chart', viewBox: `0 0 ${width} ${height}` });

  const visible = series.filter((s) => s.visible !== false && s.values?.length);
  const allY = [];
  for (const s of visible) for (const v of s.values) if (Number.isFinite(v)) allY.push(v);
  const rawYMin = allY.length ? Math.min(...allY) : 0;
  const rawYMax = allY.length ? Math.max(...allY) : 1;
  const yPad = Math.max(0.25, (rawYMax - rawYMin) * 0.08);
  const yScale = niceScale(rawYMin - yPad, rawYMax + yPad, 4);
  const [yMin, yMax] = yScale.range;

  const rawXMin = xVals.length ? Math.min(...xVals) : 0;
  const rawXMax = xVals.length ? Math.max(...xVals) : 1;
  const xSpan = Math.max(1e-9, rawXMax - rawXMin);
  const xScale = niceScale(rawXMin, rawXMax, 5);
  const sx = (v) => m.l + ((v - rawXMin) / xSpan) * pw;
  const sy = (v) => m.t + (1 - (v - yMin) / Math.max(1e-9, yMax - yMin)) * ph;

  for (const val of yScale.ticks) {
    const y = sy(val);
    svg.append(svgEl('line', { x1: m.l, x2: width - m.r, y1: y, y2: y, stroke: '#e5e8ef', 'stroke-width': 1 }));
    svg.append(svgEl('text', { x: m.l - 7, y: y + 3.5, 'text-anchor': 'end' }, fmtTick(val, yScale.step)));
  }
  if (yMin < 0 && yMax > 0) {
    const y0 = sy(0);
    svg.append(svgEl('line', { x1: m.l, x2: width - m.r, y1: y0, y2: y0, stroke: '#9aa3b2', 'stroke-width': 1, 'stroke-dasharray': '4 3' }));
  }
  const xTicks = xScale.ticks.filter((t) => t >= rawXMin - xScale.step * 0.01 && t <= rawXMax + xScale.step * 0.01);
  for (const val of xTicks) {
    const x = sx(val);
    svg.append(svgEl('text', { x, y: height - 16, 'text-anchor': 'middle' }, fmtTick(val, xScale.step)));
  }
  svg.append(svgEl('text', { class: 'lab-axis-lbl', x: m.l + pw / 2, y: height - 2, 'text-anchor': 'middle' }, xLabel));
  svg.append(svgEl('text', {
    class: 'lab-axis-lbl',
    x: 14,
    y: m.t + ph / 2,
    'text-anchor': 'middle',
    transform: `rotate(-90 14 ${m.t + ph / 2})`,
  }, yLabel));

  for (const s of visible) {
    const pts = [];
    for (let i = 0; i < Math.min(xVals.length, s.values.length); i++) {
      if (Number.isFinite(s.values[i])) pts.push(`${sx(xVals[i]).toFixed(1)},${sy(s.values[i]).toFixed(1)}`);
    }
    if (pts.length >= 2) {
      svg.append(svgEl('polyline', {
        fill: 'none',
        stroke: s.color,
        'stroke-width': s.bold ? 2.2 : 1.5,
        ...(s.dashed ? { 'stroke-dasharray': '5 3.5' } : {}),
        points: pts.join(' '),
      }));
    }
    if (s.dots !== false && xVals.length <= 24) {
      for (let i = 0; i < Math.min(xVals.length, s.values.length); i++) {
        if (!Number.isFinite(s.values[i])) continue;
        svg.append(svgEl('circle', {
          cx: sx(xVals[i]), cy: sy(s.values[i]),
          r: i === activeIdx ? 4.2 : 2.6,
          fill: s.color,
          stroke: '#fff',
          'stroke-width': 1.2,
        }));
      }
    }
  }

  if (highlightIdx >= 0 && highlightIdx < xVals.length && visible[0]?.values?.[highlightIdx] != null) {
    const hx = sx(xVals[highlightIdx]);
    const hy = sy(visible[0].values[highlightIdx]);
    let topAtH = hy;
    for (const s of visible) {
      const sv = s.values?.[highlightIdx];
      if (Number.isFinite(sv)) topAtH = Math.min(topAtH, sy(sv));
    }
    svg.append(svgEl('line', { x1: hx, x2: hx, y1: m.t, y2: height - m.b, stroke: '#ae4e18', 'stroke-width': 1.1, 'stroke-dasharray': '3 3' }));
    svg.append(svgEl('circle', { cx: hx, cy: hy, r: 4.8, fill: '#ae4e18', stroke: '#fff', 'stroke-width': 1.5 }));
    if (highlightLabel) {
      const padX = 6, lblW = highlightLabel.length * 6.8 + padX * 2, lblH = 18;
      const preferRight = hx + 10 + lblW < width - m.r;
      const boxX = preferRight ? hx + 8 : hx - 8 - lblW;
      const boxY = Math.max(3, topAtH - lblH - 5);
      svg.append(svgEl('rect', {
        x: boxX, y: boxY, width: lblW, height: lblH, rx: 4,
        fill: 'rgba(255,255,255,0.92)', stroke: '#e1e5ec', 'stroke-width': 1,
      }));
      svg.append(svgEl('text', {
        x: boxX + padX,
        y: boxY + 12.5,
        'text-anchor': 'start',
        fill: '#9a4312',
        'font-weight': '600',
      }, highlightLabel));
    }
  }

  if (activeIdx >= 0 && activeIdx < xVals.length) {
    const ax = sx(xVals[activeIdx]);
    svg.append(svgEl('line', { x1: ax, x2: ax, y1: m.t, y2: height - m.b, stroke: '#475569', 'stroke-width': 1.1 }));
  }

  if (onSelectIndex && xVals.length > 1) {
    const pick = (evt) => {
      const rect = svg.getBoundingClientRect();
      const px = ((evt.clientX - rect.left) / rect.width) * width;
      let best = 0, bestD = Infinity;
      for (let i = 0; i < xVals.length; i++) {
        const d = Math.abs(sx(xVals[i]) - px);
        if (d < bestD) { bestD = d; best = i; }
      }
      onSelectIndex(best);
    };
    let dragging = false;
    svg.addEventListener('pointerdown', (e) => { dragging = true; svg.setPointerCapture?.(e.pointerId); pick(e); });
    svg.addEventListener('pointermove', (e) => { if (dragging) pick(e); });
    svg.addEventListener('pointerup', () => { dragging = false; });
    svg.addEventListener('pointercancel', () => { dragging = false; });
  }

  return svg;
}

export function createLabTools(api) {
  const {
    byId,
    getMolecule,
    getShown,
    getSettings,
    getScene,
    getWorker,
    getBrowserForces,
    isWorking,
    loadMolecule,
    selectExampleById,
    selectMethod,
    onWorkflowBusy,
    onSidebarChange,
    onPanelChange,
    onSwitchToRun,
    setCustomLens,
    clearCustomLens,
    flash,
    download,
    parseXYZ,
    parseTrajectoryXYZ,
    requestJson,
  } = api;

  const sketchToggleBtn = byId('toggle-2d-sketch');
  const sketchDrawer = byId('sketch-drawer');
  const panelEl = byId('lab-panel');

  // Shared worker dispatcher for snap + lab runs
  let snapSeq = 0;
  const snapWaiters = new Map();
  let labRunSeq = 10000;
  let activeLabRun = null;

  function handleWorkerMessage(data) {
    if (data?.snapResult) {
      const w = snapWaiters.get(data.reqId);
      if (w) {
        snapWaiters.delete(data.reqId);
        if (data.error) w.reject(new Error(data.error));
        else w.resolve(data);
      }
      return true;
    }
    if (data?.labTool) {
      if (!activeLabRun || (data.runId !== undefined && data.runId !== activeLabRun.runId)) return true;
      if (data.progress) {
        activeLabRun.onProgress?.(data.progress);
      } else if (data.cancelled) {
        const r = activeLabRun; activeLabRun = null;
        r.resolve(null);
      } else if (data.error) {
        const r = activeLabRun; activeLabRun = null;
        r.reject(new Error(data.error));
      } else if (data.result) {
        const r = activeLabRun; activeLabRun = null;
        r.resolve(data.result);
      }
      return true;
    }
    return false;
  }

  function onWorkerCrash(msg) {
    for (const { reject } of snapWaiters.values()) reject(new Error(msg));
    snapWaiters.clear();
    if (activeLabRun) {
      const r = activeLabRun; activeLabRun = null;
      r.reject(new Error(msg));
    }
  }

  function runQuickSnap(structure, { steps = 45, fmax = 0.02 } = {}) {
    const worker = getWorker();
    const reqId = ++snapSeq;
    const cfg = getSettings();
    return new Promise((resolve, reject) => {
      snapWaiters.set(reqId, { resolve, reject });
      worker.postMessage({
        quickSnap: {
          reqId,
          structure: {
            id: structure.id,
            elements: structure.elements,
            coordinates: structure.coordinates,
            charge: structure.charge ?? 0,
          },
          model: cfg.model || 'so3lr-tauri-s',
          charge: structure.charge ?? 0,
          multiplicity: structure.multiplicity,
          engine: getBrowserForces(),
          steps,
          fmax,
        },
      });
    });
  }

  function startLabWorkerRun(kind, config, onProgress) {
    if (activeLabRun) {
      throw new Error('Wait for the current workflow to finish, or click Stop first.');
    }
    const worker = getWorker();
    const runId = ++labRunSeq;
    return new Promise((resolve, reject) => {
      activeLabRun = { runId, kind, onProgress, resolve, reject };
      const key = kind === 'neb' ? 'nebRun' : kind === 'electronic' ? 'electronicRun' : 'widomRun';
      worker.postMessage({ [key]: { runId, config } });
    });
  }

  function cancelLabWorkerRun() {
    if (!activeLabRun) return;
    getWorker().postMessage({ control: 'cancel', runId: activeLabRun.runId });
  }

  // Close open export dropdowns on outside click / Escape
  document.addEventListener('click', (e) => {
    for (const openExp of document.querySelectorAll('.lab-export-menu[open]')) {
      if (!openExp.contains(e.target)) openExp.open = false;
    }
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      for (const openExp of document.querySelectorAll('.lab-export-menu[open]')) openExp.open = false;
    }
  });

  // ==========================================================================
  // PANEL VISIBILITY (SHOWS ONLY THE ACTIVE WORKFLOW'S CRISP RESULTS CARD)
  // ==========================================================================
  let activePanelMode = null; // null | 'neb' | 'electronic' | 'widom'
  let lastPanelMode = null;
  let sketchOpen = false;

  function openPanel(mode, { scroll = true } = {}) {
    stopModeAnim();
    if (mode !== 'widom') getScene().setAdsorptionCloud(null);
    activePanelMode = mode;
    lastPanelMode = mode;
    panelEl.hidden = false;
    if (mode === 'widom' && widomState.cloudOn && widomState.result) {
      showCloudForGas(widomState.activeCloudGas || widomState.result.gases[0]);
    }
    renderPanel();
    onPanelChange?.(true, mode);
    if (scroll && window.innerWidth <= 820) panelEl.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    else panelEl.scrollTop = 0;
  }

  function closePanel({ clear = false } = {}) {
    stopModeAnim();
    activePanelMode = null;
    panelEl.hidden = true;
    if (clear) {
      lastPanelMode = null;
      panelEl.replaceChildren();
    }
    getScene().setAdsorptionCloud(null);
    getScene().setModeVectors(null);
    onPanelChange?.(false, lastPanelMode);
  }

  function togglePanel() {
    if (activePanelMode) closePanel();
    else if (lastPanelMode && panelEl.childElementCount > 0) openPanel(lastPanelMode, { scroll: false });
  }

  // ==========================================================================
  // WORKFLOW 1: EDIT IN 2D / MUTATE (SPARSE 2-CONTROL DRAWER + DIRECT 3D CHIPS)
  // ==========================================================================
  let oclInstance = null;
  let oclEditor = null;
  let sketchDebounce = 0;
  let sketchSyncing = false;
  let from2DSketch = false;
  let sketchSnapToken = 0;
  let sketchBaselineMol = null;
  let mmffGhostState = null; // { aligned, rmsd, heavyRmsd, dE_kcal, on }
  let mutateBusy = false;
  let mutationContext = null;
  const pinnedVariants = [];

  function computeKeyDihedral(structure) {
    if (!structure?.elements?.length || structure.elements.length < 4) return null;
    const atoms = findDefaultDihedral(structure.elements, structure.coordinates);
    if (!atoms) return null;
    const flat = Float64Array.from(structure.coordinates.flat());
    const d = dihedralWithGradient(flat, atoms[0], atoms[1], atoms[2], atoms[3]);
    return { atoms, deg: d.deg };
  }

  function setSketchStatus(text, tone = '') {
    const statusEl = byId('sketch-status-row');
    if (!statusEl) return;
    statusEl.replaceChildren(tone ? el('span', tone, text) : document.createTextNode(text));
  }

  function toggleSketchDrawer(open) {
    sketchOpen = Boolean(open);
    sketchDrawer.hidden = !sketchOpen;
    if (sketchToggleBtn) sketchToggleBtn.setAttribute('aria-pressed', String(sketchOpen));
    if (sketchOpen) initSketchDrawer().catch((err) => setSketchStatus(err.message, 'is-err'));
    else {
      if (oclEditor) {
        try { oclEditor.destroy?.(); } catch {}
        oclEditor = null;
        byId('sketch-ocl-host')?.replaceChildren();
      }
      if (mmffGhostState?.on) {
        mmffGhostState.on = false;
        getScene().setGhostPositions(null);
      }
    }
  }

  if (sketchToggleBtn) {
    sketchToggleBtn.onclick = () => toggleSketchDrawer(!sketchOpen);
  }

  async function initSketchDrawer() {
    if (!sketchDrawer.dataset.mounted) {
      sketchDrawer.dataset.mounted = '1';
      sketchDrawer.innerHTML = '';

      const head = el('div', 'sketch-drawer-head');
      const title = el('h3');
      title.append(glyph('sketch2d'), document.createTextNode('Edit in 2D'));
      const closeBtn = el('button', 'close');
      closeBtn.type = 'button';
      closeBtn.setAttribute('aria-label', 'Close 2D editor');
      closeBtn.append(glyph('x'));
      closeBtn.onclick = () => toggleSketchDrawer(false);
      head.append(title, closeBtn);

      const canvasHost = el('div', 'sketch-canvas-host');
      canvasHost.id = 'sketch-ocl-host';

      const foot = el('div', 'sketch-foot');
      const statusRow = el('div', 'sketch-status-row');
      statusRow.id = 'sketch-status-row';
      statusRow.textContent = 'Preparing 2D editor…';

      const controls = el('div', 'sketch-controls');
      const ghostBtn = el('button', 'sketch-mini-btn', 'MMFF94 overlay');
      ghostBtn.type = 'button';
      ghostBtn.id = 'sketch-ghost-btn';
      ghostBtn.disabled = true;
      ghostBtn.setAttribute('aria-pressed', 'false');
      ghostBtn.title = 'Overlay the initial MMFF94 geometry against the SO3LR relaxed structure';
      ghostBtn.onclick = () => {
        if (!mmffGhostState) return;
        mmffGhostState.on = !mmffGhostState.on;
        ghostBtn.setAttribute('aria-pressed', String(mmffGhostState.on));
        getScene().setGhostPositions(mmffGhostState.on ? mmffGhostState.aligned : null, { color: '#0284c7', alpha: 0.44 });
      };

      const resetBtn = el('button', 'sketch-mini-btn', 'Reset');
      resetBtn.type = 'button';
      resetBtn.id = 'sketch-reset-btn';
      resetBtn.title = 'Restore the starting molecule in 2D and 3D';
      resetBtn.onclick = () => resetSketchMolecule();

      const mmffMetrics = el('span', 'sketch-mmff-metrics');
      mmffMetrics.id = 'sketch-mmff-metrics';
      controls.append(ghostBtn, resetBtn, mmffMetrics);
      foot.append(statusRow, controls);

      const mmpStrip = el('div', 'mmp-strip');
      mmpStrip.id = 'mmp-strip';
      mmpStrip.hidden = true;

      sketchDrawer.append(head, canvasHost, foot, mmpStrip);
    }

    // Smart auto-setup: auto-load Aspirin if current structure is > 80 atoms, peptide, or periodic
    let autoLoadedAspirin = false;
    if (needsSmallMolecule(getMolecule())) {
      setSketchStatus('Loading Aspirin for 2D editing…', 'is-busy');
      const ok = await selectExampleById('aspirin', { preserveWorkflow: false });
      if (ok) autoLoadedAspirin = true;
    }

    const cur = getMolecule();
    if (cur && !needsSmallMolecule(cur)) {
      sketchBaselineMol = cloneStructure(cur);
    }

    if (!oclEditor) {
      try {
        oclInstance = await loadOpenChemLib();
        await new Promise((resolve) => requestAnimationFrame(resolve));
        if (!sketchOpen) return;
        const host = byId('sketch-ocl-host');
        if (!host) return;
        host.replaceChildren();
        oclEditor = new oclInstance.CanvasEditor(host, { readOnly: false, initialMode: 'molecule' });
        oclEditor.setOnChangeListener((evt) => {
          if (sketchSyncing || evt?.type !== 'molecule') return;
          clearTimeout(sketchDebounce);
          sketchDebounce = setTimeout(() => trigger2DTo3D(), 200);
        });
      } catch (err) {
        setSketchStatus(err.message, 'is-err');
        return;
      }
    }

    syncCurrentMoleculeTo2D();
    renderMmpStrip();

    if (autoLoadedAspirin) {
      setSketchStatus('Loaded Aspirin for 2D editing', 'is-ok');
      flash('Loaded Aspirin for 2D editing.');
    } else {
      setSketchStatus('Edit in 2D, or click an atom in 3D to substitute.');
    }
  }

  function resetSketchMolecule() {
    if (mmffGhostState) {
      mmffGhostState.on = false;
      mmffGhostState = null;
    }
    getScene().setGhostPositions(null);
    clearCustomLens();
    mutationContext = null;
    const ghostBtn = byId('sketch-ghost-btn');
    const mmffMetrics = byId('sketch-mmff-metrics');
    if (ghostBtn) {
      ghostBtn.disabled = true;
      ghostBtn.setAttribute('aria-pressed', 'false');
    }
    if (mmffMetrics) mmffMetrics.textContent = '';

    if (sketchBaselineMol) {
      const restored = cloneStructure(sketchBaselineMol);
      loadMolecule(restored, { charge: restored.charge, multiplicity: restored.multiplicity }, { preselect: false });
      syncCurrentMoleculeTo2D();
      setSketchStatus(`Reset to ${restored.name}`);
    } else {
      syncCurrentMoleculeTo2D();
      setSketchStatus('Reset 2D canvas');
    }
  }

  function syncCurrentMoleculeTo2D() {
    if (!oclInstance || !oclEditor) return;
    const mol = getMolecule();
    sketchSyncing = true;
    try {
      if (mol && !mol.cell && mol.elements.length <= 120) {
        const oclMol = structureToOclMolecule(oclInstance, mol);
        oclEditor.setMolecule(oclMol);
      } else {
        oclEditor.setMolecule(oclInstance.Molecule.fromSmiles('CC(=O)Oc1ccccc1C(=O)O'));
      }
    } catch {
      oclEditor.setMolecule(oclInstance.Molecule.fromSmiles('c1ccccc1'));
    } finally {
      setTimeout(() => { sketchSyncing = false; }, 60);
    }
  }

  async function trigger2DTo3D() {
    if (!oclInstance || !oclEditor) return;
    const ghostBtn = byId('sketch-ghost-btn');
    const mmffMetrics = byId('sketch-mmff-metrics');
    const token = ++sketchSnapToken;
    try {
      const rawMol = oclEditor.getMolecule();
      if (!rawMol || rawMol.getAllAtoms() < 1) {
        setSketchStatus('Canvas empty — draw a molecule or click Reset.');
        return;
      }
      setSketchStatus('Updating 3D geometry with SO3LR…', 'is-busy');
      const built = oclMoleculeTo3D(oclInstance, rawMol);
      if (token !== sketchSnapToken) return;

      const snap = await runQuickSnap(built.structure, { steps: 45, fmax: 0.02 });
      if (token !== sketchSnapToken) return;

      const snappedStruct = { ...built.structure, coordinates: snap.coordinates };
      const kabsch = kabschAlignAndRmsd(built.mmffCoords, snap.coordinates, snappedStruct.elements);
      const wasGhostOn = Boolean(mmffGhostState?.on);
      mmffGhostState = {
        aligned: kabsch.aligned,
        rmsd: kabsch.rmsd,
        heavyRmsd: kabsch.heavyRmsd,
        dE_kcal: snap.delta_kcal_mol,
        on: wasGhostOn,
      };
      mutationContext = {
        parentStructure: cloneStructure(snappedStruct),
        parentCharges: snap.partial_charges ?? null,
        parentEnergy: snap.energy,
        parentDipole: snap.dipole_debye ? Math.hypot(...snap.dipole_debye) : null,
        lastMutant: null,
        deltaQInfo: null,
        rippleOn: false,
      };

      from2DSketch = true;
      try {
        loadMolecule(snappedStruct, { charge: snappedStruct.charge, multiplicity: snappedStruct.multiplicity }, { preselect: false });
      } finally {
        from2DSketch = false;
      }
      if (wasGhostOn) {
        getScene().setGhostPositions(kabsch.aligned, { color: '#0284c7', alpha: 0.44 });
      }
      if (ghostBtn) {
        ghostBtn.disabled = false;
        ghostBtn.setAttribute('aria-pressed', String(wasGhostOn));
      }
      if (mmffMetrics) {
        mmffMetrics.textContent = `RMSD ${kabsch.heavyRmsd.toFixed(2)} Å · ΔE ${fmtSigned(snap.delta_kcal_mol, 1)} kcal/mol`;
      }
      setSketchStatus(`Updated 3D in ${Math.round(snap.elapsed_s * 1000)} ms`, 'is-ok');
    } catch (err) {
      if (token === sketchSnapToken) {
        setSketchStatus(err.message, 'is-err');
      }
    }
  }

  async function apply3DMutation(atomIndex, mutation) {
    const curMol = getMolecule();
    if (!curMol || curMol.cell || mutateBusy || isWorking()) return;
    mutateBusy = true;
    try {
      if (!mutationContext || mutationContext.parentStructure.id !== curMol.id) {
        flash('Reading baseline charges…');
        const baseSnap = await runQuickSnap(curMol, { steps: 0, fmax: 0.02 });
        mutationContext = {
          parentStructure: cloneStructure(curMol),
          parentCharges: baseSnap.partial_charges ?? null,
          parentEnergy: baseSnap.energy,
          parentDipole: baseSnap.dipole_debye ? Math.hypot(...baseSnap.dipole_debye) : null,
          lastMutant: null,
          deltaQInfo: null,
          rippleOn: false,
        };
      }
      const mut = mutateStructure(curMol, atomIndex, mutation);
      flash(`Applying ${mut.label}…`);
      const snap = await runQuickSnap(mut.structure, { steps: 45, fmax: 0.02 });
      const snappedStruct = { ...mut.structure, coordinates: snap.coordinates };

      let effectiveParentMap = mut.parentMap;
      if (mutationContext.lastMutant?.structure?.id === curMol.id && mutationContext.lastMutant.parentMap) {
        const prevMap = mutationContext.lastMutant.parentMap;
        effectiveParentMap = mut.parentMap.map((idx) => (idx >= 0 ? (prevMap[idx] ?? -1) : -1));
      }
      const dqInfo = mutationContext.parentCharges && snap.partial_charges
        ? computeDeltaQ(mutationContext.parentCharges, snap.partial_charges, effectiveParentMap)
        : null;

      mutationContext.lastMutant = {
        label: mut.label,
        structure: snappedStruct,
        parentMap: effectiveParentMap,
        energy: snap.energy,
        dipole_D: snap.dipole_debye ? Math.hypot(...snap.dipole_debye) : null,
        charges: snap.partial_charges ?? null,
        deltaQInfo: dqInfo,
      };
      mutationContext.deltaQInfo = dqInfo;
      mutationContext.rippleOn = Boolean(dqInfo);

      from2DSketch = true;
      try {
        loadMolecule(snappedStruct, { charge: snappedStruct.charge, multiplicity: snappedStruct.multiplicity }, { preselect: false });
      } finally {
        from2DSketch = false;
      }
      if (dqInfo) {
        setCustomLens('deltaq', dqInfo.deltaQ, {
          maxAbs: dqInfo.maxAbs,
          title: 'Charge shift Δq',
          unit: 'e',
          negLabel: 'gained e⁻',
          posLabel: 'lost e⁻',
        });
      }
      if (sketchOpen) syncCurrentMoleculeTo2D();
      const maxSite = dqInfo && dqInfo.mostGainAtom >= 0
        ? ` · largest shift on ${snappedStruct.elements[dqInfo.mostGainAtom]}${dqInfo.mostGainAtom + 1} (${fmtSigned(dqInfo.minDeltaQ, 3)} e)`
        : '';
      flash(`${mut.label} applied in ${Math.round(snap.elapsed_s * 1000)} ms${maxSite}`);
    } catch (err) {
      flash('Could not apply edit: ' + err.message);
    } finally {
      mutateBusy = false;
    }
  }

  async function pinCurrentVariant() {
    const mol = getMolecule();
    if (!mol || mol.cell) return;
    let energy_eV = null, dipole_D = null, charges = null, label = 'Original', deltaQInfo = null;
    if (mutationContext?.lastMutant?.structure?.id === mol.id) {
      const lm = mutationContext.lastMutant;
      energy_eV = lm.energy; dipole_D = lm.dipole_D; charges = lm.charges; label = lm.label; deltaQInfo = lm.deltaQInfo;
    } else if (mutationContext?.parentStructure?.id === mol.id) {
      energy_eV = mutationContext.parentEnergy; dipole_D = mutationContext.parentDipole; charges = mutationContext.parentCharges; label = 'Original';
    } else {
      try {
        const sp = await runQuickSnap(mol, { steps: 0 });
        energy_eV = sp.energy;
        dipole_D = sp.dipole_debye ? Math.hypot(...sp.dipole_debye) : null;
        charges = sp.partial_charges ?? null;
        label = mol.name.slice(0, 18);
      } catch {}
    }
    const dih = computeKeyDihedral(mol);
    pinnedVariants.push({
      id: mol.id + '-' + pinnedVariants.length,
      label,
      formula: mol.formula,
      structure: cloneStructure(mol),
      energy_eV,
      dipole_D,
      charges,
      deltaQInfo,
      dihedral_deg: dih?.deg ?? null,
    });
    if (!sketchOpen) toggleSketchDrawer(true);
    renderMmpStrip();
    flash(`Pinned variant "${label}"`);
  }

  function renderMmpStrip() {
    const strip = byId('mmp-strip');
    if (!strip) return;
    strip.hidden = pinnedVariants.length === 0;
    if (!pinnedVariants.length) return;
    const base = pinnedVariants[0];
    const curMol = getMolecule();
    strip.replaceChildren();
    const head = el('div', 'mmp-strip-head');
    const clearBtn = el('button', 'sketch-mini-btn', 'Clear');
    clearBtn.type = 'button';
    clearBtn.onclick = () => { pinnedVariants.length = 0; renderMmpStrip(); };
    head.append(el('span', '', `Saved variants (${pinnedVariants.length})`), clearBtn);
    const list = el('div', 'mmp-list');
    for (const v of pinnedVariants) {
      const row = el('button', 'mmp-row' + (curMol?.id === v.structure.id ? ' is-active' : ''));
      row.type = 'button';
      const sameFormula = v.formula === base.formula && v.structure.charge === base.structure.charge;
      const dEStr = sameFormula && Number.isFinite(v.energy_eV) && Number.isFinite(base.energy_eV)
        ? `ΔE ${fmtSigned((v.energy_eV - base.energy_eV) * EV_TO_KCAL_MOL, 1)}`
        : (Number.isFinite(v.dipole_D) ? `μ ${v.dipole_D.toFixed(2)} D` : v.formula);
      const dqPeak = v.deltaQInfo
        ? `Δq ${fmtSigned(Math.abs(v.deltaQInfo.minDeltaQ) > Math.abs(v.deltaQInfo.maxDeltaQ) ? v.deltaQInfo.minDeltaQ : v.deltaQInfo.maxDeltaQ, 3)}`
        : 'ref';
      const dihStr = Number.isFinite(v.dihedral_deg) ? `φ ${v.dihedral_deg.toFixed(0)}°` : '';
      row.append(el('b', '', v.label), el('span', '', dEStr), el('span', '', dqPeak), el('span', '', dihStr));
      row.title = `Switch to ${v.label} (${v.formula})`;
      row.onclick = () => {
        loadMolecule(v.structure, { charge: v.structure.charge, multiplicity: v.structure.multiplicity }, { preselect: false });
        if (v.deltaQInfo) {
          setCustomLens('deltaq', v.deltaQInfo.deltaQ, { maxAbs: v.deltaQInfo.maxAbs, title: 'Charge shift Δq', unit: 'e', negLabel: 'gained e⁻', posLabel: 'lost e⁻' });
        }
        renderMmpStrip();
      };
      list.append(row);
    }
    strip.append(head, list);
  }

  // Direct, zero-submenu 3D click-to-mutate group chips in #atom-pick
  function augmentAtomPick(popup, atomIndex, mol) {
    if (!mol || mol.cell || mol.parts?.length > 1 || mol.elements.length > 80 || atomIndex == null) return;
    const avail = availableMutations(mol, atomIndex);
    const curatedGrafts = CURATED_GRAFT_ORDER
      .map((g) => avail.grafts.find((item) => item.group === g))
      .filter(Boolean);
    const primarySwaps = avail.swaps.slice(0, 2);
    const showProtonate = avail.canProtonate && (HETEROATOMS.has(avail.element) || curatedGrafts.length === 0);
    const showDeprotonate = avail.canDeprotonate && (HETEROATOMS.has(avail.element) || curatedGrafts.length === 0);
    const hasRecentMutant = Boolean(mutationContext?.deltaQInfo && mutationContext.lastMutant?.structure?.id === mol.id);

    if (!primarySwaps.length && !curatedGrafts.length && !showProtonate && !showDeprotonate && !hasRecentMutant) return;

    const bar = el('div', 'mutate-bar');
    bar.append(el('span', 'mutate-lbl', 'Mutate'));

    for (const gr of curatedGrafts) {
      const b = el('button', 'mutate-chip', gr.label);
      b.type = 'button';
      b.title = `Add ${gr.label} group and relax with SO3LR`;
      b.disabled = isWorking() || mutateBusy;
      b.onclick = (e) => { e.stopPropagation(); apply3DMutation(atomIndex, gr); };
      bar.append(b);
    }
    if (curatedGrafts.length && primarySwaps.length) bar.append(el('span', 'mutate-sep'));
    for (const sw of primarySwaps) {
      const b = el('button', 'mutate-chip', sw.label);
      b.type = 'button';
      b.title = `Swap ${sw.label} and relax with SO3LR`;
      b.disabled = isWorking() || mutateBusy;
      b.onclick = (e) => { e.stopPropagation(); apply3DMutation(atomIndex, sw); };
      bar.append(b);
    }
    if (showProtonate || showDeprotonate) {
      if (curatedGrafts.length || primarySwaps.length) bar.append(el('span', 'mutate-sep'));
      if (showProtonate) {
        const b = el('button', 'mutate-chip', '+H⁺');
        b.type = 'button';
        b.title = 'Add proton (charge +1)';
        b.disabled = isWorking() || mutateBusy;
        b.onclick = (e) => { e.stopPropagation(); apply3DMutation(atomIndex, { kind: 'protonate' }); };
        bar.append(b);
      }
      if (showDeprotonate) {
        const b = el('button', 'mutate-chip', '−H⁺');
        b.type = 'button';
        b.title = 'Remove proton (charge −1)';
        b.disabled = isWorking() || mutateBusy;
        b.onclick = (e) => { e.stopPropagation(); apply3DMutation(atomIndex, { kind: 'deprotonate' }); };
        bar.append(b);
      }
    }

    if (hasRecentMutant) {
      bar.append(el('span', 'mutate-sep'));
      const ripBtn = el('button', 'mutate-chip is-accent' + (mutationContext.rippleOn ? ' is-active' : ''), 'Δq colors');
      ripBtn.type = 'button';
      ripBtn.title = 'Toggle charge shift coloring';
      ripBtn.onclick = (e) => {
        e.stopPropagation();
        mutationContext.rippleOn = !mutationContext.rippleOn;
        if (mutationContext.rippleOn) {
          setCustomLens('deltaq', mutationContext.deltaQInfo.deltaQ, {
            maxAbs: mutationContext.deltaQInfo.maxAbs,
            title: 'Charge shift Δq',
            unit: 'e',
            negLabel: 'gained e⁻',
            posLabel: 'lost e⁻',
          });
        } else {
          clearCustomLens();
        }
        ripBtn.classList.toggle('is-active', mutationContext.rippleOn);
      };
      const undoBtn = el('button', 'mutate-chip', 'Undo');
      undoBtn.type = 'button';
      undoBtn.title = 'Revert to original molecule';
      undoBtn.onclick = (e) => {
        e.stopPropagation();
        clearCustomLens();
        loadMolecule(mutationContext.parentStructure, {
          charge: mutationContext.parentStructure.charge,
          multiplicity: mutationContext.parentStructure.multiplicity,
        }, { preselect: false });
      };
      const pinBtn = el('button', 'mutate-chip', 'Pin');
      pinBtn.type = 'button';
      pinBtn.title = 'Pin variant to comparison table';
      pinBtn.onclick = (e) => { e.stopPropagation(); pinCurrentVariant(); };
      bar.append(ripBtn, undoBtn, pinBtn);
    }

    popup.append(bar);
  }

  // ==========================================================================
  // WORKFLOW 2: REACTION BARRIER (TS)
  // ==========================================================================
  const nebState = {
    name: '',
    elements: null,
    coordsR: null,
    coordsP: null,
    cell: null,
    charge: 0,
    multiplicity: 1,
    asmSplit: null,
    nImages: 11,
    relaxEndpoints: true,
    runDimer: true,
    runIrc: true,
    runAsm: true,
    running: false,
    status: '',
    isError: false,
    liveProgress: null,
    result: null,
    activeImage: 0,
    chartTab: 'mep',
    modeAnimRaf: 0,
    modeAnimOn: false,
  };

  function stopModeAnim() {
    if (nebState.modeAnimRaf) {
      cancelAnimationFrame(nebState.modeAnimRaf);
      nebState.modeAnimRaf = 0;
    }
    nebState.modeAnimOn = false;
    getScene().setModeVectors(null);
  }

  function startModeAnim() {
    const res = nebState.result;
    if (!res?.dimer?.mode?.length) return;
    stopModeAnim();
    nebState.modeAnimOn = true;
    const base = res.dimer.coordinates;
    const mode = res.dimer.mode;
    const scene = getScene();
    scene.setModeVectors(mode, { color: '#0f766e', scale: 1.8 });
    let maxA = 0;
    for (const v of mode) maxA = Math.max(maxA, Math.hypot(v[0], v[1], v[2]));
    const amp = maxA > 1e-6 ? 0.32 / maxA : 0;
    const t0 = performance.now();
    const tick = (now) => {
      if (!nebState.modeAnimOn) return;
      const phase = Math.sin(((now - t0) / 1000) * Math.PI * 2.2) * amp;
      const displaced = base.map((p, i) => [p[0] + phase * mode[i][0], p[1] + phase * mode[i][1], p[2] + phase * mode[i][2]]);
      scene.positions(displaced, null, res.cell ?? null, null, true);
      nebState.modeAnimRaf = requestAnimationFrame(tick);
    };
    nebState.modeAnimRaf = requestAnimationFrame(tick);
  }

  function showNebImage(idx) {
    const res = nebState.result;
    if (!res?.images?.length) return;
    stopModeAnim();
    const clamped = Math.max(0, Math.min(res.images.length - 1, idx));
    nebState.activeImage = clamped;
    getScene().positions(res.images[clamped], null, res.cell ?? null);
    if (clamped === res.peakIdx && res.dimer?.mode) {
      getScene().setModeVectors(res.dimer.mode, { color: '#0f766e', scale: 1.65 });
    }
    renderPanel();
  }

  function readSidebarNebOpts() {
    const nSel = byId('ts-nimages');
    if (nSel) nebState.nImages = Number(nSel.value) || 11;
    const rChk = byId('ts-relax-rp');
    if (rChk) nebState.relaxEndpoints = rChk.checked;
    const dChk = byId('ts-dimer');
    if (dChk) nebState.runDimer = dChk.checked;
    const iChk = byId('ts-irc');
    if (iChk) nebState.runIrc = iChk.checked;
    const aChk = byId('ts-asm');
    if (aChk) nebState.runAsm = aChk.checked;
  }

  async function runNebDemo(demoId) {
    if (nebState.running || activeLabRun) return;
    stopModeAnim();
    readSidebarNebOpts();
    nebState.status = demoId === 'sn2'
      ? 'Loading Cl⁻ + CH₃Cl (Sₙ2)…'
      : demoId === 'formic'
        ? 'Loading (HCOOH)₂ double proton transfer…'
        : 'Loading Pd(PMe₃)₂ + PhI…';
    nebState.isError = false;
    openPanel('neb');
    try {
      let demo;
      if (demoId === 'sn2') {
        demo = makeSn2Demo();
      } else if (demoId === 'formic') {
        demo = makeFormicDimerDemo();
      } else {
        const pdData = await requestJson('paper-data/pd-oxidative-addition.json');
        demo = buildPdOxAddDemo(pdData);
      }
      Object.assign(nebState, {
        name: demo.shortName,
        elements: demo.elements,
        coordsR: demo.coordsR,
        coordsP: demo.coordsP,
        cell: null,
        charge: demo.charge,
        multiplicity: demo.multiplicity,
        asmSplit: demo.asmSplit,
        runAsm: demo.runAsm ?? nebState.runAsm,
        nImages: demo.nImages,
        relaxEndpoints: demo.relaxEndpoints,
        chartTab: 'mep',
        result: null,
        liveProgress: null,
        isError: false,
      });
      loadMolecule({
        id: demo.id,
        name: demo.shortName,
        formula: demo.formula,
        charge: demo.charge,
        multiplicity: demo.multiplicity,
        elements: demo.elements,
        coordinates: demo.coordsR,
        source: demo.description,
      }, { charge: demo.charge, multiplicity: demo.multiplicity }, { preselect: false, preserveWorkflow: true });
      await executeNebRun();
    } catch (err) {
      nebState.status = err.message;
      nebState.isError = true;
      renderPanel();
    }
  }

  function captureNebEndpoint(which) {
    const mol = getMolecule();
    if (!mol) { flash('Load a structure first.'); return; }
    const shown = getShown();
    const coords = (shown?.structure === mol && shown.result?.frames?.length)
      ? shown.result.frames[+byId('scrub').value].map((p) => [...p])
      : mol.coordinates.map((p) => [...p]);
    const cfg = getSettings();
    if (which === 'R' || !nebState.elements || nebState.elements.length !== mol.elements.length) {
      nebState.elements = mol.elements.slice();
      nebState.cell = mol.cell ? mol.cell.map((r) => [...r]) : null;
      nebState.charge = mol.cell ? 0 : (Number.isInteger(cfg.charge) ? cfg.charge : (mol.charge ?? 0));
      nebState.multiplicity = mol.cell ? 1 : (cfg.multiplicity ?? mol.multiplicity ?? 1);
      nebState.name = mol.name;
      nebState.asmSplit = null;
    }
    if (which === 'R') {
      nebState.coordsR = coords;
      flash(`Captured Reactant (${mol.elements.length} atoms).`);
    } else {
      nebState.coordsP = coords;
      flash(`Captured Product (${mol.elements.length} atoms).`);
    }
    syncSidebarState();
    onSidebarChange?.();
  }

  function pickCustomNebXyz(which) {
    const inp = document.createElement('input');
    inp.type = 'file'; inp.accept = '.xyz,text/plain';
    inp.onchange = async () => {
      const f = inp.files[0]; if (!f) return;
      try {
        const parsed = await parseXYZ(await f.text(), f.name.replace(/\.xyz$/i, ''));
        if (which === 'R') {
          nebState.elements = parsed.elements;
          nebState.coordsR = parsed.coordinates;
          nebState.charge = parsed.charge;
          nebState.multiplicity = parsed.multiplicity;
          nebState.cell = null; nebState.asmSplit = null;
          nebState.name = parsed.name;
          loadMolecule(parsed, undefined, { preselect: false, preserveWorkflow: true });
        } else {
          nebState.coordsP = parsed.coordinates;
          if (!nebState.elements) { nebState.elements = parsed.elements; nebState.charge = parsed.charge; nebState.multiplicity = parsed.multiplicity; }
        }
        flash(`Loaded ${which === 'R' ? 'Reactant' : 'Product'} (${parsed.elements.length} atoms).`);
      } catch (err) {
        flash(err.message);
      }
      syncSidebarState();
      onSidebarChange?.();
    };
    inp.click();
  }

  function launchFromBondEvent(ev) {
    if (nebState.running || activeLabRun) { flash('Wait for the current workflow to finish, or click Stop first.'); return; }
    const shown = getShown();
    const mol = getMolecule();
    if (!shown?.result?.frames?.length || !mol) return;
    const frames = shown.result.frames;
    const F = frames.length;
    const pad = Math.max(2, Math.min(8, Math.floor(F * 0.05)));
    const fR = Math.max(0, ev.frame - pad);
    const fP = Math.min(F - 1, ev.frame + pad);
    const cfg = shown.config ?? getSettings();
    Object.assign(nebState, {
      name: `${mol.name} · ${ev.label} ${ev.type}`,
      elements: mol.elements.slice(),
      coordsR: frames[fR].map((p) => [...p]),
      coordsP: frames[fP].map((p) => [...p]),
      cell: (shown.result.cells?.[ev.frame] ?? mol.cell) ? (shown.result.cells?.[ev.frame] ?? mol.cell).map((r) => [...r]) : null,
      charge: mol.cell ? 0 : (cfg.charge ?? mol.charge ?? 0),
      multiplicity: mol.cell ? 1 : (cfg.multiplicity ?? mol.multiplicity ?? 1),
      asmSplit: null,
      relaxEndpoints: true,
      result: null,
      status: `Finding transition state for ${ev.label} ${ev.type} (frames ${fR + 1} → ${fP + 1})…`,
      isError: false,
    });
    const presetSel = byId('ts-preset');
    if (presetSel) presetSel.value = 'custom';
    selectMethod?.('ts');
    syncSidebarState();
    openPanel('neb');
    executeNebRun();
  }

  async function executeNebRun() {
    if (!nebState.coordsR || !nebState.coordsP || !nebState.elements) {
      flash('Capture or upload both a Reactant and Product first.');
      return;
    }
    stopModeAnim();
    nebState.running = true;
    nebState.isError = false;
    nebState.result = null;
    nebState.liveProgress = null;
    nebState.status = 'Building reaction path and locating transition state…';
    openPanel('neb');
    onWorkflowBusy?.(true, { label: 'Finding transition state…', cancel: cancelLabWorkerRun });
    const cfg = getSettings();
    try {
      const res = await startLabWorkerRun('neb', {
        elements: nebState.elements,
        coordsR: nebState.coordsR,
        coordsP: nebState.coordsP,
        cell: nebState.cell,
        charge: nebState.charge,
        multiplicity: nebState.multiplicity,
        model: cfg.model || 'so3lr-tauri-m',
        engine: getBrowserForces(),
        nImages: nebState.nImages,
        relaxEndpoints: nebState.relaxEndpoints,
        runDimer: nebState.runDimer,
        runIrc: nebState.runIrc,
        runAsm: nebState.runAsm,
        asmSplit: nebState.asmSplit,
      }, (prog) => {
        nebState.liveProgress = prog;
        if (prog.phase === 'neb') {
          const fm = Number.isFinite(prog.fmax) ? prog.fmax.toFixed(3) : '—';
          const elS = Number.isFinite(prog.elapsedS) ? prog.elapsedS.toFixed(1) : '0.0';
          nebState.status = `Optimizing reaction path (step ${prog.iter ?? 0}/${prog.maxSteps ?? ''} · force ${fm} eV/Å) · ${elS} s`;
          if (prog.images?.[prog.peakIdx]) {
            getScene().positions(prog.images[prog.peakIdx], null, nebState.cell);
          }
        } else if (prog.phase === 'dimer') {
          const fm = Number.isFinite(prog.fmax) ? prog.fmax.toFixed(4) : '—';
          nebState.status = `Refining transition state (step ${prog.step ?? 0}/${prog.maxSteps ?? ''} · force ${fm} eV/Å)`;
          if (prog.coordinates) getScene().positions(prog.coordinates, null, nebState.cell);
        } else if (prog.message) {
          nebState.status = prog.message;
        }
        renderPanel();
      });
      if (!res) {
        nebState.status = 'Reaction barrier search stopped.';
      } else {
        nebState.result = res;
        nebState.activeImage = res.peakIdx;
        nebState.status = `Found transition state in ${res.elapsed_s.toFixed(2)} s${nebState.name ? ` · ${nebState.name}` : ''}`;
        getScene().positions(res.images[res.peakIdx], null, res.cell ?? null);
        if (res.dimer?.mode) getScene().setModeVectors(res.dimer.mode, { color: '#0f766e', scale: 1.65 });
      }
    } catch (err) {
      nebState.status = err.message;
      nebState.isError = true;
    } finally {
      nebState.running = false;
      onWorkflowBusy?.(false);
      renderPanel();
    }
  }

  // ==========================================================================
  // WORKFLOW 3: REACTIVITY & SPIN
  // ==========================================================================
  const elecState = {
    subMode: 'fukui', // 'fukui' | 'marcus' | 'spin' | 'mecp'
    running: false,
    status: '',
    isError: false,
    result: null,
    fukuiLens: 'dual',
    relaxSpin: true,
    mecpA: 1,
    mecpB: 5,
    activeLiicIdx: 7,
  };

  function applyFukuiLens(lensKey) {
    const r = elecState.result;
    if (!r || r.mode !== 'fukui') return;
    elecState.fukuiLens = lensKey;
    const arr = r[lensKey];
    if (!arr) return;
    const isDiv = lensKey === 'dual';
    const maxAbs = Math.max(0.03, ...arr.map((v) => Math.abs(v)));
    const titles = {
      dual: 'Reactivity Δf',
      fPlus: 'Nucleophile target f⁺',
      fMinus: 'Electrophile target f⁻',
      fZero: 'Radical site f⁰',
    };
    setCustomLens('fukui', arr, {
      maxAbs,
      diverging: isDiv,
      title: titles[lensKey] || lensKey,
      unit: 'e',
      negLabel: isDiv ? 'nucleophilic' : 'low',
      posLabel: isDiv ? 'electrophilic' : 'high',
    });
    renderPanel();
  }

  async function runQuickFukui() {
    if (elecState.running || activeLabRun) return;
    let note = '';
    if (needsSmallMolecule(getMolecule())) {
      const pbq = makeBenzoquinoneDemo();
      elecState.status = 'Loading p-Benzoquinone for reactivity mapping…';
      elecState.isError = false;
      openPanel('electronic');
      loadMolecule(pbq, { charge: pbq.charge, multiplicity: pbq.multiplicity }, { preselect: false, preserveWorkflow: true });
      note = 'Loaded p-Benzoquinone · ';
    }
    await executeElectronicRun('fukui', { statusPrefix: note });
  }

  async function runFeSpinCrossing() {
    if (elecState.running || activeLabRun) return;
    let note = '';
    if (getMolecule()?.id !== 'fe-bpy3-spin') {
      elecState.status = 'Loading [Fe(bpy)₃]²⁺ spin-crossover complex…';
      elecState.isError = false;
      openPanel('electronic');
      const ok = await selectExampleById('fe-bpy3-spin', { preserveWorkflow: true });
      if (ok) note = 'Loaded [Fe(bpy)₃]²⁺ · ';
    }
    elecState.mecpA = 1;
    elecState.mecpB = 5;
    elecState.relaxSpin = true;
    await executeElectronicRun('mecp', { statusPrefix: note });
  }

  async function runSafeElectronic(mode) {
    if (elecState.running || activeLabRun) return;
    const sA = byId('elec-spin-a'), sB = byId('elec-spin-b'), rChk = byId('elec-relax-spin');
    if (sA && Number(sA.value)) elecState.mecpA = Number(sA.value);
    if (sB && Number(sB.value)) elecState.mecpB = Number(sB.value);
    if (rChk) elecState.relaxSpin = rChk.checked;
    let note = '';
    if (needsSmallMolecule(getMolecule())) {
      const target = (mode === 'spin' || mode === 'mecp') ? 'fe-bpy3-spin' : 'aspirin';
      const label = target === 'fe-bpy3-spin' ? '[Fe(bpy)₃]²⁺' : 'Aspirin';
      elecState.status = `Loading ${label}…`;
      elecState.isError = false;
      openPanel('electronic');
      const ok = await selectExampleById(target, { preserveWorkflow: true });
      if (ok) note = `Loaded ${label} · `;
    }
    await executeElectronicRun(mode, { statusPrefix: note });
  }

  async function executeElectronicRun(runMode = elecState.subMode, { statusPrefix = '' } = {}) {
    const mol = getMolecule();
    if (!mol || mol.cell) {
      elecState.status = 'Could not load an isolated molecule. Pick Aspirin or [Fe(bpy)₃]²⁺ from Examples.';
      elecState.isError = true;
      openPanel('electronic');
      return;
    }
    elecState.subMode = runMode;
    elecState.running = true;
    elecState.isError = false;
    elecState.result = null;
    elecState.status = runMode === 'fukui'
      ? `${statusPrefix}Computing condensed Fukui indices…`
      : runMode === 'mecp'
        ? `${statusPrefix}Locating spin-state crossing geometry…`
        : `${statusPrefix}Running multi-state evaluation…`;
    openPanel('electronic');
    onWorkflowBusy?.(true, {
      label: runMode === 'fukui' ? 'Mapping reactive sites…' : runMode === 'mecp' ? 'Finding spin crossing…' : 'Computing electronic states…',
      cancel: cancelLabWorkerRun,
    });
    const cfg = getSettings();
    const effCharge = Number.isInteger(cfg.charge) ? cfg.charge : (mol.charge ?? 0);
    const validSpins = enumerateSpinMultiplicities(mol.elements, effCharge, 3);
    try {
      const res = await startLabWorkerRun('electronic', {
        mode: runMode,
        structure: {
          id: mol.id,
          name: mol.name,
          elements: mol.elements,
          coordinates: mol.coordinates,
          charge: effCharge,
          multiplicity: cfg.multiplicity ?? mol.multiplicity,
        },
        model: cfg.model || 'so3lr-tauri-m',
        engine: getBrowserForces(),
        charge: effCharge,
        multiplicity: cfg.multiplicity ?? mol.multiplicity,
        spinStates: validSpins,
        relaxSpin: elecState.relaxSpin,
        mecpStateA: validSpins.includes(elecState.mecpA) ? elecState.mecpA : validSpins[0],
        mecpStateB: validSpins.includes(elecState.mecpB) ? elecState.mecpB : validSpins.at(-1),
      }, (prog) => {
        if (prog.phase === 'mecp') {
          const de = Number.isFinite(prog.dE_eV) ? Math.abs(prog.dE_eV).toExponential(1) : '—';
          elecState.status = `Locating spin crossing (step ${prog.step ?? 0}/${prog.maxSteps ?? ''} · gap ${de} eV)`;
          if (prog.coordinates) getScene().positions(prog.coordinates, null, null);
        } else if (prog.message) {
          elecState.status = prog.message;
        }
        renderPanel();
      });
      if (!res) {
        elecState.status = 'Calculation stopped.';
      } else {
        elecState.result = res;
        const timeStr = res.elapsed_s < 0.5 ? `${Math.round(res.elapsed_s * 1000)} ms` : `${res.elapsed_s.toFixed(2)} s`;
        elecState.status = `${statusPrefix}Completed on ${mol.name} in ${timeStr}.`;
        if (res.mode === 'fukui' && res.dual) {
          applyFukuiLens('dual');
        } else if (res.mode === 'mecp' && res.liic) {
          elecState.activeLiicIdx = res.liic.mecpIndex;
          getScene().positions(res.liic.frames[res.liic.mecpIndex], null, null);
        }
      }
    } catch (err) {
      elecState.status = err.message;
      elecState.isError = true;
    } finally {
      elecState.running = false;
      onWorkflowBusy?.(false);
      renderPanel();
    }
  }

  // ==========================================================================
  // WORKFLOW 4: GAS CAPTURE (MOF)
  // ==========================================================================
  const widomState = {
    gasA: 'CO2',
    gasB: 'N2',
    samples: 400,
    temperature_K: 298.15,
    flexibleHost: false,
    stripGuests: true,
    running: false,
    status: '',
    isError: false,
    porePreview: null,
    poreSourceId: null,
    result: null,
    activeCloudGas: 'CO2',
    cloudOn: true,
  };

  function showCloudForGas(gasId) {
    const gr = widomState.result?.gasResults?.[gasId];
    if (!gr?.cloud?.voxels?.length) return;
    widomState.activeCloudGas = gasId;
    widomState.cloudOn = true;
    getScene().setAdsorptionCloud(gr.cloud.voxels, { alpha: 0.56 });
  }

  function readSidebarMofOpts() {
    const ga = byId('mof-gas-a'), gb = byId('mof-gas-b'), ms = byId('mof-samples'), mt = byId('mof-temp'), mf = byId('mof-flex');
    if (ga?.value) widomState.gasA = ga.value;
    if (gb?.value) widomState.gasB = gb.value;
    if (ms?.value) widomState.samples = Number(ms.value) || 400;
    if (mt?.valueAsNumber >= 50 && mt.valueAsNumber <= 1000) widomState.temperature_K = mt.valueAsNumber;
    if (mf) widomState.flexibleHost = mf.checked;
  }

  async function runZif8Demo() {
    if (widomState.running || activeLabRun) return;
    readSidebarMofOpts();
    widomState.stripGuests = true;
    widomState.cloudOn = true;
    widomState.activeCloudGas = widomState.gasA || 'CO2';

    const cur = getMolecule();
    const alreadyZif8 = Boolean(cur?.cell && String(cur.id || '').startsWith('zif8-co2-300'));
    if (!alreadyZif8) {
      widomState.status = 'Loading ZIF-8 framework (stripping guest CO₂)…';
      widomState.isError = false;
      openPanel('widom');
      await selectExampleById('zif8-co2-300', { preserveWorkflow: true });
    }
    // ZIF-8 N2 physisorption requires Tauri-M or Tauri-L (Tauri-S overbinds N2 at pore walls)
    const curModel = getSettings().model;
    const demoModel = curModel === 'so3lr-tauri-l' ? 'so3lr-tauri-l' : 'so3lr-tauri-m';
    await executeWidomRun({ modelOverride: demoModel });
  }

  async function runCustomWidom() {
    if (widomState.running || activeLabRun) return;
    readSidebarMofOpts();
    if (!getMolecule()?.cell) {
      widomState.status = 'No periodic MOF loaded — loading ZIF-8…';
      widomState.isError = false;
      openPanel('widom');
      await selectExampleById('zif8-co2-300', { preserveWorkflow: true });
    }
    const curModel = getSettings().model;
    const isZif8 = String(getMolecule()?.id || '').startsWith('zif8-co2-300');
    const override = isZif8 && curModel === 'so3lr-tauri-s' ? 'so3lr-tauri-m' : null;
    await executeWidomRun({ modelOverride: override });
  }

  async function executeWidomRun({ modelOverride = null } = {}) {
    const mol = getMolecule();
    if (!mol?.cell) {
      widomState.status = 'Load a periodic MOF structure (.cif / .extxyz) or choose the ZIF-8 preset.';
      widomState.isError = true;
      openPanel('widom');
      return;
    }
    widomState.running = true;
    widomState.isError = false;
    widomState.result = null;
    widomState.cloudOn = true;
    widomState.status = 'Analyzing pore geometry and sampling gas binding sites…';
    openPanel('widom');
    onWorkflowBusy?.(true, { label: 'Sampling MOF pores…', cancel: cancelLabWorkerRun });
    const cfg = getSettings();
    const gases = widomState.gasB && widomState.gasB !== 'none' && widomState.gasB !== widomState.gasA
      ? [widomState.gasA, widomState.gasB]
      : [widomState.gasA];
    try {
      const res = await startLabWorkerRun('widom', {
        structure: {
          id: mol.id,
          name: mol.name,
          elements: mol.elements,
          coordinates: mol.coordinates,
          cell: mol.cell,
          pbc: [true, true, true],
        },
        gases,
        samplesPerGas: widomState.samples,
        temperature_K: widomState.temperature_K,
        model: modelOverride || cfg.model || 'so3lr-tauri-m',
        engine: getBrowserForces(),
        flexibleHost: widomState.flexibleHost,
        stripGuests: widomState.stripGuests,
      }, (prog) => {
        if (prog.phase === 'widom') {
          const qStr = Number.isFinite(prog.Q_st0_kJ) ? prog.Q_st0_kJ.toFixed(1) : '—';
          const elS = Number.isFinite(prog.elapsedS) ? prog.elapsedS.toFixed(1) : '0.0';
          widomState.status = `Sampling ${prog.gasName} (${prog.done}/${prog.total} insertions · Q_st⁰ ≈ ${qStr} kJ/mol) · ${elS} s`;
          if (prog.cloudVoxels && widomState.cloudOn) {
            getScene().setAdsorptionCloud(prog.cloudVoxels, { alpha: 0.54 });
          }
        } else if (prog.message) {
          widomState.status = prog.message;
        }
        renderPanel();
      });
      if (!res) {
        widomState.status = 'Gas adsorption run stopped.';
      } else {
        widomState.result = res;
        widomState.activeCloudGas = res.gases[0];
        widomState.cloudOn = true;
        const hostNote = res.strippedGuests ? ` (removed ${res.guestSummary})` : '';
        widomState.status = `Completed in ${res.elapsed_s.toFixed(2)} s${hostNote}.`;
        loadMolecule(res.host, undefined, { preselect: false, preserveWorkflow: true });
        showCloudForGas(widomState.activeCloudGas);
      }
    } catch (err) {
      widomState.status = err.message;
      widomState.isError = true;
    } finally {
      widomState.running = false;
      onWorkflowBusy?.(false);
      renderPanel();
    }
  }

  // ==========================================================================
  // SIDEBAR WORKFLOW WIRING (#ts-extra, #reactivity-extra, #mof-extra)
  // ==========================================================================
  function initSidebarControls() {
    // Populate MOF gas selectors once
    const ga = byId('mof-gas-a'), gb = byId('mof-gas-b');
    if (ga && !ga.options.length) {
      for (const [id, p] of Object.entries(GUEST_PROBES)) {
        ga.append(new Option(p.name, id, id === 'CO2', id === 'CO2'));
      }
    }
    if (gb && !gb.options.length) {
      gb.append(new Option('None (single gas)', 'none', false, false));
      for (const [id, p] of Object.entries(GUEST_PROBES)) {
        gb.append(new Option(p.name, id, id === 'N2', id === 'N2'));
      }
    }

    // TS custom endpoint capture & upload buttons
    const capR = byId('ts-cap-r'), capP = byId('ts-cap-p'), upR = byId('ts-up-r'), upP = byId('ts-up-p');
    if (capR) capR.onclick = () => captureNebEndpoint('R');
    if (capP) capP.onclick = () => captureNebEndpoint('P');
    if (upR) upR.onclick = () => pickCustomNebXyz('R');
    if (upP) upP.onclick = () => pickCustomNebXyz('P');

    // Reactivity <details> buttons
    const bMarcus = byId('elec-run-marcus'), bSpin = byId('elec-run-spin'), bCustomMecp = byId('elec-run-custom-mecp');
    if (bMarcus) bMarcus.onclick = () => runSafeElectronic('marcus');
    if (bSpin) bSpin.onclick = () => runSafeElectronic('spin');
    if (bCustomMecp) bCustomMecp.onclick = () => runSafeElectronic('mecp');

    // MOF custom host upload
    const bUploadMof = byId('mof-upload-cif');
    if (bUploadMof) {
      bUploadMof.onclick = () => {
        const inp = document.createElement('input');
        inp.type = 'file'; inp.accept = '.cif,.extxyz,.xyz,text/plain';
        inp.onchange = async () => {
          const f = inp.files[0]; if (!f) return;
          try {
            const text = await f.text();
            let loaded;
            if (/\.cif$/i.test(f.name)) {
              loaded = parseCIF(text, f.name.replace(/\.cif$/i, ''));
            } else {
              const parsed = await parseTrajectoryXYZ(text, { name: f.name.replace(/\.(ext)?xyz$/i, '') });
              loaded = parsed.structure;
            }
            if (!loaded.cell) throw new Error('Uploaded structure must include a 3D periodic unit cell.');
            loadMolecule(loaded, undefined, { preselect: false, preserveWorkflow: true });
            const targetSel = byId('mof-target');
            if (targetSel) targetSel.value = 'current';
            widomState.poreSourceId = null;
            syncSidebarState();
            onSidebarChange?.();
            flash(`Loaded periodic MOF "${loaded.name}" (${loaded.elements.length} atoms).`);
          } catch (err) {
            flash(err.message);
          }
        };
        inp.click();
      };
    }
  }

  function syncSidebarState() {
    const mol = getMolecule();

    // 1. TS custom wrap
    const tsPreset = byId('ts-preset')?.value || 'sn2';
    const tsCustomWrap = byId('ts-custom-wrap');
    if (tsCustomWrap) tsCustomWrap.hidden = tsPreset !== 'custom';
    const capR = byId('ts-cap-r'), capP = byId('ts-cap-p'), tsStat = byId('ts-custom-status');
    if (capR) {
      capR.textContent = nebState.coordsR ? 'Reactant set' : 'Capture reactant';
      capR.classList.toggle('done', Boolean(nebState.coordsR));
    }
    if (capP) {
      capP.textContent = nebState.coordsP ? 'Product set' : 'Capture product';
      capP.classList.toggle('done', Boolean(nebState.coordsP));
    }
    if (tsStat) {
      if (nebState.coordsR && nebState.coordsP) {
        tsStat.textContent = `Ready: ${nebState.name || 'custom reaction'} (${nebState.elements?.length ?? 0} atoms).`;
      } else if (nebState.coordsR) {
        tsStat.textContent = `Reactant set (${nebState.elements?.length ?? 0} atoms). Edit into product in 2D, then click Capture product.`;
      } else {
        tsStat.textContent = 'Capture the current geometry as reactant, edit into product, or upload two XYZ files.';
      }
    }

    // 2. Reactivity note & valid spin multiplicities
    const rMode = byId('reactivity-mode')?.value || 'fukui';
    const rNote = byId('reactivity-note');
    if (rNote) {
      if (rMode === 'mecp') {
        rNote.textContent = mol?.id === 'fe-bpy3-spin'
          ? 'Locates the singlet–quintet crossing along Fe–N breathing on [Fe(bpy)₃]²⁺.'
          : 'Loads [Fe(bpy)₃]²⁺ and locates the singlet–quintet spin crossing.';
      } else {
        rNote.textContent = needsSmallMolecule(mol)
          ? 'Loads p-benzoquinone and computes condensed Fukui indices (Δf).'
          : `Computes condensed Fukui indices (Δf) on ${mol.name}.`;
      }
    }
    const sA = byId('elec-spin-a'), sB = byId('elec-spin-b');
    if (sA && sB) {
      const cfg = getSettings();
      const effCharge = mol && !mol.cell ? (Number.isInteger(cfg.charge) ? cfg.charge : (mol.charge ?? 0)) : 0;
      const validSpins = mol && !mol.cell ? enumerateSpinMultiplicities(mol.elements, effCharge, 4) : [1, 3, 5];
      if (!validSpins.includes(elecState.mecpA)) elecState.mecpA = validSpins[0] ?? 1;
      if (!validSpins.includes(elecState.mecpB) || elecState.mecpB === elecState.mecpA) elecState.mecpB = validSpins.at(-1) ?? 3;
      const sig = validSpins.join(',');
      if (sA.dataset.sig !== sig) {
        sA.dataset.sig = sig;
        sA.replaceChildren(...validSpins.map((m) => new Option(spinLabel(m), String(m), m === elecState.mecpA, m === elecState.mecpA)));
      }
      if (sB.dataset.sig !== sig) {
        sB.dataset.sig = sig;
        sB.replaceChildren(...validSpins.map((m) => new Option(spinLabel(m), String(m), m === elecState.mecpB, m === elecState.mecpB)));
      }
      sA.value = String(elecState.mecpA);
      sB.value = String(elecState.mecpB);
    }

    // 3. MOF note
    const mTarget = byId('mof-target')?.value || 'zif8';
    const mNote = byId('mof-note');
    if (mNote) {
      if (mTarget === 'zif8') {
        mNote.textContent = 'Loads ZIF-8, removes guest CO₂, and samples CO₂/N₂ adsorption with Tauri-M.';
      } else if (mol?.cell) {
        mNote.textContent = `Host: ${mol.name} (${mol.elements.length} atoms, periodic cell).`;
      } else {
        mNote.textContent = 'Current structure is not periodic. Upload a CIF framework below or choose ZIF-8.';
      }
    }
  }

  async function runSidebarWorkflow(method) {
    if (method === 'ts') {
      const preset = byId('ts-preset')?.value || 'sn2';
      if (preset === 'sn2' || preset === 'formic') {
        await runNebDemo(preset);
      } else {
        readSidebarNebOpts();
        await executeNebRun();
      }
    } else if (method === 'reactivity') {
      const mode = byId('reactivity-mode')?.value || 'fukui';
      if (mode === 'mecp') await runFeSpinCrossing();
      else await runQuickFukui();
    } else if (method === 'mof') {
      const target = byId('mof-target')?.value || 'zif8';
      if (target === 'zif8') await runZif8Demo();
      else await runCustomWidom();
    }
  }

  // ==========================================================================
  // RENDER PANEL (SINGLE CRISP WORKFLOW RESULTS CARD — ZERO DUPLICATE TABS/HERO)
  // ==========================================================================
  function makeExportMenu(items) {
    const det = el('details', 'lab-export-menu');
    const sum = document.createElement('summary');
    sum.append(glyph('save'), el('span', '', 'Export'), glyph('down'));
    const list = el('div', 'lab-export-list');
    for (const [label, fn] of items) {
      const b = el('button', '', label);
      b.type = 'button';
      b.onclick = () => { det.open = false; fn(); };
      list.append(b);
    }
    det.append(sum, list);
    return det;
  }

  function renderPanel() {
    if (!activePanelMode) return;
    panelEl.replaceChildren();

    const nebSub = [nebState.name, nebState.result ? `${nebState.result.elapsed_s.toFixed(2)} s` : ''].filter(Boolean).join(' · ');
    const elecTime = elecState.result
      ? (elecState.result.elapsed_s < 0.5 ? `${Math.round(elecState.result.elapsed_s * 1000)} ms` : `${elecState.result.elapsed_s.toFixed(2)} s`)
      : '';
    const elecSub = [getMolecule()?.name, elecTime].filter(Boolean).join(' · ');
    const widomSub = [
      widomState.result?.host?.name || getMolecule()?.name,
      widomState.result ? `${widomState.result.elapsed_s.toFixed(2)} s` : '',
    ].filter(Boolean).join(' · ');
    const meta = activePanelMode === 'neb'
      ? { icon: 'scan', title: 'Reaction barrier (TS)', sub: nebSub, busy: nebState.running }
      : activePanelMode === 'electronic'
        ? { icon: 'spark', title: 'Reactivity & spin crossing', sub: elecSub, busy: elecState.running }
        : { icon: 'cloud', title: 'Gas adsorption (MOF)', sub: widomSub, busy: widomState.running };

    const head = el('div', 'lab-panel-head');
    const titleWrap = el('div', 'lab-panel-title');
    titleWrap.append(glyph(meta.icon), el('h2', '', meta.title));
    if (meta.sub) titleWrap.append(el('span', 'lab-panel-sub', meta.sub));

    const headActions = el('div', 'lab-panel-head-actions');
    if (meta.busy) {
      const stopBtn = el('button', 'lab-btn danger', 'Stop');
      stopBtn.type = 'button';
      stopBtn.onclick = () => cancelLabWorkerRun();
      headActions.append(stopBtn);
    }
    const runBtn = el('button', 'inspector-switch-btn');
    runBtn.type = 'button';
    runBtn.title = 'Back to Run settings';
    runBtn.append(glyph('panel'), el('span', '', 'Run'));
    runBtn.onclick = () => {
      closePanel();
      onSwitchToRun?.();
    };
    headActions.append(runBtn);
    const closeBtn = el('button', 'close');
    closeBtn.type = 'button';
    closeBtn.setAttribute('aria-label', 'Close workflow results');
    closeBtn.append(glyph('x'));
    closeBtn.onclick = () => closePanel();
    headActions.append(closeBtn);
    head.append(titleWrap, headActions);

    const body = el('div', 'lab-panel-body');
    if (activePanelMode === 'neb') renderNebBody(body);
    else if (activePanelMode === 'electronic') renderElectronicBody(body);
    else if (activePanelMode === 'widom') renderWidomBody(body);

    panelEl.append(head, body);
  }

  // --------------------------------------------------------------------------
  // PANEL: REACTION BARRIER (TS)
  // --------------------------------------------------------------------------
  function renderNebBody(body) {
    const busy = nebState.running;

    if (nebState.status && (busy || nebState.isError || !nebState.result)) {
      body.append(el('div', 'lab-status' + (nebState.isError ? ' is-error' : ''), nebState.status));
    }

    if (busy && nebState.liveProgress?.energies?.length > 2) {
      const lp = nebState.liveProgress;
      const e0 = lp.energies[0];
      const rel = lp.energies.map((e) => (e - e0) * EV_TO_KCAL_MOL);
      const card = el('div', 'lab-card');
      const liveHead = el('div', 'lab-card-head');
      liveHead.append(el('h4', '', `Reaction energy profile (step ${lp.iter ?? 0})`));
      card.append(
        liveHead,
        renderLineChart({
          xVals: rel.map((_, i) => i),
          series: [{ label: 'Energy ΔE', color: '#ae4e18', values: rel, bold: true }],
          xLabel: 'Path image',
          yLabel: 'ΔE (kcal/mol)',
          highlightIdx: lp.peakIdx,
          highlightLabel: `Peak ${Math.max(...rel).toFixed(1)} kcal/mol`,
        }),
      );
      body.append(card);
    }

    const r = nebState.result;
    if (!r) return;

    const metrics = el('div', 'lab-metrics lab-metrics-3');

    const m1 = el('div', 'lab-metric');
    m1.append(
      el('small', '', 'Barrier ΔE‡'),
      el('strong', '', `${r.barrierFwd_kcal.toFixed(2)} kcal/mol`),
      el('span', '', `Reverse ${r.barrierRev_kcal.toFixed(2)} kcal/mol`),
    );

    const m2 = el('div', 'lab-metric');
    const thermLabel = Math.abs(r.reactionEnergy_kcal) < 0.25
      ? 'Thermoneutral'
      : r.reactionEnergy_kcal < 0 ? 'Exothermic' : 'Endothermic';
    const ircTag = r.irc ? (r.irc.connectsRP ? ' · IRC verified' : ' · Check endpoints') : '';
    m2.append(
      el('small', '', 'Reaction ΔE'),
      el('strong', '', `${fmtSigned(r.reactionEnergy_kcal, 2)} kcal/mol`),
      el('span', '', `${thermLabel}${ircTag}`),
    );

    const m3 = el('div', 'lab-metric');
    const freqText = r.dimer?.imagFreq_cm1 > 0
      ? `${r.dimer.imagFreq_cm1.toFixed(0)}i cm⁻¹`
      : (r.dimer ? 'Saddle found' : 'Peak image');
    m3.append(el('small', '', 'Imaginary mode ν‡'), el('strong', '', freqText));
    if (r.dimer?.mode) {
      const animBtn = el('button', 'lab-kpi-btn');
      animBtn.type = 'button';
      animBtn.setAttribute('aria-pressed', String(nebState.modeAnimOn));
      animBtn.append(glyph(nebState.modeAnimOn ? 'pause' : 'play'), el('span', '', nebState.modeAnimOn ? 'Stop animation' : 'Animate TS mode'));
      animBtn.onclick = () => {
        if (nebState.modeAnimOn) stopModeAnim();
        else { nebState.activeImage = r.peakIdx; startModeAnim(); }
        renderPanel();
      };
      m3.append(animBtn);
    } else {
      m3.append(el('span', '', `${r.elapsed_s.toFixed(2)} s`));
    }

    metrics.append(m1, m2, m3);
    body.append(metrics);

    const scrub = el('div', 'lab-scrubber');
    const range = document.createElement('input');
    range.type = 'range'; range.min = '0'; range.max = String(r.images.length - 1); range.value = String(nebState.activeImage);
    range.oninput = () => showNebImage(+range.value);
    const stepTag = nebState.activeImage === r.peakIdx
      ? 'Transition state'
      : nebState.activeImage === 0 ? 'Reactant'
        : nebState.activeImage === r.images.length - 1 ? 'Product'
          : `Step ${nebState.activeImage}/${r.images.length - 1}`;
    scrub.append(
      el('span', '', 'Reactant'),
      range,
      el('span', '', 'Product'),
      el('span', 'lab-scrubber-readout', `${stepTag} · ${fmtSigned(r.rel_kcal[nebState.activeImage], 1)} kcal/mol`),
    );
    body.append(scrub);

    const chartCard = el('div', 'lab-card');
    const cHead = el('div', 'lab-card-head');
    if (r.asm) {
      const seg = el('div', 'lab-segment');
      const bMep = el('button', '', 'Reaction profile');
      bMep.type = 'button'; bMep.setAttribute('aria-pressed', String(nebState.chartTab === 'mep'));
      bMep.onclick = () => { nebState.chartTab = 'mep'; renderPanel(); };
      const bAsm = el('button', '', 'Fragment strain (ASM)');
      bAsm.type = 'button'; bAsm.setAttribute('aria-pressed', String(nebState.chartTab === 'asm'));
      bAsm.onclick = () => { nebState.chartTab = 'asm'; renderPanel(); };
      seg.append(bMep, bAsm);
      cHead.append(seg);
    } else {
      cHead.append(el('h4', '', 'Reaction energy profile'));
    }

    let currentChartSvg = null;
    const exportMenu = makeExportMenu([
      ['TS .xyz', () => download('so3lr-ts.xyz', exportTsXyz(r), 'text/plain')],
      ['MEP .extxyz', () => download('so3lr-mep.extxyz', exportMepExtxyz(r), 'text/plain')],
      ['ORCA input', () => download('so3lr-optts.inp', exportOrcaOptTs(r), 'text/plain')],
      ['PySCF input', () => download('so3lr-optts.py', exportPyscfOptTs(r), 'text/x-python')],
      ['Chart .svg', () => {
        if (currentChartSvg) download('so3lr-mep.svg', new XMLSerializer().serializeToString(currentChartSvg), 'image/svg+xml');
      }],
    ]);
    cHead.append(exportMenu);

    let series;
    if (nebState.chartTab === 'asm' && r.asm) {
      series = [
        { label: 'Total ΔE', color: '#1e293b', values: r.asm.dE_total_kcal, bold: true },
        { label: `Strain (${r.asm.formulaA})`, color: '#d97706', values: r.asm.dE_strainA_kcal, dashed: true },
        { label: `Strain (${r.asm.formulaB})`, color: '#dc2626', values: r.asm.dE_strainB_kcal, dashed: true },
        { label: 'Interaction', color: '#0284c7', values: r.asm.dE_int_kcal, bold: true },
      ];
    } else {
      series = [
        { label: 'Total ΔE', color: '#ae4e18', values: r.rel_kcal, bold: true },
        ...(r.components ? [
          { label: 'Short-range', color: '#6366f1', values: r.components.sr_zbl_kcal, dashed: true, dots: false },
          { label: 'Electrostatics', color: '#0284c7', values: r.components.elec_kcal, dashed: true, dots: false },
          { label: 'Dispersion', color: '#0f766e', values: r.components.disp_kcal, dashed: true, dots: false },
        ] : []),
      ];
    }
    const leg = el('div', 'lab-legend');
    for (const s of series) {
      const item = el('span', 'lab-legend-item');
      const sw = el('i', 'lab-legend-swatch'); sw.style.background = s.color;
      item.append(sw, el('span', '', s.label));
      leg.append(item);
    }
    currentChartSvg = renderLineChart({
      xVals: r.s_A,
      series,
      xLabel: 'Reaction coordinate (Å)',
      yLabel: 'ΔE (kcal/mol)',
      activeIdx: nebState.activeImage,
      highlightIdx: r.peakIdx,
      highlightLabel: `TS ${r.barrierFwd_kcal.toFixed(1)} kcal/mol`,
      onSelectIndex: (idx) => showNebImage(idx),
    });
    chartCard.append(cHead, leg, currentChartSvg);
    body.append(chartCard);
  }

  // --------------------------------------------------------------------------
  // PANEL: REACTIVITY & SPIN CROSSING
  // --------------------------------------------------------------------------
  function renderElectronicBody(body) {
    const busy = elecState.running;

    if (elecState.status && (busy || elecState.isError || !elecState.result)) {
      body.append(el('div', 'lab-status' + (elecState.isError ? ' is-error' : ''), elecState.status));
    }

    const r = elecState.result;
    if (!r) return;

    if (r.mode === 'fukui') {
      if (r.dual) {
        const guide = el('div', 'lab-color-guide');
        const keys = el('div', 'lab-color-keys');
        const kRed = el('span', 'lab-color-key');
        const dRed = el('i', 'lab-dot'); dRed.style.background = '#d93829';
        kRed.append(dRed, document.createTextNode('Electrophilic '), el('small', '', '(Δf > 0)'));
        const kBlue = el('span', 'lab-color-key');
        const dBlue = el('i', 'lab-dot'); dBlue.style.background = '#2563eb';
        kBlue.append(dBlue, document.createTextNode('Nucleophilic '), el('small', '', '(Δf < 0)'));
        keys.append(kRed, kBlue);

        const seg = el('div', 'lab-segment');
        for (const [key, lbl] of [['dual', 'Dual Δf'], ['fPlus', 'f⁺'], ['fMinus', 'f⁻'], ['fZero', 'f⁰']]) {
          const b = el('button', '', lbl);
          b.type = 'button'; b.setAttribute('aria-pressed', String(elecState.fukuiLens === key));
          b.onclick = () => applyFukuiLens(key);
          seg.append(b);
        }
        const clr = el('button', '', 'Clear');
        clr.type = 'button'; clr.onclick = () => clearCustomLens();
        seg.append(clr);
        guide.append(keys, seg);
        body.append(guide);
      }

      const m = el('div', 'lab-metrics lab-metrics-3');
      const addM = (k, v, sub) => {
        const d = el('div', 'lab-metric'); d.append(el('small', '', k), el('strong', '', v), ...(sub ? [el('span', '', sub)] : [])); m.append(d);
      };
      addM('Ionization Energy (IP)', `${r.ip_eV.toFixed(2)} eV`, `${r.ip_kcal.toFixed(1)} kcal/mol`);
      addM('Electron Affinity (EA)', `${r.ea_eV.toFixed(2)} eV`, `${r.ea_kcal.toFixed(1)} kcal/mol`);
      addM('Hardness (η)', `${r.eta_eV.toFixed(2)} eV`, `Electrophilicity ω = ${fmtNum(r.omega_eV, 2)} eV`);
      body.append(m);

      if (r.ranked?.length) {
        const wrap = el('div', 'lab-table-wrap');
        const tbl = el('table', 'lab-table');
        tbl.innerHTML = '<thead><tr><th>Atom</th><th>Charge (e)</th><th>Dual Δf</th><th>Reactivity</th><th>f⁺</th><th>f⁻</th></tr></thead>';
        const tb = document.createElement('tbody');
        for (const row of r.ranked.slice(0, 10)) {
          const tr = el('tr', 'is-click');
          const bCls = row.character === 'Electrophilic' ? 'elec' : row.character === 'Nucleophilic' ? 'nuc' : 'ambi';
          tr.innerHTML = `<td><b>${row.label}</b></td><td>${fmtSigned(row.q0, 3)}</td><td><b>${fmtSigned(row.dual, 3)}</b></td><td><span class="lab-badge ${bCls}">${row.character}</span></td><td>${row.fPlus.toFixed(3)}</td><td>${row.fMinus.toFixed(3)}</td>`;
          tr.title = 'Click to highlight atom in 3D';
          tr.onclick = () => getScene().setMeasuredAtoms([row.index]);
          tb.append(tr);
        }
        tbl.append(tb);
        wrap.append(tbl);
        body.append(wrap);
      }
    } else if (r.mode === 'marcus') {
      const m = el('div', 'lab-metrics lab-metrics-3');
      const addM = (k, v, sub) => {
        const d = el('div', 'lab-metric'); d.append(el('small', '', k), el('strong', '', v), ...(sub ? [el('span', '', sub)] : [])); m.append(d);
      };
      addM('Hole Reorg. λ_h', `${r.lambdaH_eV.toFixed(3)} eV`, `${r.lambdaH_kcal.toFixed(1)} kcal/mol`);
      addM('Electron Reorg. λ_e', `${r.lambdaE_eV.toFixed(3)} eV`, `${r.lambdaE_kcal.toFixed(1)} kcal/mol`);
      addM('Adiabatic IP / EA', `${r.ipAd_eV.toFixed(2)} / ${r.eaAd_eV.toFixed(2)} eV`, `Relax RMSD ${r.rmsdOx_A.toFixed(2)} / ${r.rmsdRed_A.toFixed(2)} Å`);
      body.append(m);

      const vBar = el('div', 'lab-toolbar');
      const showGeom = (coords, dq, title) => {
        getScene().positions(coords, null, null);
        getScene().setGhostPositions(r.geometries.neutral, { color: '#64748b', alpha: 0.34 });
        if (dq) setCustomLens('deltaq', dq, { title, unit: 'e', negLabel: 'gained e⁻', posLabel: 'lost e⁻' });
        else clearCustomLens();
      };
      const b0 = el('button', 'lab-btn', `Neutral (Q=${r.charge})`);
      b0.type = 'button'; b0.onclick = () => { getScene().setGhostPositions(null); getScene().positions(r.geometries.neutral, null, null); clearCustomLens(); };
      const bP = el('button', 'lab-btn', `Oxidized (Q=${r.charge + 1}) + Δq`);
      bP.type = 'button'; bP.onclick = () => showGeom(r.geometries.oxidized, r.deltaQOx, 'Δq (Ox − Ref)');
      const bM = el('button', 'lab-btn', `Reduced (Q=${r.charge - 1}) + Δq`);
      bM.type = 'button'; bM.onclick = () => showGeom(r.geometries.reduced, r.deltaQRed, 'Δq (Red − Ref)');
      vBar.append(b0, bP, bM);
      body.append(vBar);
    } else if (r.mode === 'mecp' || r.mode === 'spin') {
      if (r.mecp && r.liic) {
        const mecp = r.mecp, liic = r.liic;
        const nameA = liic.labelA.split(' ')[0];
        const nameB = liic.labelB.split(' ')[0];
        const stA = r.states.find((s) => s.multiplicity === mecp.multA);
        const stB = r.states.find((s) => s.multiplicity === mecp.multB);

        const m = el('div', 'lab-metrics lab-metrics-3');
        const addM = (k, v, sub) => {
          const d = el('div', 'lab-metric'); d.append(el('small', '', k), el('strong', '', v), ...(sub ? [el('span', '', sub)] : [])); m.append(d);
        };
        const regimeNote = liic.regime === 'inverted-high' || liic.regime === 'inverted-low'
          ? ' · Marcus inverted regime'
          : '';
        const crossingNote = mecp.converged
          ? `Converged · gap ${Math.abs(mecp.dE_eV).toExponential(1)} eV`
          : (mecp.bracketFound === false
            ? `No 1D crossing bracketed · gap ${Math.abs(mecp.dE_eV).toExponential(1)} eV`
            : `${Math.abs(mecp.dE_eV) < 0.01 ? '' : 'Not converged · '}${mecp.steps} steps · gap ${Math.abs(mecp.dE_eV).toExponential(1)} eV`);
        addM('Spin Crossing', `${nameA} × ${nameB}`, crossingNote);
        addM(`Barrier from ${nameA}`, `${liic.barrierFromA_kcal.toFixed(1)} kcal/mol`, `From ${nameB}: ${liic.barrierFromB_kcal.toFixed(1)} kcal/mol`);
        if (mecp.metalLigand) {
          const mlRange = stA?.metalLigand && stB?.metalLigand
            ? `${nameA} ${stA.metalLigand.mean_A.toFixed(2)} Å → ${nameB} ${stB.metalLigand.mean_A.toFixed(2)} Å${regimeNote}`
            : `${mecp.metalLigand.coordNumber}-coord ${mecp.metalLigand.metalElement}`;
          addM(`${mecp.metalLigand.metalElement}–Ligand Breathing`, `${mecp.metalLigand.mean_A.toFixed(2)} Å at crossing`, mlRange);
        } else {
          addM('Wall time', `${r.elapsed_s.toFixed(2)} s`, r.model);
        }
        body.append(m);

        const activeFrame = liic.frames[elecState.activeLiicIdx] ?? liic.frames[liic.mecpIndex];
        const liveMl = activeFrame ? computeMetalLigandStats(r.elements, activeFrame) : null;
        const scrub = el('div', 'lab-scrubber');
        const range = document.createElement('input');
        range.type = 'range'; range.min = '0'; range.max = String(liic.frames.length - 1); range.value = String(elecState.activeLiicIdx);
        range.oninput = () => {
          elecState.activeLiicIdx = +range.value;
          getScene().positions(liic.frames[elecState.activeLiicIdx], null, null);
          renderPanel();
        };
        const minAIdx = liic.minAIndex ?? 0;
        const minBIdx = liic.minBIndex ?? (liic.frames.length - 1);
        const posLbl = elecState.activeLiicIdx === liic.mecpIndex
          ? 'Crossing (MECP)'
          : elecState.activeLiicIdx === minAIdx ? `${nameA} min`
            : elecState.activeLiicIdx === minBIdx ? `${nameB} min`
              : `Step ${elecState.activeLiicIdx + 1}/${liic.frames.length}`;
        const mlTxt = liveMl ? ` · ${liveMl.metalElement}–L ${liveMl.mean_A.toFixed(2)} Å` : '';
        const leftLbl = liic.regime === 'inverted-low' ? 'Crossing' : nameA;
        const rightLbl = liic.regime === 'inverted-high' ? 'Crossing' : nameB;
        scrub.append(el('span', '', leftLbl), range, el('span', '', rightLbl), el('span', 'lab-scrubber-readout', `${posLbl}${mlTxt}`));
        body.append(scrub);

        const card = el('div', 'lab-card');
        const cHead = el('div', 'lab-card-head');
        const title = mecp.metalLigand
          ? `Spin-state crossing (${mecp.metalLigand.metalElement}–L breathing${liic.regime !== 'normal' ? ' · inverted regime' : ''})`
          : 'Spin-state crossing';
        cHead.append(el('h4', '', title));
        const expBtn = el('button', 'sketch-mini-btn', 'Export crossing .xyz');
        expBtn.type = 'button';
        expBtn.onclick = () => download('so3lr-mecp.xyz', exportMecpXyz(r), 'text/plain');
        cHead.append(expBtn);

        const series = [
          { label: liic.labelA, color: '#2563eb', values: liic.eA_kcal, bold: true },
          { label: liic.labelB, color: '#ae4e18', values: liic.eB_kcal, bold: true },
        ];
        const leg = el('div', 'lab-legend');
        for (const s of series) {
          const item = el('span', 'lab-legend-item');
          const sw = el('i', 'lab-legend-swatch'); sw.style.background = s.color;
          item.append(sw, el('span', '', s.label));
          leg.append(item);
        }
        const xAxisVals = liic.xVals ?? liic.lambdas;
        const xAxisLabel = liic.useMetalX
          ? `Mean ${liic.metalElement}–L bond length (Å)`
          : (liic.regime === 'inverted-high'
            ? `${nameA} → ${nameB} → Crossing`
            : `${nameA} (0) → Crossing → ${nameB} (1)`);
        const chart = renderLineChart({
          xVals: xAxisVals,
          series,
          xLabel: xAxisLabel,
          yLabel: 'ΔE (kcal/mol)',
          activeIdx: elecState.activeLiicIdx,
          highlightIdx: liic.mecpIndex,
          highlightLabel: mecp.metalLigand ? `MECP (${mecp.metalLigand.mean_A.toFixed(2)} Å)` : 'MECP',
          onSelectIndex: (idx) => {
            elecState.activeLiicIdx = idx;
            getScene().positions(liic.frames[idx], null, null);
            renderPanel();
          },
        });
        card.append(cHead, leg, chart);
        body.append(card);
      }

      const wrap = el('div', 'lab-table-wrap');
      const tbl = el('table', 'lab-table');
      tbl.innerHTML = '<thead><tr><th>Spin State</th><th>Vertical ΔE (kcal/mol)</th><th>Relaxed ΔE (kcal/mol)</th><th>Mean M–L (Å)</th></tr></thead>';
      const tb = document.createElement('tbody');
      const gsMl = r.states.find((s) => s.multiplicity === r.groundMultiplicity)?.metalLigand?.mean_A;
      for (const st of r.states) {
        const tr = el('tr', 'is-click' + (st.multiplicity === r.groundMultiplicity ? ' is-selected' : ''));
        const mlStr = st.metalLigand
          ? `${st.metalLigand.mean_A.toFixed(3)}${Number.isFinite(gsMl) ? ` (${fmtSigned(st.metalLigand.mean_A - gsMl, 3)})` : ''}`
          : '—';
        tr.innerHTML = `<td><b>${st.label}</b>${st.multiplicity === r.groundMultiplicity ? ' (ground)' : ''}</td><td>${st.dEVert_kcal.toFixed(2)}</td><td><b>${st.dEAdiab_kcal.toFixed(2)}</b></td><td>${mlStr}</td>`;
        tr.title = 'Click to view relaxed 3D geometry of this spin state';
        tr.onclick = () => {
          const gs = r.states.find((s) => s.multiplicity === r.groundMultiplicity);
          getScene().positions(st.coordinates, null, null);
          getScene().setGhostPositions(gs && gs !== st ? gs.coordinates : null, { color: '#64748b', alpha: 0.34 });
          flash(`Viewing ${st.label} geometry${gs && gs !== st ? ' (ghost: lowest-energy spin state)' : ''}`);
        };
        tb.append(tr);
      }
      tbl.append(tb);
      wrap.append(tbl);
      body.append(wrap);
    }
  }

  // --------------------------------------------------------------------------
  // PANEL: GAS CAPTURE (MOF)
  // --------------------------------------------------------------------------
  function renderWidomBody(body) {
    const busy = widomState.running;

    if (widomState.status && (busy || widomState.isError || !widomState.result)) {
      body.append(el('div', 'lab-status' + (widomState.isError ? ' is-error' : ''), widomState.status));
    }

    const r = widomState.result;
    if (!r) return;

    const tm = el('div', 'lab-metrics lab-metrics-3');
    const addM = (k, v, sub) => {
      const d = el('div', 'lab-metric');
      d.append(el('small', '', k), el('strong', '', v), ...(sub ? [el('span', '', sub)] : []));
      tm.append(d);
    };

    const fmtQst = (st) => {
      const half = st.Q_st0_ci95_kJ?.length === 2 ? 0.5 * (st.Q_st0_ci95_kJ[1] - st.Q_st0_ci95_kJ[0]) : 0;
      return half > 0.05 ? `${st.Q_st0_kJ_mol.toFixed(1)} ± ${half.toFixed(1)} kJ/mol` : `${st.Q_st0_kJ_mol.toFixed(1)} kJ/mol`;
    };
    const g0 = r.gasResults[r.gases[0]];
    addM(
      `${g0.probe.name} Heat Q_st⁰`,
      fmtQst(g0.stats),
      `K_H = ${fmtKh(g0.stats.K_H_mol_kg_bar)} mol/kg/bar`,
    );
    if (r.gases.length >= 2) {
      const g1 = r.gasResults[r.gases[1]];
      addM(
        `${g1.probe.name} Heat Q_st⁰`,
        fmtQst(g1.stats),
        `K_H = ${fmtKh(g1.stats.K_H_mol_kg_bar)} mol/kg/bar`,
      );
      addM(
        `${g0.probe.name}/${g1.probe.name} Selectivity`,
        Number.isFinite(r.selectivity?.ratio) ? `${r.selectivity.ratio.toFixed(1)}×` : '∞',
        `T = ${r.temperature_K} K · LCD ${r.pores.lcd_A.toFixed(1)} Å · PLD ${r.pores.pld_A.toFixed(1)} Å`,
      );
    } else {
      addM('Largest Cavity (LCD)', `${r.pores.lcd_A.toFixed(2)} Å`, `Gate (PLD) ${r.pores.pld_A.toFixed(2)} Å`);
      addM('Accessible Void', `${(r.pores.accessibleFraction * 100).toFixed(1)}%`, `${r.pores.poreVolume_cm3_g.toFixed(2)} cm³/g`);
    }
    body.append(tm);

    // Clean CO2 Cloud | N2 Cloud | Hide segmented toggle + compact Export ▾ menu
    const segRow = el('div', 'lab-segment-row');
    const seg = el('div', 'lab-segment');
    for (const id of r.gases) {
      const gr = r.gasResults[id];
      const b = el('button');
      b.type = 'button';
      b.setAttribute('aria-pressed', String(widomState.cloudOn && widomState.activeCloudGas === id));
      const dot = el('i', 'lab-dot'); dot.style.background = gr.probe.color;
      b.append(dot, el('span', '', `${gr.probe.name} density`));
      b.onclick = () => {
        showCloudForGas(id);
        renderPanel();
      };
      seg.append(b);
    }
    const hideBtn = el('button', '', 'Hide');
    hideBtn.type = 'button';
    hideBtn.setAttribute('aria-pressed', String(!widomState.cloudOn));
    hideBtn.onclick = () => {
      widomState.cloudOn = false;
      getScene().setAdsorptionCloud(null);
      renderPanel();
    };
    seg.append(hideBtn);

    const activeGr = r.gasResults[widomState.activeCloudGas] ?? r.gasResults[r.gases[0]];
    const exportMenu = makeExportMenu([
      [`${activeGr.probe.name} density .cube`, () => download(`${r.host.id}-${activeGr.probe.id}-density.cube`, exportGaussianCube(r.host, activeGr.cloud, { gasName: activeGr.probe.id }), 'text/plain')],
      ['Widom scorecard .csv', () => download(`${r.host.id}-widom-scorecard.csv`, exportWidomCsv(r), 'text/csv')],
    ]);
    segRow.append(seg, exportMenu);
    body.append(segRow);

    if (activeGr?.bindingSites?.length) {
      const sitesGrid = el('div', 'lab-sites');
      for (const site of activeGr.bindingSites) {
        const sc = el('div', 'lab-site-card');
        sc.append(
          el('strong', '', `${activeGr.probe.name} Site #${site.rank} · ${site.dE_kJ_mol.toFixed(1)} kJ/mol`),
          el('div', 'lab-site-meta', `Closest contact: ${site.closestContact} (${site.closestDist_A.toFixed(2)} Å)`),
        );
        const viewBtn = el('button', 'sketch-mini-btn', 'Inspect in 3D');
        viewBtn.type = 'button';
        viewBtn.onclick = () => {
          loadMolecule({
            id: `${r.host.id}-${activeGr.probe.id}-site${site.rank}`,
            name: `${r.host.name} + ${activeGr.probe.name} (Site #${site.rank})`,
            formula: r.host.formula + activeGr.probe.id,
            charge: 0,
            multiplicity: 1,
            elements: site.elements,
            coordinates: site.coordinates,
            cell: r.host.cell,
            pbc: [true, true, true],
            periodic: true,
          }, undefined, { preselect: false, preserveWorkflow: true });
          if (widomState.cloudOn && activeGr.cloud?.voxels?.length) {
            getScene().setAdsorptionCloud(activeGr.cloud.voxels, { alpha: 0.56 });
          }
        };
        sc.append(viewBtn);
        sitesGrid.append(sc);
      }
      body.append(sitesGrid);
    }

    if (activeGr?.convergence?.length >= 2) {
      const card = el('div', 'lab-card');
      const convHead = el('div', 'lab-card-head');
      convHead.append(el('h4', '', `${activeGr.probe.name} adsorption heat convergence`));
      card.append(
        convHead,
        renderLineChart({
          xVals: activeGr.convergence.map((c) => c.m),
          series: [{ label: `${activeGr.probe.name} Q_st⁰`, color: activeGr.probe.color, values: activeGr.convergence.map((c) => c.Q_st0_kJ), bold: true, dots: false }],
          xLabel: `Widom insertions (${activeGr.gpuEvals} evaluated)`,
          yLabel: 'Q_st⁰ (kJ/mol)',
        }),
      );
      body.append(card);
    }
  }

  function onMethodChanged(method) {
    syncSidebarState();
    const map = { ts: 'neb', reactivity: 'electronic', mof: 'widom' };
    const want = map[method] ?? null;
    if (!want && activePanelMode && !activeLabRun) {
      closePanel();
    } else if (want && activePanelMode && activePanelMode !== want && !activeLabRun) {
      closePanel();
    }
  }

  function onMoleculeChanged(nextMol, { preserveWorkflow = false } = {}) {
    stopModeAnim();
    if (mmffGhostState && nextMol?.id !== mutationContext?.parentStructure?.id) {
      mmffGhostState.on = false;
    }
    if (!preserveWorkflow && !activeLabRun) {
      closePanel({ clear: true });
    }
    if (sketchOpen && oclEditor && !from2DSketch && !sketchSyncing) {
      if (nextMol && !needsSmallMolecule(nextMol)) sketchBaselineMol = cloneStructure(nextMol);
      syncCurrentMoleculeTo2D();
    }
    widomState.poreSourceId = null;
    syncSidebarState();
  }

  initSidebarControls();
  syncSidebarState();

  return {
    handleWorkerMessage,
    onWorkerCrash,
    augmentAtomPick,
    launchFromBondEvent,
    onMoleculeChanged,
    onMethodChanged,
    syncSidebarState,
    runSidebarWorkflow,
    hasCustomTsReady: () => Boolean(nebState.coordsR && nebState.coordsP && nebState.elements),
    hasPanelContent: () => Boolean(lastPanelMode && panelEl.childElementCount > 0),
    isPanelOpen: () => Boolean(activePanelMode && !panelEl.hidden),
    isRunning: () => Boolean(activeLabRun),
    cancelActiveRun: cancelLabWorkerRun,
    openPanel,
    closePanel,
    togglePanel,
    toggleSketchDrawer,
  };
}
