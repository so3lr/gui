import {secondaryClasses as classes} from './secondary.mjs';
import {PROTON_COLORS,OH_COLOR} from './protons.mjs';
import {
  computeBoltzmannStats,
  formatConformersCsv,
  formatConformersExtxyz,
  formatConformersSdf,
} from './conformers.mjs';
const svgNS = 'http://www.w3.org/2000/svg';

// Ambient liquid water X-ray diffraction g_OO(r) at 295 K (APS sector 11-ID-C, Q_max = 20.8 Å^-1),
// L. B. Skinner et al., J. Chem. Phys. 138, 074506 (2013): r = 2.00..8.00 Å in 0.05 Å steps.
const SKINNER_2013_GOO = {
  r0: 2.0,
  dr: 0.05,
  g: [
    0.0835, 0.1104, 0.1243, 0.1203, 0.1101, 0.1086, 0.1153, 0.1150, 0.1013, 0.1066,
    0.2048, 0.4719, 0.9279, 1.5022, 2.0548, 2.4402, 2.5752, 2.4685, 2.2020, 1.8808,
    1.5855, 1.3518, 1.1794, 1.0540, 0.9644, 0.9046, 0.8692, 0.8510, 0.8423, 0.8386,
    0.8394, 0.8461, 0.8589, 0.8759, 0.8945, 0.9129, 0.9308, 0.9492, 0.9683, 0.9876,
    1.0062, 1.0234, 1.0393, 1.0546, 1.0696, 1.0838, 1.0961, 1.1057, 1.1121, 1.1156,
    1.1168, 1.1163, 1.1140, 1.1097, 1.1027, 1.0927, 1.0796, 1.0641, 1.0474, 1.0307,
    1.0147, 0.9993, 0.9838, 0.9677, 0.9511, 0.9349, 0.9202, 0.9075, 0.8973, 0.8894,
    0.8840, 0.8813, 0.8812, 0.8834, 0.8875, 0.8931, 0.9003, 0.9092, 0.9197, 0.9315,
    0.9436, 0.9557, 0.9680, 0.9807, 0.9939, 1.0069, 1.0184, 1.0276, 1.0347, 1.0409,
    1.0473, 1.0539, 1.0596, 1.0632, 1.0641, 1.0629, 1.0612, 1.0597, 1.0585, 1.0566,
    1.0532, 1.0482, 1.0422, 1.0360, 1.0302, 1.0246, 1.0189, 1.0130, 1.0071, 1.0015,
    0.9966, 0.9924, 0.9889, 0.9860, 0.9837, 0.9818, 0.9802, 0.9789, 0.9780, 0.9777,
    0.9779,
  ],
};

// Lovell / Richardson Top500 general-case Ramachandran favored & allowed contours (deg)
const RAMA_ALLOWED = [
  [[-118,-8],[-92,10],[-54,8],[-38,-18],[-42,-58],[-68,-72],[-114,-58],[-128,-32]],
  [[-176,174],[-48,172],[-42,114],[-78,100],[-144,96],[-176,112]],
  [[34,74],[78,72],[90,34],[72,8],[38,12],[30,44]],
];
const RAMA_FAVORED = [
  { label: 'αR', lx: -108, ly: -58, pts: [[-82,-12],[-56,-14],[-46,-32],[-52,-52],[-70,-56],[-94,-42],[-96,-24]] },
  { label: 'β',  lx: -134, ly: 136, pts: [[-162,158],[-120,162],[-104,142],[-108,116],[-132,110],[-158,126]] },
  { label: 'PPII', lx: -72, ly: 142, pts: [[-92,162],[-58,158],[-52,134],[-62,118],[-84,122],[-96,144]] },
  { label: 'αL', lx: 58, ly: 40, pts: [[44,58],[66,58],[74,38],[64,20],[46,24],[40,42]] },
];

const SERIES_PALETTE = ['#c95715', '#2879b3', '#2e8b67', '#8e5ab0', '#a77a18', '#ac5878', '#25868c', '#516da1'];

function element(tag,cls,text) {
  const el=document.createElement(tag);
  if(cls)el.className=cls;
  if(text!==undefined)el.textContent=text;
  return el;
}
function refLink(label, href, title) {
  const a = element('a', 'pa-ref', label + ' ↗');
  a.href = href;
  a.target = '_blank';
  a.rel = 'noopener';
  if (title) a.title = title;
  return a;
}
function subtitle(...parts) {
  const p = element('p', 'pa-sub');
  p.append(...parts.map((part) => (typeof part === 'string' ? document.createTextNode(part) : part)));
  return p;
}
function vector(tag,attributes,text) {
  const el=document.createElementNS(svgNS,tag);
  for(const [key,value] of Object.entries(attributes))el.setAttribute(key,value);
  if(text!==undefined)el.textContent=text;
  return el;
}
function numeric(value,digits=3) {return Number.isFinite(value)?Number(value.toFixed(digits)).toString():'—';}
const KCAL_PER_EV = 23.06054783061903;
function signed(value, digits = 4) {
  if (!Number.isFinite(value)) return '—';
  const rounded = Math.abs(value) < 0.5 * 10 ** -digits ? 0 : value;
  return (rounded > 0 ? '+' : rounded < 0 ? '−' : '') + Math.abs(rounded).toFixed(digits);
}
const DECOMP_TERMS = [
  { key: 'short', label: 'Short-range ML', shortLabel: 'Short-range', color: '#6d598a' },
  { key: 'zbl',   label: 'ZBL repulsion',  shortLabel: 'ZBL',         color: '#d97706' },
  { key: 'elec',  label: 'Electrostatics', shortLabel: 'Electrostatic', color: '#2563eb' },
  { key: 'disp',  label: 'Dispersion',     shortLabel: 'Dispersion',  color: '#0d9488' },
];
export function formatTime(fs) {
  return fs>=1e6?(fs/1e6).toLocaleString(undefined,{maximumFractionDigits:4})+' ns':fs>=1000?(fs/1000).toLocaleString(undefined,{maximumFractionDigits:4})+' ps':fs.toLocaleString(undefined,{maximumFractionDigits:3})+' fs';
}
function timeAxis(result,n) {
  const valid=series=>series?.length===n && series.every((v,i)=>Number.isFinite(v)&&(!i||v>series[i-1]));
  if(valid(result.times_fs)){
    const span=result.times_fs.at(-1)-result.times_fs[0];
    const scale=span>=1e6?1e6:span>=1000?1000:1;
    return {x:result.times_fs.map(v=>v/scale),scale,label:'Time',unit:scale===1e6?'ns':scale===1000?'ps':'fs'};
  }
  if(valid(result.frame_steps))return {x:result.frame_steps,scale:1,label:'Step',unit:''};
  return {x:Array.from({length:n},(_,i)=>i+1),scale:1,label:'Frame',unit:''};
}
function cellVolumes(result){
  return result.volumes_A3??result.analysis?.cell_volumes??result.cells?.map(([[a,b,c],[d,e,f],[g,h,i]])=>
    Math.abs(a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)));
}

function closest(xs,target) {
  let lo=0,hi=xs.length-1;
  while(lo<hi){const mid=(lo+hi)>>>1;if(xs[mid]<target)lo=mid+1;else hi=mid;}
  return lo>0&&target-xs[lo-1]<xs[lo]-target?lo-1:lo;
}

function niceScale(min, max, { zero = false, divs = 3, minSpan = 1e-3 } = {}) {
  const lo0 = zero ? 0 : min;
  const hi0 = Math.max(lo0 + minSpan, max);
  const span = Math.max(hi0 - lo0, Math.abs(hi0) * 1e-6, minSpan);
  const power = 10 ** Math.floor(Math.log10(span / divs));
  const increment = ([1, 2, 2.5, 5, 10].find((m) => m * power >= span / divs) ?? 10) * power;
  const low = zero ? 0 : Math.floor(lo0 / increment) * increment;
  const high = Math.max(low + increment, Math.ceil(hi0 / increment) * increment);
  const count = Math.min(10, Math.max(2, Math.round((high - low) / increment) + 1));
  const ticks = Array.from({ length: count }, (_, i) => Number((low + i * increment).toPrecision(10)));
  return { range: [low, ticks.at(-1)], ticks };
}

function sampleAt(xs, ys, x) {
  if (!xs?.length || !ys?.length || x < xs[0] - 1e-6 || x > xs.at(-1) + 1e-6) return null;
  if (xs.length === 1) return ys[0];
  let lo = 0, hi = xs.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >>> 1;
    if (xs[mid] <= x) lo = mid; else hi = mid;
  }
  const y0 = ys[lo], y1 = ys[hi];
  if (!Number.isFinite(y0) || !Number.isFinite(y1)) return Number.isFinite(y0) ? y0 : Number.isFinite(y1) ? y1 : null;
  const span = xs[hi] - xs[lo];
  if (!(span > 0)) return y0;
  const t = Math.max(0, Math.min(1, (x - xs[lo]) / span));
  return y0 + t * (y1 - y0);
}
let clipCounter = 0;

function observeWidth(host, render) {
  let lastRawWidth = Math.floor(host.clientWidth), raf = 0;
  const schedule = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; render(); }); };
  const resize = new ResizeObserver((entries) => {
    const w = Math.floor(entries[0]?.contentRect?.width ?? 0);
    if (w > 0 && w !== lastRawWidth) { lastRawWidth = w; schedule(); }
  });
  resize.observe(host);
  return () => { resize.disconnect(); if (raf) cancelAnimationFrame(raf); raf = 0; };
}

function triggerDownload(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

function serializeSvg(svg) {
  const clone = svg.cloneNode(true);
  clone.setAttribute('xmlns', svgNS);
  const vb = (svg.getAttribute('viewBox') || '0 0 600 200').split(/\s+/).map(Number);
  clone.setAttribute('width', String(vb[2] || 600));
  clone.setAttribute('height', String(vb[3] || 200));
  const style = vector('style', {},
    'text{fill:#59606b;font:11px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}'
    + '.pa-axis-title{font:12px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;fill:#4a515d}'
    + '.pa-bar-label{fill:#2d3440;font:550 11.5px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}'
    + '.pa-bar-val{fill:#1f2530;font:550 11px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}'
    + '.pa-bar-sub{fill:#6a7382;font:500 10px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}'
    + '.pa-bar-unit{fill:#6a7382;font:500 10px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}'
    + '.pa-grid{stroke:#d6dbe2;stroke-width:1}'
    + '.pa-reference{stroke:#568097;stroke-width:1.1;stroke-dasharray:5 4;opacity:.8}'
    + '.pa-marker{display:none}');
  const bg = vector('rect', { x: 0, y: 0, width: vb[2] || 600, height: vb[3] || 200, fill: '#ffffff' });
  clone.prepend(style, bg);
  return '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(clone);
}

function exportButtons(slug, getCsv, getSvg, extra = []) {
  const wrap = element('span', 'pa-actions');
  for (const el of extra) if (el) wrap.append(el);
  if (getCsv) {
    const csvBtn = element('button', 'pa-export-btn', 'CSV');
    csvBtn.type = 'button';
    csvBtn.title = 'Download chart data as CSV';
    csvBtn.onclick = () => triggerDownload(slug + '.csv', getCsv(), 'text/csv;charset=utf-8');
    wrap.append(csvBtn);
  }
  if (getSvg) {
    const svgBtn = element('button', 'pa-export-btn', 'SVG');
    svgBtn.type = 'button';
    svgBtn.title = 'Download plot as vector SVG';
    svgBtn.onclick = () => {
      const s = getSvg();
      if (s) triggerDownload(slug + '.svg', serializeSvg(s), 'image/svg+xml;charset=utf-8');
    };
    wrap.append(svgBtn);
  }
  return wrap;
}

const slugify = s => String(s || 'plot').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'plot';
// A legend entry; with onToggle, a button that shows and hides what it names.
function legendItem(label, {color,mark='pa-swatch',badge,title}, onToggle) {
  const button=element(onToggle?'button':'span','pa-legend-item');
  if(color)button.style.setProperty('--ss-color',color);
  button.append(element('i',mark),label);
  if(badge!==undefined)button.append(element('span','pa-value',badge));
  if(!onToggle)return button;
  button.type='button';button.setAttribute('aria-pressed','true');
  if(title)button.title=title;
  button.onclick=()=>{
    const visible=button.getAttribute('aria-pressed')!=='true';
    button.setAttribute('aria-pressed',String(visible));onToggle(visible);
  };
  return button;
}

function niceTimeTicks(axis, lo, hi, px, start, end, width) {
  const fallbackTicks = width < 330 ? [lo, (lo + hi) / 2, hi] : [lo, lo + (hi - lo) * 0.25, (lo + hi) / 2, lo + (hi - lo) * 0.75, hi];
  if (axis.unit && hi > lo) {
    const divs = width < 330 ? 2 : 4;
    const nice = niceScale(lo, hi, { divs, minSpan: 1e-6 }).ticks.filter((v) => v >= lo - 1e-9 && v <= hi + 1e-9);
    let ticks = nice.length >= 2 ? nice : fallbackTicks;
    if (px(ticks[0]) - start > 34) ticks = [lo, ...ticks];
    if (end - px(ticks.at(-1)) > 34) ticks = [...ticks, hi];
    return ticks;
  }
  return axis.unit ? fallbackTicks : [...new Set(fallbackTicks.map(Math.round))];
}

function chart(host, {axis,yRange,yTicks,series,name,onFrame,reference,eqEnd,step=false,small=false}) {
  const xs=axis.x,n=xs.length,lo=xs[0],hi=xs.at(-1);
  const svg=vector('svg',{class:'pa-chart',role:'slider',tabindex:0,'aria-label':name+' · choose a trajectory frame',
    'aria-valuemin':1,'aria-valuemax':n,'aria-keyshortcuts':'ArrowLeft ArrowRight Home End'});
  host.append(svg);
  let width=0,index=0,marker,points=[],start=39,end=0,drag=null;
  const height=small?154:190,top=12,bottom=height-38;
  const tickLabel=tick=>Number(tick.toPrecision(7)).toString();
  start=Math.max(31,Math.max(...yTicks.map(t=>tickLabel(t).length))*7.3+11);
  const px=value=>start+(value-lo)/(hi-lo||1)*(end-start);
  const py=value=>bottom-(value-yRange[0])/(yRange[1]-yRange[0])*(bottom-top);

  function move(i) {
    const k=Math.max(0,Math.min(n-1,i));
    index=k;
    if(!marker || !n)return;
    const x=px(xs[k]);
    if(!Number.isFinite(x))return;
    marker.setAttribute('x1',x);marker.setAttribute('x2',x);
    for(const [point,line] of points){
      const y=line.values[k];
      point.setAttribute('visibility',Number.isFinite(y)?'visible':'hidden');
      if(Number.isFinite(y)){point.setAttribute('cx',x);point.setAttribute('cy',py(y));}
    }
    svg.setAttribute('aria-valuenow',k+1);
    svg.setAttribute('aria-valuetext',axis.label+' '+numeric(xs[k])+' '+axis.unit);
  }
  function render() {
    width=Math.max(150,Math.floor(host.clientWidth));end=width-12;
    svg.setAttribute('viewBox','0 0 '+width+' '+height);
    svg.replaceChildren();points=[];
    if(Number.isFinite(eqEnd) && eqEnd>lo && eqEnd<hi){
      const xEq=px(eqEnd);
      const band=vector('rect',{x:start,y:top,width:Math.max(0,xEq-start),height:bottom-top,fill:'#94a3b8','fill-opacity':0.10});
      band.append(vector('title',{},'Initial 25% equilibration discarded from ensemble averages'));
      svg.append(band,vector('line',{x1:xEq,y1:top,x2:xEq,y2:bottom,stroke:'#8b95a5','stroke-width':1.1,'stroke-dasharray':'3 3'}));
    }
    for(const tick of yTicks) {
      const y=py(tick);
      svg.append(vector('line',{x1:start,y1:y,x2:end,y2:y,class:'pa-grid'}),
        vector('text',{x:start-6,y:y+4,'text-anchor':'end'},tickLabel(tick)));
    }
    if(Number.isFinite(reference)){
      const guide=vector('line',{x1:start,y1:py(reference),x2:end,y2:py(reference),class:'pa-reference'});
      guide.append(vector('title',{},'Target '+numeric(reference)));svg.append(guide);
    }
    const ticks = niceTimeTicks(axis, lo, hi, px, start, end, width);
    for(const v of ticks){
      const pos=px(v),align=Math.abs(pos-start)<3?'start':Math.abs(pos-end)<3?'end':'middle';
      svg.append(vector('text',{x:pos,y:bottom+18,'text-anchor':align},numeric(v)));
    }
    svg.append(vector('text',{x:(start+end)/2,y:height-2,'text-anchor':'middle',class:'pa-axis-title'},
      axis.label+(axis.unit?' ('+axis.unit+')':'')));
    for(const line of series.filter(s=>s.visible!==false)){
      let path='',prev=null;
      for(let i=0;i<n;i++){
        const y=line.values[i];
        if(!Number.isFinite(y)){prev=null;continue;}
        const x=numeric(px(xs[i]),2),v=numeric(py(y),2);
        if(prev===null)path+='M'+x+','+v;
        else path+=step?'H'+x+'V'+v:'L'+x+','+v;
        prev=y;
      }
      svg.append(vector('path',{d:path,stroke:line.color,fill:'none','stroke-width':step?2.2:1.8,
        'stroke-linejoin':'round','vector-effect':'non-scaling-stroke'}));
    }
    marker=vector('line',{y1:top,y2:bottom,class:'pa-marker'});svg.append(marker);
    for(const line of series.filter(s=>s.visible!==false)){
      const point=vector('circle',{r:3.2,fill:line.color,stroke:'#fff','stroke-width':1,class:'pa-marker'});
      points.push([point,line]);svg.append(point);
    }
    move(index);
  }
  function seek(event) {
    const bounds=svg.getBoundingClientRect(),x=(event.clientX-bounds.left)/(bounds.width||1)*width;
    const target=lo+Math.max(0,Math.min(1,(x-start)/(end-start||1)))*(hi-lo);
    onFrame(closest(xs,target));
  }
  svg.onpointerdown=e=>{if(e.button!==0)return;drag=e.pointerId;svg.setPointerCapture(e.pointerId);seek(e);};
  svg.onpointermove=e=>{if(e.pointerId===drag)seek(e);};
  svg.onpointercancel=svg.onlostpointercapture=svg.onpointerup=()=>{drag=null;};
  svg.onkeydown=e=>{
    let next;
    if(e.key==='ArrowLeft'||e.key==='ArrowDown')next=Math.max(0,index-1);
    else if(e.key==='ArrowRight'||e.key==='ArrowUp')next=Math.min(n-1,index+1);
    else if(e.key==='Home')next=0;
    else if(e.key==='End')next=n-1;
    else return;
    e.preventDefault();onFrame(next);
  };
  const dispose = observeWidth(host, render);
  render();
  return {move,render,svg,dispose,height,top,bottom};
}

// A curve against a quantity other than time, with optional secondary right Y-axis (for running CN n(r)),
// discrete point markers, shaded fit window, and hover/keyboard cursor inspection.
function curveChart(host, {
  xRange, xTicks, yRange, yTicks, y2Range = null, y2Ticks = null, y2Color = '#476c8a', y2Label = '',
  xLabel, yLabel = '', shadeX = null, series, hGuides = [], vGuides = [], onHover, height = 204,
}) {
  const [lo, hi] = xRange;
  const svg = vector('svg', {
    class: 'pa-chart pa-static-chart', role: 'slider', tabindex: 0,
    'aria-label': xLabel + ' · move cursor with Left and Right arrow keys',
    'aria-valuemin': numeric(lo, 3), 'aria-valuemax': numeric(hi, 3),
    'aria-keyshortcuts': 'ArrowLeft ArrowRight Home End',
  });
  host.append(svg);
  let width = 0, end = 0, hoverLine = null, hoverDots = [], kbX = null;
  const top = 12, bottom = height - 38;
  const fmtY = (t) => Number(t.toPrecision(6)).toString();
  const start = Math.max(32, Math.max(...yTicks.map((t) => fmtY(t).length)) * 7.3 + 11);
  const px = (v) => start + ((v - lo) / (hi - lo || 1)) * (end - start);
  const py = (v) => bottom - ((v - yRange[0]) / (yRange[1] - yRange[0] || 1)) * (bottom - top);
  const py2 = (v) => y2Range ? bottom - ((v - y2Range[0]) / (y2Range[1] - y2Range[0] || 1)) * (bottom - top) : py(v);

  function render() {
    width = Math.max(160, Math.floor(host.clientWidth));
    const hasActiveY2 = Boolean(y2Range && y2Ticks?.length && series.some((s) => s.axis === 'y2' && s.visible !== false));
    const rightPad = hasActiveY2 ? Math.max(32, Math.max(...y2Ticks.map((t) => fmtY(t).length)) * 7.1 + 12) : 12;
    end = width - rightPad;
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.replaceChildren();
    hoverDots = [];

    const clipId = 'pa-clip-' + (++clipCounter);
    const defs = vector('defs', {});
    const clip = vector('clipPath', { id: clipId });
    clip.append(vector('rect', { x: start, y: top - 2, width: Math.max(1, end - start), height: bottom - top + 4 }));
    defs.append(clip);
    svg.append(defs);

    if (shadeX && shadeX.visible !== false && shadeX.x1 > shadeX.x0) {
      const sx0 = Math.max(start, px(Math.max(lo, shadeX.x0)));
      const sx1 = Math.min(end, px(Math.min(hi, shadeX.x1)));
      if (sx1 > sx0) {
        const band = vector('rect', {
          x: sx0, y: top, width: sx1 - sx0, height: bottom - top,
          fill: shadeX.color ?? '#1f6f8b', 'fill-opacity': shadeX.opacity ?? 0.08,
        });
        if (shadeX.label) band.append(vector('title', {}, shadeX.label));
        svg.append(band);
      }
    }

    for (const tick of yTicks) {
      const y = py(tick);
      svg.append(
        vector('line', { x1: start, y1: y, x2: end, y2: y, class: 'pa-grid' }),
        vector('text', { x: start - 6, y: y + 4, 'text-anchor': 'end' }, fmtY(tick)),
      );
    }
    if (hasActiveY2) {
      svg.append(vector('line', { x1: end, y1: top, x2: end, y2: bottom, stroke: '#d6dbe2', 'stroke-width': 1 }));
      for (const tick of y2Ticks) {
        const y = py2(tick);
        svg.append(vector('text', { x: end + 6, y: y + 4, 'text-anchor': 'start', fill: y2Color }, fmtY(tick)));
      }
    }
    for (const g of hGuides) {
      const yFn = g.axis === 'y2' ? py2 : py;
      const rng = g.axis === 'y2' && y2Range ? y2Range : yRange;
      if (g.y < rng[0] || g.y > rng[1]) continue;
      const line = vector('line', {
        x1: start, y1: yFn(g.y), x2: end, y2: yFn(g.y),
        stroke: g.color ?? '#8b93a1', 'stroke-width': 1.1, 'stroke-dasharray': g.dash ?? '3 3', opacity: 0.85,
      });
      if (g.label) line.append(vector('title', {}, g.label));
      svg.append(line);
    }
    for (const g of vGuides) {
      if (g.x < lo || g.x > hi) continue;
      const x = px(g.x);
      const line = vector('line', {
        x1: x, y1: top, x2: x, y2: bottom,
        stroke: g.color ?? '#647082', 'stroke-width': 1.15, 'stroke-dasharray': g.dash ?? '4 3', opacity: 0.85,
      });
      if (g.label) line.append(vector('title', {}, g.label));
      svg.append(line);
    }

    const ticks = xTicks ?? (width < 320
      ? [lo, (lo + hi) / 2, hi]
      : [lo, lo + (hi - lo) * 0.25, (lo + hi) / 2, lo + (hi - lo) * 0.75, hi]);
    for (const v of ticks) {
      if (v < lo - 1e-9 || v > hi + 1e-9) continue;
      const pos = px(v);
      const align = Math.abs(pos - start) < 3 ? 'start' : Math.abs(pos - end) < 3 ? 'end' : 'middle';
      svg.append(vector('text', { x: pos, y: bottom + 18, 'text-anchor': align }, numeric(v, 2)));
    }
    const axisDesc = [xLabel, yLabel, hasActiveY2 && y2Label ? `right: ${y2Label}` : ''].filter(Boolean).join(' · ');
    svg.append(vector('text', {
      x: (start + end) / 2, y: height - 2, 'text-anchor': 'middle', class: 'pa-axis-title',
    }, axisDesc));

    const plotLayer = vector('g', { 'clip-path': `url(#${clipId})` });
    svg.append(plotLayer);

    for (const s of series.filter((item) => item.visible !== false)) {
      const yFn = s.axis === 'y2' ? py2 : py;
      let d = '', open = false, firstX = null, lastX = null;
      for (let i = 0; i < s.x.length; i++) {
        const xv = s.x[i], yv = s.y[i];
        if (!Number.isFinite(xv) || !Number.isFinite(yv)) { open = false; continue; }
        const cx = px(xv), cy = yFn(yv);
        if (firstX === null) firstX = cx;
        lastX = cx;
        d += `${open ? 'L' : 'M'}${numeric(cx, 2)},${numeric(cy, 2)}`;
        open = true;
      }
      if (!d) continue;
      if (s.area && firstX !== null && lastX !== null) {
        plotLayer.append(vector('path', {
          d: `${d}L${numeric(lastX, 2)},${numeric(bottom, 2)}L${numeric(firstX, 2)},${numeric(bottom, 2)}Z`,
          fill: s.color, 'fill-opacity': 0.11, stroke: 'none',
        }));
      }
      const attrs = {
        d, stroke: s.color, fill: 'none', 'stroke-width': s.width ?? 1.85,
        'stroke-linejoin': 'round', 'stroke-linecap': 'round', 'vector-effect': 'non-scaling-stroke',
      };
      if (s.dash) attrs['stroke-dasharray'] = s.dash;
      plotLayer.append(vector('path', attrs));
      if (s.markers) {
        for (let i = 0; i < s.x.length; i++) {
          const xv = s.x[i], yv = s.y[i];
          if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
          plotLayer.append(vector('circle', {
            cx: numeric(px(xv), 2), cy: numeric(yFn(yv), 2), r: s.x.length <= 24 ? 3.1 : 2.1,
            fill: s.color, stroke: '#fff', 'stroke-width': 0.9,
          }));
        }
      }
    }

    hoverLine = vector('line', { y1: top, y2: bottom, class: 'pa-marker', visibility: 'hidden' });
    svg.append(hoverLine);
    for (const s of series.filter((item) => item.visible !== false && !item.noDot)) {
      const dot = vector('circle', { r: 3.1, fill: s.color, stroke: '#fff', 'stroke-width': 1, class: 'pa-marker', visibility: 'hidden' });
      hoverDots.push([dot, s]);
      svg.append(dot);
    }
  }

  function showAt(xVal) {
    if (!width || !hoverLine) return;
    const clamped = Math.max(lo, Math.min(hi, xVal));
    kbX = clamped;
    const cx = px(clamped);
    hoverLine.setAttribute('x1', cx);
    hoverLine.setAttribute('x2', cx);
    hoverLine.setAttribute('visibility', 'visible');
    const sampled = {};
    for (const [dot, s] of hoverDots) {
      const yVal = sampleAt(s.x, s.y, clamped);
      const rng = s.axis === 'y2' && y2Range ? y2Range : yRange;
      const yFn = s.axis === 'y2' ? py2 : py;
      if (Number.isFinite(yVal) && yVal >= rng[0] && yVal <= rng[1]) {
        dot.setAttribute('cx', cx);
        dot.setAttribute('cy', yFn(yVal));
        dot.setAttribute('visibility', 'visible');
        sampled[s.key ?? s.label] = yVal;
      } else {
        dot.setAttribute('visibility', 'hidden');
      }
    }
    svg.setAttribute('aria-valuenow', numeric(clamped, 3));
    svg.setAttribute('aria-valuetext', `${xLabel}: ${numeric(clamped, 3)}`);
    onHover?.(clamped, sampled);
  }
  function hideCursor() {
    kbX = null;
    if (hoverLine) hoverLine.setAttribute('visibility', 'hidden');
    for (const [dot] of hoverDots) dot.setAttribute('visibility', 'hidden');
    onHover?.(null);
  }
  svg.onpointermove = (e) => {
    if (!width || !hoverLine) return;
    const bounds = svg.getBoundingClientRect();
    const xSvg = ((e.clientX - bounds.left) / (bounds.width || 1)) * width;
    if (xSvg < start - 4 || xSvg > end + 4) { hideCursor(); return; }
    const frac = Math.max(0, Math.min(1, (xSvg - start) / (end - start || 1)));
    showAt(lo + frac * (hi - lo));
  };
  svg.onpointerleave = hideCursor;
  svg.onblur = hideCursor;
  svg.onkeydown = (e) => {
    const step = (hi - lo) / 40;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') showAt(kbX === null ? (lo + hi) * 0.5 : kbX - step);
    else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') showAt(kbX === null ? (lo + hi) * 0.5 : kbX + step);
    else if (e.key === 'Home') showAt(lo);
    else if (e.key === 'End') showAt(hi);
    else if (e.key === 'Escape') hideCursor();
    else return;
    e.preventDefault();
  };

  const dispose = observeWidth(host, render);
  render();
  return { move() {}, render, svg, dispose };
}

// Smooth closed midpoint-quadratic spline path helper for Ramachandran contours.
function traceClosedContour(ctx, pts, toX, toY) {
  const m = pts.length;
  if (m < 3) return;
  ctx.beginPath();
  const last = pts[m - 1], first = pts[0];
  ctx.moveTo((toX(last[0]) + toX(first[0])) * 0.5, (toY(last[1]) + toY(first[1])) * 0.5);
  for (let i = 0; i < m; i++) {
    const cur = pts[i], nxt = pts[(i + 1) % m];
    const cx = toX(cur[0]), cy = toY(cur[1]);
    const mx = (cx + toX(nxt[0])) * 0.5, my = (cy + toY(nxt[1])) * 0.5;
    ctx.quadraticCurveTo(cx, cy, mx, my);
  }
  ctx.closePath();
}

// Interactive 2D HiDPI <canvas> Ramachandran (phi, psi) map with Lovell/Richardson contours,
// smoothed 2D trajectory density cloud, and crisp live current-frame markers.
function ramachandranPlot(host, { rama, dsspPeptides, onHover }) {
  const wrap = element('div', 'pa-rama-wrap');
  const cv = element('canvas', 'pa-rama-canvas');
  wrap.append(cv);
  host.append(wrap);

  let activeChain = -1; // -1 = all chains, or specific chain index
  let frameIdx = 0;
  let cssSize = 270;
  const padL = 38, padR = 14, padT = 12, padB = 34;
  let bgCv = null, hoveredPt = null;
  let liveDots = []; // [{ x, y, phi, psi, resNum, chainLabel, dsspCode, color }]

  const plotSide = () => Math.max(120, cssSize - Math.max(padL + padR, padT + padB));
  const toX = (phi) => padL + ((phi + 180) / 360) * plotSide();
  const toY = (psi) => padT + ((180 - psi) / 360) * plotSide();
  const fromX = (x) => ((x - padL) / plotSide()) * 360 - 180;
  const fromY = (y) => 180 - ((y - padT) / plotSide()) * 360;

  function activeChains() {
    if (activeChain >= 0 && activeChain < rama.chains.length) return [rama.chains[activeChain]];
    return rama.chains;
  }

  function renderBackground() {
    const avail = Math.max(200, Math.floor(host.clientWidth));
    cssSize = Math.min(316, Math.max(220, avail - 4));
    const side = plotSide();
    const w = padL + side + padR, h = padT + side + padB;
    const dpr = Math.min(3, window.devicePixelRatio || 1);
    cv.style.width = w + 'px';
    cv.style.height = h + 'px';
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);

    bgCv ??= document.createElement('canvas');
    bgCv.width = cv.width;
    bgCv.height = cv.height;
    const ctx = bgCv.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    // Plot interior background
    ctx.fillStyle = '#fafbfd';
    ctx.fillRect(padL, padT, side, side);

    // 1. Lovell / Richardson allowed & favored contours
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, side, side);
    ctx.clip();

    for (const pts of RAMA_ALLOWED) {
      traceClosedContour(ctx, pts, toX, toY);
      ctx.fillStyle = 'rgba(135, 162, 191, 0.13)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(115, 142, 172, 0.34)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    for (const reg of RAMA_FAVORED) {
      traceClosedContour(ctx, reg.pts, toX, toY);
      ctx.fillStyle = 'rgba(78, 121, 167, 0.14)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(72, 110, 152, 0.50)';
      ctx.lineWidth = 1.1;
      ctx.stroke();
    }

    // 2. Smoothed 72x72 (5° x 5°) trajectory density cloud
    const G = 72;
    const raw = new Float32Array(G * G);
    let totalPts = 0;
    for (const ch of activeChains()) {
      const ph = ch.phi, ps = ch.psi;
      for (let i = 0; i < ph.length; i++) {
        const a = ph[i], b = ps[i];
        if (!Number.isFinite(a) || !Number.isFinite(b)) continue;
        const gx = Math.min(G - 1, Math.max(0, Math.floor(((a + 180) / 360) * G)));
        const gy = Math.min(G - 1, Math.max(0, Math.floor(((180 - b) / 360) * G)));
        raw[gy * G + gx] += 1;
        totalPts++;
      }
    }
    if (totalPts > 0) {
      const sm = new Float32Array(G * G);
      let maxVal = 0;
      const kern = [1, 2, 1, 2, 4, 2, 1, 2, 1];
      for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
        let acc = 0;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const nx = (x + dx + G) % G, ny = (y + dy + G) % G;
          acc += raw[ny * G + nx] * kern[(dy + 1) * 3 + (dx + 1)];
        }
        sm[y * G + x] = acc;
        if (acc > maxVal) maxVal = acc;
      }
      if (maxVal > 0) {
        const cell = side / G;
        const denom = Math.log1p(maxVal);
        for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
          const v = sm[y * G + x];
          if (v <= 0) continue;
          const t = Math.log1p(v) / denom;
          if (t < 0.08) continue;
          // Soft teal-blue to warm amber density wash
          const r = Math.round(35 + t * 175);
          const g = Math.round(115 - t * 25);
          const b = Math.round(160 - t * 125);
          ctx.fillStyle = `rgba(${r},${g},${b},${(0.10 + 0.44 * t).toFixed(3)})`;
          ctx.fillRect(padL + x * cell, padT + y * cell, cell + 0.5, cell + 0.5);
        }
      }
    }

    // 3. Grid lines & zero crosshairs
    const gridVals = [-90, 0, 90];
    for (const v of gridVals) {
      ctx.strokeStyle = v === 0 ? 'rgba(100,112,130,0.42)' : 'rgba(180,188,200,0.45)';
      ctx.lineWidth = v === 0 ? 1 : 0.8;
      ctx.setLineDash(v === 0 ? [3, 3] : []);
      const gx = toX(v), gy = toY(v);
      ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + side); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + side, gy); ctx.stroke();
    }
    ctx.setLineDash([]);

    // Region labels (subtle)
    ctx.font = '600 10px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif';
    ctx.fillStyle = 'rgba(54, 78, 108, 0.78)';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const reg of RAMA_FAVORED) ctx.fillText(reg.label, toX(reg.lx), toY(reg.ly));
    ctx.restore();

    // Outer border & axis ticks
    ctx.strokeStyle = '#c9d0db';
    ctx.lineWidth = 1;
    ctx.strokeRect(padL + 0.5, padT + 0.5, side - 1, side - 1);

    ctx.fillStyle = '#59606b';
    ctx.font = '10.5px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace';
    const ticks = [-180, -90, 0, 90, 180];
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const v of ticks) {
      const x = toX(v);
      ctx.fillText(String(v), x, padT + side + 5);
    }
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const v of ticks) {
      const y = toY(v);
      ctx.fillText(String(v), padL - 6, y);
    }

    ctx.fillStyle = '#4a515d';
    ctx.font = '11.5px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText('φ (°)', padL + side / 2, h - 2);
    ctx.save();
    ctx.translate(11, padT + side / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = 'top';
    ctx.fillText('ψ (°)', 0, 0);
    ctx.restore();
  }

  function paintFrame() {
    if (!bgCv) return;
    const ctx = cv.getContext('2d');
    if (!ctx) return;
    const dpr = Math.min(3, window.devicePixelRatio || 1);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.drawImage(bgCv, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const side = plotSide();
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, side, side);
    ctx.clip();

    liveDots = [];
    const list = activeChains();
    for (let ci = 0; ci < list.length; ci++) {
      const ch = list[ci];
      const M = ch.residues.length;
      const fClamped = Math.max(0, Math.min(rama.frames - 1, frameIdx));
      const off = fClamped * M;
      const dsspPep = ch.dssp_chain_index != null ? dsspPeptides?.[ch.dssp_chain_index] : null;
      const rowCodes = dsspPep?.codes?.[fClamped] ?? null;

      for (let k = 0; k < M; k++) {
        const ph = ch.phi[off + k], ps = ch.psi[off + k];
        if (!Number.isFinite(ph) || !Number.isFinite(ps)) continue;
        const resNum = ch.residues[k];
        const code = rowCodes ? rowCodes[resNum - 1] : null;
        const color = code
          ? (classes[code]?.color ?? '#686b70')
          : list.length > 1
            ? SERIES_PALETTE[ci % SERIES_PALETTE.length]
            : SERIES_PALETTE[k % SERIES_PALETTE.length];
        const x = toX(ph), y = toY(ps);
        liveDots.push({ x, y, phi: ph, psi: ps, resNum, chainLabel: ch.label, code, color });
      }
    }

    const rDot = liveDots.length > 30 ? 3.5 : 4.6;
    for (const pt of liveDots) {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, rDot, 0, Math.PI * 2);
      ctx.fillStyle = pt.color;
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.35;
      ctx.stroke();
    }
    if (hoveredPt) {
      ctx.beginPath();
      ctx.arc(hoveredPt.x, hoveredPt.y, rDot + 3.0, 0, Math.PI * 2);
      ctx.strokeStyle = '#1b2028';
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
    ctx.restore();
  }

  function render() {
    renderBackground();
    paintFrame();
  }
  function move(i) {
    frameIdx = i;
    hoveredPt = null;
    paintFrame();
  }
  function setChain(idx) {
    activeChain = idx;
    hoveredPt = null;
    render();
  }

  cv.onpointermove = (e) => {
    const rect = cv.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const side = plotSide();
    if (x < padL || x > padL + side || y < padT || y > padT + side) {
      if (hoveredPt) { hoveredPt = null; paintFrame(); }
      onHover?.(null);
      return;
    }
    let best = null, bestD2 = 15 * 15;
    for (const pt of liveDots) {
      const d2 = (pt.x - x) ** 2 + (pt.y - y) ** 2;
      if (d2 < bestD2) { bestD2 = d2; best = pt; }
    }
    if (best !== hoveredPt) { hoveredPt = best; paintFrame(); }
    if (best) onHover?.({ marker: best });
    else onHover?.({ phi: fromX(x), psi: fromY(y) });
  };
  cv.onpointerleave = () => {
    if (hoveredPt) { hoveredPt = null; paintFrame(); }
    onHover?.(null);
  };

  const stopObserve = observeWidth(host, render);
  render();
  return {
    move,
    render,
    setChain,
    dispose() {
      stopObserve();
      if (bgCv) { bgCv.width = bgCv.height = 0; bgCv = null; }
      cv.width = cv.height = 0;
    },
  };
}

// Vertically aligned marginal horizontal histogram SVG paired alongside a CV trace chart.
function marginalHistogram(host, { values, yRange, color, height = 154, top = 12, bottom = 116 }) {
  const svg = vector('svg', { class: 'pa-cv-hist', 'aria-hidden': 'true' });
  host.append(svg);
  const nBins = 22;
  const lo = yRange[0], hi = yRange[1], span = hi - lo || 1;
  const counts = new Int32Array(nBins);
  let maxC = 0;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    const b = Math.min(nBins - 1, Math.max(0, Math.floor(((v - lo) / span) * nBins)));
    counts[b]++;
    if (counts[b] > maxC) maxC = counts[b];
  }
  const py = (v) => bottom - ((v - lo) / span) * (bottom - top);
  let markerLine = null, index = 0;

  function render() {
    const w = Math.max(84, Math.floor(host.clientWidth) || 110);
    const left = 6, right = w - 6, barW = Math.max(10, right - left);
    svg.setAttribute('viewBox', `0 0 ${w} ${height}`);
    svg.replaceChildren();
    svg.append(vector('line', { x1: left, y1: top, x2: left, y2: bottom, stroke: '#d6dbe2', 'stroke-width': 1 }));
    const binH = (bottom - top) / nBins;
    for (let b = 0; b < nBins; b++) {
      if (!counts[b]) continue;
      const bw = (counts[b] / Math.max(1, maxC)) * barW;
      const y = bottom - (b + 1) * binH;
      svg.append(vector('rect', {
        x: left + 1, y: numeric(y + 0.5, 2), width: numeric(Math.max(1.5, bw), 2), height: numeric(Math.max(1, binH - 1), 2),
        fill: color, 'fill-opacity': 0.55, rx: 1.5,
      }));
    }
    svg.append(vector('text', { x: left + barW / 2, y: bottom + 18, 'text-anchor': 'middle' }, 'Dist.'));
    markerLine = vector('line', {
      x1: left, x2: right, stroke: '#1b2028', 'stroke-width': 1.5, 'stroke-dasharray': '3 2',
    });
    svg.append(markerLine);
    move(index);
  }
  function move(i) {
    index = i;
    if (!markerLine) return;
    const y = values[i];
    if (Number.isFinite(y)) {
      const cy = py(y);
      markerLine.setAttribute('y1', cy);
      markerLine.setAttribute('y2', cy);
      markerLine.setAttribute('visibility', 'visible');
    } else {
      markerLine.setAttribute('visibility', 'hidden');
    }
  }
  const dispose = observeWidth(host, render);
  render();
  return { move, render, svg, dispose };
}

// Monotone cubic Hermite spline SVG path (Fritsch-Carlson) so 1D PES curves are smooth without
// spurious overshoot below 0 kcal/mol or past transition-state peaks.
function monotonePath(pts) {
  const n = pts.length;
  if (!n) return '';
  if (n === 1) return `M${numeric(pts[0][0], 2)},${numeric(pts[0][1], 2)}`;
  const dx = new Float64Array(n - 1), dy = new Float64Array(n - 1), slope = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    dx[i] = pts[i + 1][0] - pts[i][0];
    dy[i] = pts[i + 1][1] - pts[i][1];
    slope[i] = Math.abs(dx[i]) > 1e-9 ? dy[i] / dx[i] : 0;
  }
  const m = new Float64Array(n);
  m[0] = slope[0];
  m[n - 1] = slope[n - 2];
  for (let i = 1; i < n - 1; i++) {
    if (slope[i - 1] * slope[i] <= 0) m[i] = 0;
    else {
      const w1 = 2 * dx[i] + dx[i - 1], w2 = dx[i] + 2 * dx[i - 1];
      m[i] = (w1 + w2) / (w1 / slope[i - 1] + w2 / slope[i]);
    }
  }
  let d = `M${numeric(pts[0][0], 2)},${numeric(pts[0][1], 2)}`;
  for (let i = 0; i < n - 1; i++) {
    const h = dx[i] / 3;
    const c1x = pts[i][0] + h, c1y = pts[i][1] + m[i] * h;
    const c2x = pts[i + 1][0] - h, c2y = pts[i + 1][1] - m[i + 1] * h;
    d += `C${numeric(c1x, 2)},${numeric(c1y, 2)} ${numeric(c2x, 2)},${numeric(c2y, 2)} ${numeric(pts[i + 1][0], 2)},${numeric(pts[i + 1][1], 2)}`;
  }
  return d;
}

// Interactive 1D Potential Energy Surface chart synced bidirectionally with the 3D frame scrubber.
function pesChart(host, { scan, onFrame }) {
  const xs = scan.values, ys = scan.rel_kcal_mol, count = xs.length;
  const lo = xs[0], hi = xs.at(-1);
  const topY = Math.max(0.4, ...ys) * 1.14;
  const { range: yRange, ticks: yTicks } = niceScale(0, topY, { zero: true, divs: 4, minSpan: 0.2 });
  const svg = vector('svg', {
    class: 'pa-chart pa-pes-chart',
    role: 'slider',
    tabindex: 0,
    'aria-label': `1D Potential Energy Surface (${scan.label}) · drag or use arrow keys to inspect conformers`,
    'aria-valuemin': 1,
    'aria-valuemax': count,
    'aria-keyshortcuts': 'ArrowLeft ArrowRight Home End',
  });
  host.append(svg);

  let width = 0, index = scan.min_index ?? 0, marker = null, activeDot = null, start = 44, end = 0, drag = null;
  const height = 222, top = 16, bottom = height - 40;
  const fmtY = (t) => Number(t.toPrecision(5)).toString();
  start = Math.max(38, Math.max(...yTicks.map((t) => fmtY(t).length)) * 7.3 + 12);
  const px = (v) => start + ((v - lo) / (hi - lo || 1)) * (end - start);
  const py = (v) => bottom - ((v - yRange[0]) / (yRange[1] - yRange[0] || 1)) * (bottom - top);
  const coordDigits = scan.unit === 'Å' ? 2 : 1;

  function move(i) {
    index = Math.max(0, Math.min(count - 1, i));
    if (!marker || !activeDot) return;
    const x = px(xs[index]), y = py(ys[index]);
    marker.setAttribute('x1', x);
    marker.setAttribute('x2', x);
    activeDot.setAttribute('cx', x);
    activeDot.setAttribute('cy', y);
    svg.setAttribute('aria-valuenow', index + 1);
    svg.setAttribute('aria-valuetext', `${xs[index].toFixed(coordDigits)}${scan.unit}, ΔE ${ys[index].toFixed(2)} kcal/mol`);
  }

  function render() {
    width = Math.max(180, Math.floor(host.clientWidth));
    end = width - 16;
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.replaceChildren();

    for (const tick of yTicks) {
      const y = py(tick);
      svg.append(
        vector('line', { x1: start, y1: y, x2: end, y2: y, class: 'pa-grid' }),
        vector('text', { x: start - 7, y: y + 4, 'text-anchor': 'end' }, fmtY(tick)),
      );
    }

    let xTicks;
    if (scan.kind === 'dihedral' && Math.abs(lo) < 1e-6 && Math.abs(hi - 360) < 1e-6) {
      xTicks = width < 420 ? [0, 90, 180, 270, 360] : [0, 45, 90, 135, 180, 225, 270, 315, 360];
    } else {
      const divs = width < 360 ? 3 : 5;
      const nice = niceScale(lo, hi, { divs, minSpan: 1e-3 }).ticks.filter((v) => v >= lo - 1e-6 && v <= hi + 1e-6);
      xTicks = nice.length >= 2 ? nice : [lo, (lo + hi) * 0.5, hi];
    }
    for (const v of xTicks) {
      const pos = px(v);
      const align = Math.abs(pos - start) < 4 ? 'start' : Math.abs(pos - end) < 4 ? 'end' : 'middle';
      svg.append(vector('text', { x: pos, y: bottom + 18, 'text-anchor': align },
        scan.unit === '°' ? `${numeric(v, 1)}°` : numeric(v, 2)));
    }
    svg.append(vector('text', {
      x: (start + end) / 2, y: height - 3, 'text-anchor': 'middle', class: 'pa-axis-title',
    }, `${scan.axis_label || scan.label} (${scan.unit}) · ΔE (kcal/mol)`));

    const pts = xs.map((xv, idx) => [px(xv), py(ys[idx])]);
    const curveD = monotonePath(pts);
    const areaD = `${curveD}L${numeric(pts.at(-1)[0], 2)},${numeric(bottom, 2)}L${numeric(pts[0][0], 2)},${numeric(bottom, 2)}Z`;
    svg.append(
      vector('path', { d: areaD, fill: '#ae4e18', 'fill-opacity': '0.10', stroke: 'none' }),
      vector('path', {
        d: curveD,
        stroke: '#ae4e18',
        fill: 'none',
        'stroke-width': 2.3,
        'stroke-linejoin': 'round',
        'stroke-linecap': 'round',
        'vector-effect': 'non-scaling-stroke',
      }),
    );

    // Subtle TS peak highlight & label
    const maxI = scan.max_index;
    if (Number.isInteger(maxI) && maxI >= 0 && maxI < count && ys[maxI] > 0.05) {
      const tx = pts[maxI][0], ty = pts[maxI][1];
      svg.append(
        vector('line', {
          x1: tx, y1: ty, x2: tx, y2: bottom,
          stroke: '#c95715', 'stroke-width': 1, 'stroke-dasharray': '2.5 3', opacity: '0.55',
        }),
        vector('circle', { cx: tx, cy: ty, r: 5.5, fill: 'none', stroke: '#c95715', 'stroke-width': 1.4, opacity: '0.85' }),
      );
      const labelAnchor = tx > end - 58 ? 'end' : tx < start + 58 ? 'start' : 'middle';
      const lx = labelAnchor === 'end' ? tx - 7 : labelAnchor === 'start' ? tx + 7 : tx;
      svg.append(vector('text', {
        x: lx, y: Math.max(top + 8, ty - 9), 'text-anchor': labelAnchor, class: 'pa-pes-ts-label',
      }, `ΔE‡ ${ys[maxI].toFixed(1)}`));
    }

    // Data points
    for (let i = 0; i < count; i++) {
      const isMin = i === scan.min_index;
      svg.append(vector('circle', {
        cx: numeric(pts[i][0], 2),
        cy: numeric(pts[i][1], 2),
        r: isMin ? 3.8 : 2.9,
        fill: isMin ? '#2e8b67' : '#ffffff',
        stroke: isMin ? '#ffffff' : '#ae4e18',
        'stroke-width': isMin ? 1.5 : 1.6,
      }));
    }

    marker = vector('line', { y1: top, y2: bottom, class: 'pa-marker' });
    activeDot = vector('circle', { r: 5.2, fill: '#ae4e18', stroke: '#ffffff', 'stroke-width': 2, class: 'pa-marker' });
    svg.append(marker, activeDot);
    move(index);
  }

  function seek(event) {
    const bounds = svg.getBoundingClientRect();
    const x = ((event.clientX - bounds.left) / (bounds.width || 1)) * width;
    const target = lo + Math.max(0, Math.min(1, (x - start) / (end - start || 1))) * (hi - lo);
    onFrame(closest(xs, target));
  }
  svg.onpointerdown = (e) => { if (e.button !== 0) return; drag = e.pointerId; try { svg.setPointerCapture(e.pointerId); } catch {} seek(e); };
  svg.onpointermove = (e) => { if (e.pointerId === drag) seek(e); };
  svg.onpointercancel = svg.onlostpointercapture = svg.onpointerup = () => { drag = null; };
  svg.onkeydown = (e) => {
    let next;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') next = Math.max(0, index - 1);
    else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') next = Math.min(count - 1, index + 1);
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = count - 1;
    else return;
    e.preventDefault();
    onFrame(next);
  };
  const dispose = observeWidth(host, render);
  render();
  return { move, render, svg, dispose };
}

export function createAnalysis(host, { onFrame, onFragmentInteraction, onColorMode, onHighlightHBond, onSelectPair, onSelectProtonHop, onGhostToggle, onSelectTautomer, onFindTs } = {}) {
  host.hidden = true;
  let graphs = [], data, peptides = [], axis, n, activeIndex = 0;
  let readouts = [], frameCallbacks = [];
  let trackedCvs = [];
  let cvHost = null;
  let activeHBondKey = null;
  let bondEventRows = [];
  let protonHopRows = [];

  function clear() {
    graphs.forEach((graph) => graph.dispose());
    graphs = []; readouts = []; frameCallbacks = []; data = null; peptides = []; activeIndex = 0;
    trackedCvs = []; cvHost = null; activeHBondKey = null; bondEventRows = []; protonHopRows = [];
    host.replaceChildren();
    host.hidden = true;
  }

  function go(i) {
    if (!data || !Number.isInteger(i) || i < 0 || i >= n) return;
    frame(i);
    onFrame?.(i);
  }

  function frame(i) {
    if (!data || !Number.isInteger(i) || i < 0 || i >= n) return;
    activeIndex = i;
    for (const item of readouts) {
      if (item.format) item.output.textContent = item.format(i);
      else item.output.textContent = numeric(item.values[i], item.digits) + (item.unit ? ' ' + item.unit : '');
    }
    for (const fn of frameCallbacks) fn(i);
    for (const graph of graphs) graph.move(i);
    for (const { row, frame: evFrame } of bondEventRows) {
      row.classList.toggle('is-active', evFrame === i);
    }
    for (const { row, frame: evFrame } of protonHopRows) {
      row.classList.toggle('is-active', evFrame === i);
    }
  }

  function pesAnalysis(scan) {
    const section = element('section', 'pa-group pa-pes');
    const head = element('div', 'pa-heading');
    const headRight = element('div', 'pa-head-right');
    const badge = element('span', 'pa-barrier-badge', `ΔE‡ = ${scan.barrier_kcal_mol.toFixed(2)} kcal/mol`);
    badge.title = 'Rotational / conformational barrier height (max ΔE − min ΔE)';
    const coordDigits = scan.unit === 'Å' ? 2 : 1;
    const output = element('output', 'pa-current');
    readouts.push({
      output,
      format: (idx) => `${scan.values[idx].toFixed(coordDigits)}${scan.unit} · ΔE = +${scan.rel_kcal_mol[idx].toFixed(2)} kcal/mol`,
    });
    let g = null;
    headRight.append(
      badge,
      output,
      exportButtons('pes-' + slugify(scan.label), () => {
        const hdr = `coordinate_${scan.unit === 'Å' ? 'A' : 'deg'},actual_${scan.kind}_${scan.unit === 'Å' ? 'A' : 'deg'},energy_eV,delta_E_kcal_mol`;
        return [
          hdr,
          ...scan.values.map((v, i) => `${v},${scan.actual_values?.[i] ?? v},${scan.energies_eV[i]},${scan.rel_kcal_mol[i]}`),
        ].join('\n') + '\n';
      }, () => g?.svg),
    );
    head.append(element('h3', '', `1D Potential Energy Surface · ${scan.label}`), headRight);
    const minCoord = scan.values[scan.min_index ?? 0];
    const maxCoord = scan.values[scan.max_index ?? 0];
    const modeDesc = scan.relaxed
      ? `Relaxed scan (constrained L-BFGS, ${scan.unique_points ?? scan.values.length} points)`
      : `Rigid scan (${scan.unique_points ?? scan.values.length} points)`;
    section.append(
      head,
      element(
        'p',
        'pa-sub',
        `${modeDesc} · Min at ${minCoord.toFixed(coordDigits)}${scan.unit} · Peak ΔE‡ at ${maxCoord.toFixed(coordDigits)}${scan.unit} (+${scan.barrier_kcal_mol.toFixed(2)} kcal/mol) · click or drag curve to drive 3D geometry`,
      ),
    );
    const surface = element('div', 'pa-surface pa-scalar');
    section.append(surface);
    host.append(section);
    g = pesChart(surface, { scan, onFrame: go });
    graphs.push(g);
  }

  function populations(result, peptide) {
    const section = element('div', 'pa-group pa-population');
    const head = element('div', 'pa-heading');
    const title = peptide.label ?? (n > 1 ? 'Secondary structure over time' : 'Secondary structure');
    head.append(element('h3', '', title));
    section.append(head);
    host.append(section);
    if (n > 1) {
      const span = result.recording?.production_duration_fs ?? (result.times_fs?.at(-1) - result.times_fs?.[0]);
      const period = Number.isFinite(span) && span > 0 ? formatTime(span) : 'the trajectory';
      section.append(element('p', 'pa-sub', (peptide.label ? 'Secondary structure over time · ' : '') + 'Percentages averaged across ' + period));
    }
    const fractionSeries = [];
    let populationGraph;
    const legend = element('div', 'pa-legend');
    section.append(legend);
    for (const [code, type] of Object.entries(classes)) {
      const values = peptide.fractions[code];
      if (!['H', 'G', 'T', 'C'].includes(code) && !values.some((v) => v > 0)) continue;
      const series = { code, name: type.name, values, color: type.color, visible: true };
      fractionSeries.push(series);
      const percent = (values.reduce((sum, value) => sum + value, 0) / values.length) * 100;
      const badge = percent > 0 && percent < 0.05 ? '<0.1%' : numeric(percent, 1) + '%';
      legend.append(legendItem(type.name, { color: type.color, badge, title: 'Toggle ' + type.name },
        n > 1 && ((visible) => { series.visible = visible; populationGraph.render(); })));
    }
    if (n > 1) {
      section.append(element('div', 'pa-axis-caption', 'Fraction of residues'));
      const surface = element('div', 'pa-surface');
      section.append(surface);
      populationGraph = chart(surface, {
        axis, yRange: [0, 1], yTicks: [0, 0.25, 0.5, 0.75, 1], series: fractionSeries,
        name: 'Secondary structure population', onFrame: go, step: true,
      });
      graphs.push(populationGraph);
      head.append(exportButtons(slugify(title), () => {
        const hdr = [axis.label + (axis.unit ? ' (' + axis.unit + ')' : ''), ...fractionSeries.map((s) => s.code + '_' + s.name)];
        return [hdr.join(','), ...axis.x.map((x, i) => [x, ...fractionSeries.map((s) => s.values[i])].join(','))].join('\n') + '\n';
      }, () => populationGraph?.svg));
      if (fractionSeries.every((s) => s.values.every((value) => value === s.values[0]))) {
        section.append(element('p', 'pa-note', 'The populations stay constant across all ' + n + ' saved frames.'));
      }
    }
  }

  function peptideAtlasRow(rmsf, rama) {
    const cards = [];

    // 1. Per-Residue Cα RMSF card + 3D Mobility color button
    if (rmsf?.chains?.length) {
      const group = element('section', 'pa-group');
      const head = element('div', 'pa-heading');
      const chains = rmsf.chains;
      const defaultReadout = chains.length === 1
        ? `Mean ${chains[0].mean_A.toFixed(2)} Å · Peak Res ${chains[0].max_residue} (${chains[0].max_A.toFixed(2)} Å)`
        : `Range ${rmsf.min_A.toFixed(2)}–${rmsf.max_A.toFixed(2)} Å`;
      const readout = element('output', 'pa-current', defaultReadout);
      const headRight = element('div', 'pa-head-right');
      let rmsfGraph = null;
      const colorBtn = onColorMode ? element('button', 'pa-export-btn', '3D Mobility') : null;
      if (colorBtn) {
        colorBtn.type = 'button';
        colorBtn.title = 'Color the 3D structure by per-residue Cα RMSF';
        colorBtn.onclick = () => onColorMode('rmsf');
      }
      headRight.append(readout, exportButtons('ca-rmsf', () => {
        const maxR = Math.max(...chains.map((c) => c.values.length));
        const hdr = ['residue', ...chains.map((c, idx) => slugify(c.label || 'chain-' + (idx + 1)) + '_rmsf_A')];
        const rows = [hdr.join(',')];
        for (let r = 0; r < maxR; r++) {
          rows.push([r + 1, ...chains.map((c) => c.values[r] ?? '')].join(','));
        }
        return rows.join('\n') + '\n';
      }, () => rmsfGraph?.svg, [colorBtn]));
      head.append(element('h3', '', 'Per-residue Cα RMSF'), headRight);
      group.append(
        head,
        element('p', 'pa-sub', '2-pass Kabsch-aligned per chain · backbone flexibility (Å)'),
      );

      const rmsfSeries = chains.map((c, idx) => ({
        key: 'c' + idx,
        label: c.label ?? (chains.length > 1 ? `Chain ${String.fromCharCode(65 + idx)}` : 'Cα RMSF'),
        shortLabel: (c.label ?? `Chain ${String.fromCharCode(65 + idx)}`).split('·')[0].trim(),
        badge: `${c.mean_A.toFixed(2)} Å`,
        x: Array.from({ length: c.values.length }, (_, i) => i + 1),
        y: c.values,
        color: chains.length === 1 ? '#2879b3' : SERIES_PALETTE[idx % SERIES_PALETTE.length],
        width: 2.0,
        markers: true,
        area: chains.length === 1,
        visible: true,
      }));

      if (chains.length > 1) {
        const legend = element('div', 'pa-legend pa-compact-legend');
        for (const s of rmsfSeries) {
          legend.append(legendItem(s.shortLabel, { color: s.color, badge: s.badge, title: 'Toggle ' + s.label },
            (visible) => { s.visible = visible; rmsfGraph.render(); }));
        }
        group.append(legend);
      }

      const maxR = Math.max(...chains.map((c) => c.values.length));
      const maxVal = Math.max(0.2, rmsf.max_A * 1.12);
      const { range: yRange, ticks: yTicks } = niceScale(0, maxVal, { zero: true, divs: 4, minSpan: 0.1 });
      const xStep = maxR <= 8 ? 1 : maxR <= 20 ? 3 : Math.ceil(maxR / 6);
      const xTicks = [1];
      for (let r = 1 + xStep; r < maxR; r += xStep) xTicks.push(r);
      if (xTicks.at(-1) !== maxR) xTicks.push(maxR);

      const surface = element('div', 'pa-surface pa-scalar');
      group.append(surface);
      rmsfGraph = curveChart(surface, {
        xRange: [1, Math.max(2, maxR)],
        xTicks,
        yRange,
        yTicks,
        height: 256,
        xLabel: 'Residue index',
        yLabel: 'Cα RMSF (Å)',
        series: rmsfSeries,
        onHover: (rVal) => {
          if (rVal === null) { readout.textContent = defaultReadout; return; }
          const rIdx = Math.max(0, Math.min(maxR - 1, Math.round(rVal) - 1));
          const bits = [`Res ${rIdx + 1}`];
          for (const s of rmsfSeries) {
            if (s.visible === false || s.y[rIdx] === undefined) continue;
            bits.push(chains.length > 1 ? `${s.shortLabel} ${s.y[rIdx].toFixed(2)} Å` : `${s.y[rIdx].toFixed(2)} Å`);
          }
          readout.textContent = bits.join(' · ');
        },
      });
      graphs.push(rmsfGraph);
      cards.push(group);
    }

    // 2. Ramachandran (phi, psi) Map card
    if (rama?.chains?.length) {
      const group = element('section', 'pa-group pa-rama-card');
      const head = element('div', 'pa-heading');
      const basinSummary = (list) => {
        const tot = list.reduce((s, c) => s + c.residues.length, 0) || 1;
        const avg = (k) => (list.reduce((s, c) => s + (c.basins?.[k] ?? 0) * c.residues.length, 0) / tot) * 100;
        return `αR ${avg('alpha_R').toFixed(1)}% · β ${avg('beta').toFixed(1)}% · PPII ${avg('ppii').toFixed(1)}% · αL ${avg('alpha_L').toFixed(1)}%`;
      };
      let defaultText = basinSummary(rama.chains);
      const readout = element('output', 'pa-current', defaultText);
      const headRight = element('div', 'pa-head-right');
      headRight.append(readout, exportButtons('ramachandran', () => {
        const rows = ['frame,time_or_step,chain,residue,phi_deg,psi_deg'];
        rama.chains.forEach((ch, ci) => {
          const cName = ch.label || `Chain_${ci + 1}`;
          const M = ch.residues.length;
          for (let f = 0; f < rama.frames; f++) {
            const tVal = axis?.x?.[f] ?? f;
            const off = f * M;
            for (let k = 0; k < M; k++) {
              rows.push(`${f + 1},${tVal},"${cName.replace(/"/g, '""')}",${ch.residues[k]},${ch.phi[off + k]},${ch.psi[off + k]}`);
            }
          }
        });
        return rows.join('\n') + '\n';
      }, null));
      head.append(element('h3', '', 'Ramachandran (φ, ψ)'), headRight);
      const totalRes = rama.chains.reduce((s, c) => s + c.residues.length, 0);
      group.append(
        head,
        element('p', 'pa-sub', `${totalRes} dihedral pairs · Lovell/Richardson contours · live frame markers (●)`),
      );

      let ramaGraph = null;
      if (rama.chains.length > 1) {
        const bar = element('div', 'pa-rama-controls');
        const pills = [];
        const addPill = (label, idx) => {
          const btn = element('button', 'pa-pill', label);
          btn.type = 'button';
          btn.setAttribute('aria-pressed', String(idx === -1));
          btn.onclick = () => {
            for (const p of pills) p.setAttribute('aria-pressed', 'false');
            btn.setAttribute('aria-pressed', 'true');
            defaultText = basinSummary(idx === -1 ? rama.chains : [rama.chains[idx]]);
            readout.textContent = defaultText;
            ramaGraph?.setChain(idx);
          };
          pills.push(btn);
          bar.append(btn);
        };
        addPill('All', -1);
        rama.chains.forEach((ch, idx) => addPill((ch.label || `Chain ${String.fromCharCode(65 + idx)}`).split('·')[0].trim(), idx));
        group.append(bar);
      }

      const surface = element('div', 'pa-surface');
      group.append(surface);
      ramaGraph = ramachandranPlot(surface, {
        rama,
        dsspPeptides: peptides,
        onHover: (info) => {
          if (!info) { readout.textContent = defaultText; return; }
          if (info.marker) {
            const m = info.marker;
            const pfx = rama.chains.length > 1 && m.chainLabel ? m.chainLabel.split('·')[0].trim() + ' ' : '';
            const ss = m.code ? ` · ${classes[m.code]?.name ?? m.code}` : '';
            readout.textContent = `${pfx}Res ${m.resNum} · φ ${m.phi.toFixed(1)}°, ψ ${m.psi.toFixed(1)}°${ss}`;
          } else {
            readout.textContent = `φ ${info.phi.toFixed(0)}°, ψ ${info.psi.toFixed(0)}°`;
          }
        },
      });
      graphs.push(ramaGraph);
      cards.push(group);
    }

    if (cards.length === 1) {
      host.append(cards[0]);
    } else if (cards.length > 1) {
      const grid = element('div', 'pa-plots');
      grid.append(...cards);
      host.append(grid);
    }
  }

  function waterAnalysis(result, water) {
    const { rdf, msd } = water;
    const span = result.times_fs?.length > 1 ? result.times_fs.at(-1) - result.times_fs[0] : 0;
    const prodStart = water.production_start_frame ?? 0;
    const eqSpan = Number.isFinite(water.equilibration_duration_fs) && water.equilibration_duration_fs > 0
      ? water.equilibration_duration_fs
      : (msd?.equilibration_discarded_ps > 0 ? msd.equilibration_discarded_ps * 1000 : 0);
    const prodSpan = Number.isFinite(water.production_duration_fs) && water.production_duration_fs > 0
      ? water.production_duration_fs
      : (prodStart > 0 && result.times_fs?.length > prodStart
          ? result.times_fs.at(-1) - result.times_fs[prodStart]
          : span);
    const eqNote = prodStart > 0
      ? (eqSpan > 0 ? ` (first ${formatTime(eqSpan)} equilibration discarded)` : ' (initial 25% equilibration discarded)')
      : '';
    const sampleDesc = n > 1
      ? (prodSpan > 0
          ? `Production ${formatTime(prodSpan)}${eqNote} · ${water.frames_analyzed} frames`
          : `Averaged over ${water.frames_analyzed} frames${eqNote}`)
      : (result.snapshot_preview ? 'Equilibrated 300 K snapshot · run dynamics for self-diffusion & linearity analysis' : 'Single configuration');

    const topCards = [];

    // 1. Half-Width Intermolecular Partial RDF Card (1.2–5.0 Å) + Running CN n_OO(r)
    if (rdf?.r?.length) {
      const section = element('section', 'pa-group pa-water-rdf');
      const head = element('div', 'pa-heading');
      const ord = water.structure_order;
      const ordBits = [];
      if (Number.isFinite(ord?.hbonds_per_water)) ordBits.push(`${ord.hbonds_per_water.toFixed(2)} H-bonds/H₂O`);
      if (Number.isFinite(ord?.tetrahedral_q)) ordBits.push(`q = ${ord.tetrahedral_q.toFixed(2)}`);
      const defaultReadout = `CN(O–O) = ${rdf.oo_cn.toFixed(2)} (< ${rdf.oo_min_r.toFixed(2)} Å)` + (ordBits.length ? ' · ' + ordBits.join(' · ') : '');
      const readout = element('output', 'pa-current', defaultReadout);
      const headRight = element('div', 'pa-head-right');
      let rdfGraph = null;
      const hasNOO = Array.isArray(rdf.n_OO) && rdf.n_OO.length === rdf.r.length;
      headRight.append(readout, exportButtons('water-rdf', () => (
        (hasNOO ? 'r_A,g_OO,g_OH,g_HH,n_OO\n' : 'r_A,g_OO,g_OH,g_HH\n')
        + rdf.r.map((rv, i) => hasNOO
          ? `${rv},${rdf.g_OO[i]},${rdf.g_OH[i]},${rdf.g_HH[i]},${rdf.n_OO[i]}`
          : `${rv},${rdf.g_OO[i]},${rdf.g_OH[i]},${rdf.g_HH[i]}`).join('\n') + '\n'
      ), () => rdfGraph?.svg));
      head.append(element('h3', '', 'Intermolecular g(r)'), headRight);
      section.append(
        head,
        subtitle(
          `${water.molecules} H₂O · ${water.density_g_cm3.toFixed(3)} g/cm³ (L = ${water.box_L_A.toFixed(2)} Å) · ${sampleDesc} · `,
          refLink('Skinner et al. 2013', 'https://doi.org/10.1063/1.4790861', 'Benchmark ambient water X-ray g_OO(r) at 295 K, J. Chem. Phys. 138, 074506 (2013)'),
          ' · ',
          refLink('Soper 2013', 'https://doi.org/10.1155/2013/279463', 'Water partial radial distribution functions, ISRN Phys. Chem. 279463 (2013)'),
        ),
      );

      const rMax = Math.min(5.0, Math.ceil(rdf.r.at(-1) * 10) / 10);
      const rSub = [], gOOSub = [], gOHSub = [], gHHSub = [], nOOSub = [];
      for (let i = 0; i < rdf.r.length; i++) {
        if (rdf.r[i] <= rMax + 1e-6) {
          rSub.push(rdf.r[i]);
          gOOSub.push(rdf.g_OO[i]);
          gOHSub.push(rdf.g_OH[i]);
          gHHSub.push(rdf.g_HH[i]);
          if (hasNOO) nOOSub.push(rdf.n_OO[i]);
        }
      }
      const expR = [], expG = [];
      for (let i = 0; i < SKINNER_2013_GOO.g.length; i++) {
        const rv = Number((SKINNER_2013_GOO.r0 + i * SKINNER_2013_GOO.dr).toFixed(3));
        if (rv <= rMax + 1e-6) { expR.push(rv); expG.push(SKINNER_2013_GOO.g[i]); }
      }
      const ambientT = !Number.isFinite(water.target_T_K) || (water.target_T_K >= 285 && water.target_T_K <= 310);
      const rdfSeries = [
        { key: 'g_OO', label: 'O–O', badge: `${rdf.oo_peak_g.toFixed(2)} @ ${rdf.oo_peak_r.toFixed(2)}Å`, x: rSub, y: gOOSub, color: '#c95715', width: 2.1, visible: true },
        { key: 'exp_OO', label: 'Exp (295 K)', badge: '2.58 @ 2.80Å', x: expR, y: expG, color: '#5f6775', dash: '5 3.5', width: 1.65, visible: ambientT },
        { key: 'g_OH', label: 'O–H', badge: `${rdf.oh_peak_g.toFixed(2)} @ ${rdf.oh_peak_r.toFixed(2)}Å`, x: rSub, y: gOHSub, color: '#2879b3', width: 1.85, visible: true },
        { key: 'g_HH', label: 'H–H', badge: `${rdf.hh_peak_g.toFixed(2)} @ ${rdf.hh_peak_r.toFixed(2)}Å`, x: rSub, y: gHHSub, color: '#2e8b67', width: 1.8, visible: true },
        ...(hasNOO ? [{
          key: 'n_OO', label: 'n_OO(r)', badge: `CN ${rdf.oo_cn.toFixed(2)}`,
          x: rSub, y: nOOSub, color: '#6b4f8c', dash: '2.5 2.5', width: 1.65, axis: 'y2', visible: true,
        }] : []),
      ];

      const legend = element('div', 'pa-legend pa-compact-legend');
      section.append(legend);
      for (const s of rdfSeries) {
        const btn = legendItem(s.label, {
          color: s.color, mark: s.dash ? 'pa-swatch pa-swatch-dashed' : 'pa-swatch', badge: s.badge, title: 'Toggle ' + s.label,
        }, (visible) => { s.visible = visible; rdfGraph.render(); });
        if (!s.visible) btn.setAttribute('aria-pressed', 'false');
        legend.append(btn);
      }

      const topG = Math.max(2.65, ...gOOSub, ...gOHSub, ...gHHSub);
      const { range: yRange, ticks: yTicks } = niceScale(0, topG * 1.06, { zero: true, divs: 4, minSpan: 1 });
      const topN = hasNOO ? Math.max(4, ...nOOSub) : 10;
      const y2 = hasNOO ? niceScale(0, topN * 1.04, { zero: true, divs: 4, minSpan: 2 }) : null;
      const cleanXTicks = [];
      for (let x = 1.5; x <= rMax + 1e-6; x += 0.5) cleanXTicks.push(Number(x.toFixed(1)));

      const surface = element('div', 'pa-surface pa-scalar');
      section.append(surface);
      rdfGraph = curveChart(surface, {
        xRange: [1.2, rMax],
        xTicks: cleanXTicks,
        yRange,
        yTicks,
        y2Range: y2?.range ?? null,
        y2Ticks: y2?.ticks ?? null,
        y2Color: '#6b4f8c',
        y2Label: hasNOO ? 'n_OO(r)' : '',
        xLabel: 'Pair distance r (Å)',
        yLabel: 'g(r)',
        series: rdfSeries,
        hGuides: [{ y: 1.0, label: 'Bulk ideal-gas limit g(r) = 1' }],
        vGuides: [{ x: rdf.oo_min_r, dash: '2 3', color: '#9aa3b0', label: `1st O–O shell cutoff ${rdf.oo_min_r.toFixed(2)} Å` }],
        onHover: (rVal, vals) => {
          if (rVal === null) { readout.textContent = defaultReadout; return; }
          const parts = [`r = ${rVal.toFixed(2)} Å`];
          if (vals.g_OO !== undefined) parts.push(`O–O ${vals.g_OO.toFixed(2)}`);
          if (vals.n_OO !== undefined) parts.push(`n_OO ${vals.n_OO.toFixed(2)}`);
          if (vals.exp_OO !== undefined) parts.push(`Exp ${vals.exp_OO.toFixed(2)}`);
          if (vals.g_OH !== undefined) parts.push(`O–H ${vals.g_OH.toFixed(2)}`);
          if (vals.g_HH !== undefined) parts.push(`H–H ${vals.g_HH.toFixed(2)}`);
          readout.textContent = parts.join(' · ');
        },
      });
      graphs.push(rdfGraph);
      topCards.push(section);
    }

    // 2. Half-Width Single-Panel Self-Diffusion Card
    if (msd?.tau_ps?.length >= 4) {
      const group = element('section', 'pa-group pa-water-msd');
      const head = element('div', 'pa-heading');
      const hasYh = Number.isFinite(msd.D_yh_1e5_cm2_s);
      const dMain = hasYh ? msd.D_yh_1e5_cm2_s : msd.D_1e5_cm2_s;
      const defaultText = hasYh
        ? `D(+YH) = ${dMain.toFixed(2)} (raw ${msd.D_1e5_cm2_s.toFixed(2)}) × 10⁻⁵ cm²/s`
        : `D = ${msd.D_1e5_cm2_s.toFixed(2)} × 10⁻⁵ cm²/s`;
      const out = element('output', 'pa-current', defaultText);
      const headRight = element('div', 'pa-head-right');
      let linGraph = null;
      headRight.append(out, exportButtons('water-msd', () => (
        'tau_ps,msd_A2\n' + msd.tau_ps.map((t, i) => `${t},${msd.msd_A2[i]}`).join('\n') + '\n'
      ), () => linGraph?.svg));
      head.append(element('h3', '', 'Self-diffusion · COM MSD(τ)'), headRight);

      const tauEnd = msd.tau_ps.at(-1);
      const r2Val = Number.isFinite(msd.r2) ? msd.r2 : 1;
      const r2Str = r2Val >= 0.9995 ? '1.000' : r2Val.toFixed(3);
      const alphaVal = Number.isFinite(msd.alpha) ? msd.alpha : null;
      const linInfo = alphaVal !== null
        ? ` · R² = ${r2Str}, α = ${alphaVal.toFixed(2)}${alphaVal < 0.90 || tauEnd < 5 ? ' (pre-diffusive)' : ''}`
        : ` · R² = ${r2Str}`;

      const expDA2Ns = Math.round((msd.exp_D_1e5_cm2_s ?? 2.30) * 100);
      const expTLabel = Number.isFinite(msd.exp_D_T_K) ? `${Math.round(msd.exp_D_T_K)} K` : '298 K';
      const yhText = hasYh
        ? `${msd.D_yh_A2_ns.toFixed(0)} Å²/ns (+YH) / ${msd.D_A2_ns.toFixed(0)} raw vs ${expTLabel} exp ${expDA2Ns} Å²/ns`
        : `${msd.D_A2_ns.toFixed(0)} Å²/ns vs ${expTLabel} exp ${expDA2Ns} Å²/ns`;
      const eqPs = Number.isFinite(msd.equilibration_discarded_ps) && msd.equilibration_discarded_ps > 0
        ? msd.equilibration_discarded_ps
        : (eqSpan > 0 ? eqSpan / 1000 : 0);
      const prodPs = Number.isFinite(msd.production_ps) && msd.production_ps > 0
        ? msd.production_ps
        : (prodSpan > 0 ? prodSpan / 1000 : 0);
      const eqDetail = eqPs > 0
        ? ` · First ${formatTime(eqPs * 1000)} equilibration discarded (${formatTime(prodPs * 1000)} production)`
        : (prodStart > 0 ? ' · Initial 25% equilibration discarded' : '');
      group.append(
        head,
        subtitle(
          `${yhText}${eqDetail}${linInfo} · `,
          refLink('Holz et al. 2000', 'https://doi.org/10.1039/b005319h', 'Temperature-dependent self-diffusion coefficients of water (273-373 K), PCCP 2, 4740 (2000)'),
          ' · ',
          refLink('Yeh & Hummer 2004', 'https://doi.org/10.1021/jp0477147', 'System-size dependence of diffusion coefficients in periodic simulations, J. Phys. Chem. B 108, 15873 (2004)'),
        ),
      );

      const fitFmt = (v) => v >= 10 ? v.toFixed(0) : v >= 1 ? v.toFixed(1) : v.toFixed(2);
      const fitLabel = `${fitFmt(msd.fit_start_ps)}–${fitFmt(msd.fit_end_ps)} ps`;
      const fitX = [msd.fit_start_ps, msd.fit_end_ps];
      const fitY = fitX.map((t) => msd.fit_slope_A2_ps * t + msd.fit_intercept_A2);
      const expSlope = 6 * ((msd.exp_D_1e5_cm2_s ?? 2.30) / 10);
      const expX = [0, tauEnd];
      const expY = [0, expSlope * tauEnd];

      const linMsdSeries = { key: 'msd', label: 'COM MSD(τ)', x: msd.tau_ps, y: msd.msd_A2, color: '#1f6f8b', width: 2.1, visible: true };
      const linFitSeries = { key: 'fit', label: `Einstein fit (${fitLabel})`, x: fitX, y: fitY, color: '#c95715', dash: '5 3', width: 1.95, noDot: true, visible: true };
      const linExpSeries = { key: 'exp', label: `${expTLabel} exp (${expDA2Ns} Å²/ns)`, x: expX, y: expY, color: '#6b7280', dash: '4 3.5', width: 1.45, noDot: true, visible: true };
      const shadeBand = { x0: msd.fit_start_ps, x1: msd.fit_end_ps, color: '#1f6f8b', opacity: 0.085, visible: true, label: `Diffusive fitting window (${fitLabel})` };

      const msdLegend = element('div', 'pa-legend pa-compact-legend');
      for (const [label, color, mark, target] of [
        ['COM MSD(τ)', '#1f6f8b', 'pa-swatch', linMsdSeries],
        [`Einstein fit (${fitLabel})`, '#c95715', 'pa-swatch pa-swatch-dashed', linFitSeries],
        [`Exp (${expDA2Ns} Å²/ns)`, '#6b7280', 'pa-swatch pa-swatch-dashed', linExpSeries],
        ['Fit window', undefined, 'pa-swatch-band', shadeBand],
      ]) msdLegend.append(legendItem(label, { color, mark }, (visible) => { target.visible = visible; linGraph.render(); }));
      group.append(msdLegend);

      const surface = element('div', 'pa-surface pa-scalar');
      group.append(surface);

      const simMaxY = Math.max(0.05, ...msd.msd_A2, ...fitY);
      const { range: linYRange, ticks: linYTicks } = niceScale(0, simMaxY * 1.12, { zero: true, divs: 4, minSpan: 0.02 });
      const linGuides = [
        { x: msd.fit_start_ps, color: '#647082', dash: '3.5 3', label: `Fit window start ${msd.fit_start_ps} ps` },
        ...(msd.fit_end_ps < tauEnd * 0.985 ? [{ x: msd.fit_end_ps, color: '#647082', dash: '3.5 3', label: `Fit window end ${msd.fit_end_ps} ps` }] : []),
      ];
      linGraph = curveChart(surface, {
        xRange: [0, tauEnd],
        yRange: linYRange,
        yTicks: linYTicks,
        xLabel: 'Lag time τ (ps)',
        yLabel: 'MSD = 6Dτ + c (Å²)',
        shadeX: shadeBand,
        vGuides: linGuides,
        series: [linExpSeries, linMsdSeries, linFitSeries],
        onHover: (tau, vals) => {
          if (tau === null) { out.textContent = defaultText; return; }
          const sim = vals.msd !== undefined ? `${vals.msd.toFixed(2)} Å²` : '';
          out.textContent = `τ = ${tau.toFixed(tauEnd >= 100 ? 0 : 2)} ps` + (sim ? ` · MSD ${sim}` : '');
        },
      });
      graphs.push(linGraph);
      topCards.push(group);
    }

    if (topCards.length) {
      const topGrid = element('div', 'pa-plots pa-water-top');
      topGrid.append(...topCards);
      host.append(topGrid);
    }
  }

  function signedBarsChart(surface, getRows, { unit = 'eV', digits = 4, splitFirst = false, valWidth = 108, labelWidth = 108 } = {}) {
    const svg = vector('svg', { class: 'pa-chart pa-static-chart pa-bar-chart', role: 'img', 'aria-label': 'Signed energy decomposition bar chart' });
    surface.append(svg);
    function render() {
      const rows = getRows();
      const width = Math.max(240, Math.floor(surface.clientWidth) || 420);
      const compact = width < 380;
      const lw = compact ? Math.min(labelWidth, 92) : labelWidth;
      const vw = compact ? Math.min(valWidth, 92) : valWidth;
      const barL = lw + 6, barR = Math.max(barL + 60, width - vw - 6);
      const rowH = 26, barH = 14;
      const physVals = rows.slice(1).map(r => Math.abs(r.value));
      const maxPhys = Math.max(...physVals, 1e-6);
      const doSplit = splitFirst && rows.length > 1 && Math.abs(rows[0].value) > 3 * maxPhys;
      const totalH = doSplit
        ? (10 + rowH + 26 + (rows.length - 1) * rowH + 24)
        : (10 + rows.length * rowH + 24);
      svg.setAttribute('viewBox', `0 0 ${width} ${totalH}`);
      svg.replaceChildren();

      const drawGroup = (items, y0, showAxis) => {
        const vals = items.map(r => r.value);
        let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
        if (hi - lo < 1e-6) { lo = -1; hi = 1; }
        const pad = 0.09 * (hi - lo);
        if (lo < 0) lo -= pad;
        if (hi > 0) hi += pad;
        const xOf = v => barL + ((v - lo) / (hi - lo)) * (barR - barL);
        const xz = xOf(0);
        const yBot = y0 + items.length * rowH;

        if (showAxis) {
          const { ticks } = niceScale(lo, hi, { divs: compact ? 3 : 4, minSpan: 1e-3 });
          const cleanTicks = ticks.filter(t => t >= lo - 1e-9 && t <= hi + 1e-9);
          for (const tk of cleanTicks) {
            const x = xOf(tk);
            svg.append(
              vector('line', { x1: x, y1: y0 - 2, x2: x, y2: yBot, class: 'pa-grid', opacity: Math.abs(tk) < 1e-9 ? 0 : 0.7 }),
              vector('text', { x, y: yBot + 14, 'text-anchor': Math.abs(x - barL) < 8 ? 'start' : Math.abs(x - barR) < 8 ? 'end' : 'middle' },
                Math.abs(tk) < 1e-9 ? '0' : (tk < 0 ? '−' : '+') + numeric(Math.abs(tk), 2)),
            );
          }
          svg.append(vector('text', { x: barR + 4, y: yBot + 14, 'text-anchor': 'start', class: 'pa-bar-unit' }, unit));
        }

        svg.append(vector('line', { x1: xz, y1: y0 - 3, x2: xz, y2: yBot, stroke: '#8c96a6', 'stroke-width': 1.25 }));

        items.forEach((item, idx) => {
          const yc = y0 + idx * rowH + rowH * 0.5;
          const xEnd = xOf(item.value);
          const xLeft = Math.min(xz, xEnd), wBar = Math.max(1.5, Math.abs(xEnd - xz));
          const lbl = vector('text', { x: lw, y: yc + 4, 'text-anchor': 'end', class: 'pa-bar-label' }, compact && item.shortLabel ? item.shortLabel : item.label);
          if (item.title) lbl.append(vector('title', {}, item.title));
          const rect = vector('rect', {
            x: xLeft, y: yc - barH * 0.5, width: wBar, height: barH, rx: 3,
            fill: item.color, 'fill-opacity': 0.88,
          });
          rect.append(vector('title', {}, item.title || `${item.label}: ${signed(item.value, digits)} ${unit}`));
          const valText = item.text ?? `${signed(item.value, digits)} ${unit}`;
          const valEl = vector('text', { x: width - 2, y: yc + 4, 'text-anchor': 'end', class: 'pa-bar-val' }, valText);
          if (item.title) valEl.append(vector('title', {}, item.title));
          svg.append(lbl, rect, valEl);
        });
        return yBot;
      };

      if (doSplit) {
        const yAfterFirst = drawGroup([rows[0]], 10, false);
        const ySep = yAfterFirst + 10;
        svg.append(
          vector('line', { x1: barL, y1: ySep, x2: width - 2, y2: ySep, stroke: '#e2e6ed', 'stroke-dasharray': '3 3', 'stroke-width': 1 }),
          vector('text', { x: barL, y: ySep + 13, 'text-anchor': 'start', class: 'pa-bar-sub' }, 'Explicit repulsion & long-range terms (shared scale)'),
        );
        drawGroup(rows.slice(1), ySep + 19, true);
      } else {
        drawGroup(rows, 10, true);
      }
    }
    const dispose = observeWidth(surface, render);
    render();
    return { move() {}, render, svg, dispose };
  }

  function energyDecompositionCard(parent, result) {
    const ec = result.energy_components;
    if (!ec || !DECOMP_TERMS.every(t => ec[t.key]?.length === n && ec[t.key].every(Number.isFinite))) return false;
    const section = element('section', 'pa-group pa-decomp');
    const head = element('div', 'pa-heading');
    const headRight = element('div', 'pa-head-right');
    const totalOut = element('output', 'pa-current');
    let viewMode = n >= 2 ? 'series' : 'bars';
    let barGraph = null, tsGraph = null;

    let modeWrap = null;
    if (n >= 2) {
      modeWrap = element('div', 'pa-seg');
      const btnSeries = element('button', 'pa-seg-btn', 'ΔE(t)');
      const btnBars = element('button', 'pa-seg-btn', 'Bars');
      btnSeries.type = btnBars.type = 'button';
      const syncMode = () => {
        btnSeries.setAttribute('aria-pressed', String(viewMode === 'series'));
        btnBars.setAttribute('aria-pressed', String(viewMode === 'bars'));
        seriesWrap.hidden = viewMode !== 'series';
        barsWrap.hidden = viewMode !== 'bars';
        if (viewMode === 'bars') barGraph?.render();
        else tsGraph?.render();
      };
      btnSeries.onclick = () => { if (viewMode !== 'series') { viewMode = 'series'; syncMode(); } };
      btnBars.onclick = () => { if (viewMode !== 'bars') { viewMode = 'bars'; syncMode(); } };
      modeWrap.append(btnSeries, btnBars);
      headRight.append(modeWrap);
    }

    const csvBuilder = () => {
      const hdr = n > 1
        ? [axis.label + (axis.unit ? ' (' + axis.unit + ')' : ''), 'E_total (eV)', 'E_short_ML (eV)', 'E_ZBL (eV)', 'E_elec (eV)', 'E_disp (eV)']
        : ['component', 'energy_eV', 'energy_kcal_mol'];
      if (n > 1) {
        return [hdr.join(','), ...axis.x.map((x, i) => [
          x, result.energies[i], ec.short[i], ec.zbl[i], ec.elec[i], ec.disp[i],
        ].join(','))].join('\n') + '\n';
      }
      const rows = [
        ['total', result.energies[0], result.energies[0] * KCAL_PER_EV],
        ['short_range_ml', ec.short[0], ec.short[0] * KCAL_PER_EV],
        ['zbl_repulsion', ec.zbl[0], ec.zbl[0] * KCAL_PER_EV],
        ['electrostatics', ec.elec[0], ec.elec[0] * KCAL_PER_EV],
        ['dispersion', ec.disp[0], ec.disp[0] * KCAL_PER_EV],
      ];
      return [hdr.join(','), ...rows.map(r => r.join(','))].join('\n') + '\n';
    };
    headRight.append(totalOut, exportButtons('energy-decomposition', csvBuilder, () => (viewMode === 'bars' ? barGraph?.svg : tsGraph?.svg)));
    head.append(element('h3', '', 'Physical energy decomposition'), headRight);
    section.append(head);
    const subText = n > 1
      ? 'SO3LR energy terms: short-range ML + ZBL repulsion + electrostatics + dispersion · ΔE(t) relative to frame 1'
      : 'SO3LR additive physics terms: E_total = E_SR + E_ZBL + E_elec + E_disp';
    section.append(element('p', 'pa-sub', subText));

    const barsWrap = element('div', 'pa-surface pa-scalar');
    const seriesWrap = element('div', 'pa-decomp-series');
    section.append(barsWrap);
    if (n >= 2) section.append(seriesWrap);

    let currentIdx = n - 1;
    barGraph = signedBarsChart(barsWrap, () => DECOMP_TERMS.map(t => {
      const v = ec[t.key][currentIdx];
      return {
        label: t.label,
        shortLabel: t.shortLabel,
        color: t.color,
        value: v,
        title: `${t.label}: ${signed(v, 5)} eV (${signed(v * KCAL_PER_EV, 2)} kcal/mol)`,
      };
    }), { unit: 'eV', digits: 4, splitFirst: true });
    graphs.push(barGraph);

    const badgeEls = new Map();
    let tsSeries = null;
    const rebuildTs = () => {
      if (!tsSeries) return;
      if (tsGraph) {
        tsGraph.dispose();
        const pos = graphs.indexOf(tsGraph);
        if (pos >= 0) graphs.splice(pos, 1);
      }
      tsSurface.replaceChildren();
      const vis = tsSeries.filter(s => s.visible);
      const allVals = (vis.length ? vis : tsSeries).flatMap(s => s.values);
      const lo = Math.min(0, ...allVals), hi = Math.max(0, ...allVals);
      const { range, ticks } = niceScale(lo, hi, { minSpan: 1e-4 });
      tsGraph = chart(tsSurface, {
        axis, yRange: range, yTicks: ticks, series: tsSeries,
        name: 'Energy component changes ΔE (eV)', onFrame: go, reference: 0, small: true,
      });
      graphs.push(tsGraph);
      tsGraph.move(currentIdx);
    };
    const tsSurface = element('div', 'pa-surface pa-scalar');
    if (n >= 2) {
      const legend = element('div', 'pa-legend pa-compact-legend');
      tsSeries = DECOMP_TERMS.map(t => {
        const v0 = ec[t.key][0];
        return {
          key: t.key, label: t.label, color: t.color, visible: true,
          values: ec[t.key].map(v => v - v0),
        };
      });
      for (const s of tsSeries) {
        const btn = legendItem(s.label, { color: s.color, badge: '', title: 'Toggle ' + s.label }, (visible) => {
          s.visible = visible;
          rebuildTs();
        });
        badgeEls.set(s.key, btn.querySelector('.pa-value'));
        legend.append(btn);
      }
      seriesWrap.append(legend, tsSurface);
      barsWrap.hidden = true;
      modeWrap.children[0].setAttribute('aria-pressed', 'true');
      modeWrap.children[1].setAttribute('aria-pressed', 'false');
      rebuildTs();
    }

    frameCallbacks.push((idx) => {
      currentIdx = idx;
      const sum = ec.short[idx] + ec.zbl[idx] + ec.elec[idx] + ec.disp[idx];
      totalOut.textContent = `Σ = ${signed(sum, 4)} eV`;
      const eTot = result.energies?.[idx];
      totalOut.title = Number.isFinite(eTot)
        ? `E_total = ${eTot.toFixed(6)} eV · Σ components = ${sum.toFixed(6)} eV (Δ = ${(eTot - sum).toExponential(2)} eV)`
        : `Σ components = ${sum.toFixed(6)} eV`;
      for (const t of DECOMP_TERMS) {
        const el = badgeEls.get(t.key);
        if (el) el.textContent = signed(ec[t.key][idx], 3) + ' eV';
      }
      if (!barsWrap.hidden) barGraph.render();
    });

    parent.append(section);
    return true;
  }

  function fragmentInteractionCard(parent, result) {
    const frag = result.fragments;
    if (!frag || !frag.components || frag.components.length < 2 || !onFragmentInteraction) return false;
    const section = element('section', 'pa-group pa-frag');
    const head = element('div', 'pa-heading');
    const headRight = element('div', 'pa-head-right');
    const heroOut = element('output', 'pa-current', `${frag.components.length} fragments detected`);
    let lastInteraction = frag.initialResult ?? null;
    let fragBarGraph = null;
    let computedAtFrame = lastInteraction ? activeIndex : null;

    const exportWrap = element('span', 'pa-frag-export');
    headRight.append(heroOut, exportWrap);
    head.append(element('h3', '', 'Fragment interaction'), headRight);
    section.append(head);

    const sub = element('p', 'pa-sub');
    section.append(sub);

    // State: which component indices are in A (Set); rest are in B.
    const inA = new Set(frag.defaultGroupA ?? [0]);
    let chargeA = frag.defaultChargeA ?? 0;
    const totalCharge = frag.totalCharge ?? 0;

    const groupInfo = () => {
      const idxA = [], idxB = [], compA = [], compB = [];
      frag.components.forEach((c, ci) => {
        if (inA.has(ci)) { idxA.push(...c.indices); compA.push(c); }
        else { idxB.push(...c.indices); compB.push(c); }
      });
      const describe = (list) => {
        if (!list.length) return 'none';
        const counts = new Map();
        for (const c of list) counts.set(c.prettyFormula, (counts.get(c.prettyFormula) ?? 0) + 1);
        return [...counts.entries()].map(([f, k]) => (k > 1 ? `${k}×${f}` : f)).join(' + ');
      };
      return {
        idxA, idxB,
        labelA: `${describe(compA)} (${idxA.length} ${idxA.length === 1 ? 'atom' : 'atoms'})`,
        labelB: `${describe(compB)} (${idxB.length} ${idxB.length === 1 ? 'atom' : 'atoms'})`,
      };
    };

    const controls = element('div', 'pa-frag-controls');
    const qALabel = element('label', 'pa-frag-charge');
    qALabel.append(document.createTextNode('q(A)'));
    const qAInput = document.createElement('input');
    qAInput.type = 'number'; qAInput.step = '1'; qAInput.min = '-10'; qAInput.max = '10';
    qAInput.value = String(chargeA);
    qAInput.setAttribute('aria-label', 'Fragment A integer charge');
    qALabel.append(qAInput, document.createTextNode('e'));
    const qBOut = element('span', 'pa-frag-qb');
    const runBtn = element('button', 'pa-frag-btn', 'Compute E(AB) − E(A) − E(B)');
    runBtn.type = 'button';
    controls.append(qALabel, qBOut, runBtn);
    section.append(controls);

    let chipBar = null;
    if (frag.components.length >= 3 && frag.components.length <= 8) {
      chipBar = element('div', 'pa-frag-chips');
      section.append(chipBar);
    }

    const errEl = element('p', 'pa-frag-err');
    errEl.hidden = true;
    const outputWrap = element('div', 'pa-frag-output');
    outputWrap.hidden = true;
    section.append(errEl, outputWrap);

    const syncLabels = () => {
      const { labelA, labelB, idxA, idxB } = groupInfo();
      const qB = totalCharge - chargeA;
      sub.textContent = `A: ${labelA}  ↔  B: ${labelB} · E(AB) − E(A) − E(B)`;
      qBOut.textContent = `q(B) = ${qB > 0 ? '+' : qB < 0 ? '−' : ''}${Math.abs(qB)} e`;
      runBtn.disabled = !idxA.length || !idxB.length;
      if (chipBar) {
        chipBar.replaceChildren(...frag.components.map((c, ci) => {
          const isA = inA.has(ci);
          const chip = element('button', 'pa-frag-chip' + (isA ? ' is-a' : ' is-b'), `${c.prettyFormula} · ${isA ? 'A' : 'B'}`);
          chip.type = 'button';
          chip.title = `Click to move ${c.prettyFormula} to Fragment ${isA ? 'B' : 'A'}`;
          chip.onclick = () => {
            if (isA && inA.size === 1) return;
            if (!isA && inA.size === frag.components.length - 1) return;
            if (isA) inA.delete(ci); else inA.add(ci);
            // Re-infer default charge of A from current frame partial charges if available
            const qFrame = result.partial_charges?.[activeIndex];
            if (qFrame) {
              let sumA = 0;
              for (const k of groupInfo().idxA) sumA += qFrame[k];
              chargeA = Math.round(sumA);
              qAInput.value = String(chargeA);
            }
            errEl.hidden = true;
            if (lastInteraction) runBtn.textContent = 'Recompute';
            syncLabels();
          };
          return chip;
        }));
      }
    };

    const renderResult = (res) => {
      lastInteraction = res;
      if (fragBarGraph) {
        fragBarGraph.dispose();
        const pos = graphs.indexOf(fragBarGraph);
        if (pos >= 0) graphs.splice(pos, 1);
        fragBarGraph = null;
      }
      outputWrap.replaceChildren();
      exportWrap.replaceChildren();
      if (!res) { outputWrap.hidden = true; return; }
      outputWrap.hidden = false;
      heroOut.textContent = `ΔE = ${signed(res.dE_kcal, 2)} kcal/mol (${signed(res.dE_eV, 4)} eV)`;

      const summary = element('div', 'pa-frag-metrics');
      const addMetric = (k, v, detail) => {
        const box = element('div', 'pa-frag-metric');
        box.append(element('small', '', k), element('strong', '', v));
        if (detail) box.append(element('span', '', detail));
        summary.append(box);
      };
      addMetric('Total ΔE', `${signed(res.dE_kcal, 2)} kcal/mol`, `${signed(res.dE_eV, 4)} eV`);
      if (res.chargeTransfer) {
        const dq = res.chargeTransfer.dQ;
        const absDq = Math.abs(dq);
        const dir = absDq < 0.0005 ? 'negligible' : (dq > 0 ? 'e⁻: A → B' : 'e⁻: B → A');
        addMetric('Charge transfer ΔQ', `${signed(dq, 3)} e`, `${dir} · q(A) = ${signed(res.chargeTransfer.qA_in_AB, 3)} e`);
      }
      outputWrap.append(summary);

      if (res.components) {
        const c = res.components;
        const shortKcal = Number.isFinite(c.short_kcal) ? c.short_kcal : (c.short_eV ?? 0) * KCAL_PER_EV;
        const zblKcal = Number.isFinite(c.zbl_kcal) ? c.zbl_kcal : (c.zbl_eV ?? 0) * KCAL_PER_EV;
        const barSurface = element('div', 'pa-surface pa-scalar');
        outputWrap.append(barSurface);
        fragBarGraph = signedBarsChart(barSurface, () => [
          {
            label: 'ΔE_SR', shortLabel: 'SR', color: '#6d598a', value: shortKcal,
            text: `${signed(shortKcal, 2)} kcal/mol`,
            title: `ΔE_SR = ${signed(shortKcal, 3)} kcal/mol (${signed(c.short_eV, 5)} eV)`,
          },
          {
            label: 'ΔE_elec', shortLabel: 'Elec', color: '#2563eb', value: c.elec_kcal,
            text: `${signed(c.elec_kcal, 2)} kcal/mol`,
            title: `ΔE_elec = ${signed(c.elec_kcal, 3)} kcal/mol (${signed(c.elec_eV, 5)} eV)`,
          },
          {
            label: 'ΔE_disp', shortLabel: 'Disp', color: '#0d9488', value: c.disp_kcal,
            text: `${signed(c.disp_kcal, 2)} kcal/mol`,
            title: `ΔE_disp = ${signed(c.disp_kcal, 3)} kcal/mol (${signed(c.disp_eV, 5)} eV)`,
          },
          {
            label: 'ΔE_ZBL', shortLabel: 'ZBL', color: '#c2571a', value: zblKcal,
            text: `${signed(zblKcal, 2)} kcal/mol`,
            title: `ΔE_ZBL = ${signed(zblKcal, 3)} kcal/mol (${signed(c.zbl_eV, 5)} eV)`,
          },
        ], { unit: 'kcal/mol', digits: 2, splitFirst: false, labelWidth: 82, valWidth: 120 });
        graphs.push(fragBarGraph);
      }

      const info = groupInfo();
      exportWrap.append(exportButtons('fragment-interaction', () => {
        const rows = [
          ['term', 'eV', 'kcal_mol'],
          ['dE_total', res.dE_eV, res.dE_kcal],
          ...(res.components ? [
            ['dE_SR_plus_ZBL', res.components.sr_zbl_eV, res.components.sr_zbl_kcal],
            ['dE_short', res.components.short_eV, res.components.short_eV * KCAL_PER_EV],
            ['dE_zbl', res.components.zbl_eV, res.components.zbl_eV * KCAL_PER_EV],
            ['dE_elec', res.components.elec_eV, res.components.elec_kcal],
            ['dE_disp', res.components.disp_eV, res.components.disp_kcal],
          ] : []),
          ...(res.chargeTransfer ? [['dQ_A_e', res.chargeTransfer.dQ, '']] : []),
        ];
        return `# Fragment A (${info.labelA}, q=${res.chargeA}) vs Fragment B (${info.labelB}, q=${res.chargeB})\n`
          + rows.map(r => r.join(',')).join('\n') + '\n';
      }, () => fragBarGraph?.svg));
    };

    qAInput.oninput = () => {
      const v = qAInput.valueAsNumber;
      if (Number.isInteger(v) && Math.abs(v) <= 10 && Math.abs(totalCharge - v) <= 10) {
        chargeA = v;
        errEl.hidden = true;
        if (lastInteraction) runBtn.textContent = 'Recompute';
        syncLabels();
      }
    };

    runBtn.onclick = async () => {
      const v = qAInput.valueAsNumber;
      if (!Number.isInteger(v) || Math.abs(v) > 10 || Math.abs(totalCharge - v) > 10) {
        errEl.textContent = 'Enter an integer charge so both q(A) and q(B) stay within −10 to +10 e.';
        errEl.hidden = false;
        return;
      }
      chargeA = v;
      const { idxA, idxB } = groupInfo();
      errEl.hidden = true;
      runBtn.disabled = true;
      const oldLabel = runBtn.textContent;
      runBtn.textContent = 'Computing…';
      try {
        const frameIdx = activeIndex;
        const res = await onFragmentInteraction({ frameIdx, idxA, idxB, chargeA, chargeB: totalCharge - chargeA });
        if (data !== result) return;
        computedAtFrame = frameIdx;
        renderResult(res);
        runBtn.textContent = 'Recompute';
      } catch (error) {
        if (data !== result) return;
        errEl.textContent = error.message || 'Could not compute fragment interaction.';
        errEl.hidden = false;
        runBtn.textContent = oldLabel;
      } finally {
        if (data === result) runBtn.disabled = false;
      }
    };

    frameCallbacks.push((idx) => {
      if (lastInteraction && computedAtFrame !== null && computedAtFrame !== idx) {
        runBtn.textContent = `Recompute (step ${result.frame_steps?.[idx] ?? idx})`;
      }
    });

    syncLabels();
    if (lastInteraction) renderResult(lastInteraction);
    parent.append(section);
    return true;
  }

  // Generalized condensed-phase cards for ANY non-water periodic trajectory:
  // selectable partial RDF g_{ab}(r) + exact running CN n_{ab}(r), plus species-resolved MSD & diffusion.
  function generalPeriodicAnalysis(gp) {
    const cards = [];

    // 1. Partial RDF g_{ab}(r) + Running CN n_{ab}(r)
    if (gp.rdf?.pairs?.length) {
      const { r, pairs } = gp.rdf;
      const section = element('section', 'pa-group');
      const head = element('div', 'pa-heading');
      const leftHead = element('div', 'pa-head-right');
      leftHead.append(element('h3', '', 'Partial RDF & CN'));
      const pairSelect = element('select', 'pa-pair-select');
      pairSelect.setAttribute('aria-label', 'Element pair for partial RDF');
      pairs.forEach((p, idx) => pairSelect.append(new Option(p.key, String(idx))));
      leftHead.append(pairSelect);

      const readout = element('output', 'pa-current', '');
      const headRight = element('div', 'pa-head-right');
      let rdfGraph = null;
      let curIdx = 0;
      headRight.append(readout, exportButtons('partial-rdf', () => {
        const p = pairs[curIdx];
        const hasBA = Boolean(p.cn_ba);
        const hdr = hasBA ? `r_A,g_${p.a}_${p.b},n_${p.a}_to_${p.b},n_${p.b}_to_${p.a}` : `r_A,g_${p.a}_${p.b},n_${p.a}_to_${p.b}`;
        return [hdr, ...r.map((rv, i) => hasBA ? `${rv},${p.g[i]},${p.cn_ab[i]},${p.cn_ba[i]}` : `${rv},${p.g[i]},${p.cn_ab[i]}`)].join('\n') + '\n';
      }, () => rdfGraph?.svg));
      head.append(leftHead, headRight);

      const sub = element('p', 'pa-sub', `${gp.atom_count} atoms · ρ = ${gp.density.mean_g_cm3.toFixed(3)} g/cm³ (L = ${gp.box_L_A.toFixed(2)} Å) · ${gp.rdf.frames_analyzed} frames`);
      const legend = element('div', 'pa-legend pa-compact-legend');
      const surface = element('div', 'pa-surface pa-scalar');
      section.append(head, sub, legend, surface);

      const renderPair = (idx) => {
        curIdx = idx;
        if (rdfGraph) {
          rdfGraph.dispose();
          const pos = graphs.indexOf(rdfGraph);
          if (pos >= 0) graphs.splice(pos, 1);
          rdfGraph = null;
        }
        surface.replaceChildren();
        legend.replaceChildren();
        const p = pairs[idx];
        const peakTxt = p.peak_r != null ? `Peak ${p.peak_g.toFixed(2)} @ ${p.peak_r.toFixed(2)} Å` : 'No clear peak';
        const minTxt = p.min_r != null ? `Min ${p.min_r.toFixed(2)} Å` : '';
        const cnTxt = p.cn_first != null ? `CN(${p.a}→${p.b}) = ${p.cn_first.toFixed(2)}` : '';
        const defaultTxt = [peakTxt, minTxt, cnTxt].filter(Boolean).join(' · ');
        readout.textContent = defaultTxt;

        const rMax = Math.min(8.0, Math.ceil(r.at(-1) * 10) / 10);
        const series = [
          { key: 'g', label: `g(${p.key})`, badge: p.peak_r != null ? `${p.peak_g.toFixed(2)} @ ${p.peak_r.toFixed(2)}Å` : undefined, x: r, y: p.g, color: '#c95715', width: 2.0, visible: true },
          { key: 'cn_ab', label: `n(${p.a}→${p.b})`, badge: p.cn_first != null ? `CN ${p.cn_first.toFixed(2)}` : undefined, x: r, y: p.cn_ab, color: '#2879b3', dash: '3 2.5', width: 1.75, axis: 'y2', visible: true },
        ];
        if (p.cn_ba) {
          series.push({
            key: 'cn_ba', label: `n(${p.b}→${p.a})`, badge: p.cn_first_ba != null ? `CN ${p.cn_first_ba.toFixed(2)}` : undefined,
            x: r, y: p.cn_ba, color: '#2e8b67', dash: '3 2.5', width: 1.6, axis: 'y2', visible: false,
          });
        }
        for (const s of series) {
          const btn = legendItem(s.label, {
            color: s.color, mark: s.dash ? 'pa-swatch pa-swatch-dashed' : 'pa-swatch', badge: s.badge, title: 'Toggle ' + s.label,
          }, (visible) => { s.visible = visible; rdfGraph.render(); });
          if (!s.visible) btn.setAttribute('aria-pressed', 'false');
          legend.append(btn);
        }
        const topG = Math.max(2.0, ...p.g);
        const { range: yRange, ticks: yTicks } = niceScale(0, topG * 1.08, { zero: true, divs: 4, minSpan: 1 });
        const topCN = Math.max(2, ...p.cn_ab, ...(p.cn_ba ?? []));
        const y2 = niceScale(0, topCN * 1.05, { zero: true, divs: 4, minSpan: 1 });
        rdfGraph = curveChart(surface, {
          xRange: [0.5, rMax],
          yRange,
          yTicks,
          y2Range: y2.range,
          y2Ticks: y2.ticks,
          y2Color: '#2879b3',
          y2Label: 'n(r)',
          xLabel: 'Pair distance r (Å)',
          yLabel: `g(${p.key})`,
          series,
          hGuides: [{ y: 1.0, label: 'Ideal-gas limit g(r) = 1' }],
          vGuides: p.min_r != null ? [{ x: p.min_r, dash: '2 3', color: '#9aa3b0', label: `1st shell min ${p.min_r.toFixed(2)} Å` }] : [],
          onHover: (rVal, vals) => {
            if (rVal === null) { readout.textContent = defaultTxt; return; }
            const parts = [`r = ${rVal.toFixed(2)} Å`];
            if (vals.g !== undefined) parts.push(`g = ${vals.g.toFixed(2)}`);
            if (vals.cn_ab !== undefined) parts.push(`n(${p.a}→${p.b}) = ${vals.cn_ab.toFixed(2)}`);
            if (vals.cn_ba !== undefined) parts.push(`n(${p.b}→${p.a}) = ${vals.cn_ba.toFixed(2)}`);
            readout.textContent = parts.join(' · ');
          },
        });
        graphs.push(rdfGraph);
      };
      pairSelect.onchange = () => renderPair(+pairSelect.value);
      renderPair(0);
      cards.push(section);
    }

    // 2. Species-Resolved MSD_a(tau) & Diffusion D_a (with caged suppression for alpha < 0.25)
    if (gp.msd?.species?.length) {
      const group = element('section', 'pa-group');
      const head = element('div', 'pa-heading');
      const spList = gp.msd.species;
      const diffusive = spList.filter((s) => !s.caged && Number.isFinite(s.D_1e5_cm2_s));
      const defaultTxt = diffusive.length
        ? diffusive.slice(0, 2).map((s) => `D(${s.element}) = ${s.D_1e5_cm2_s.toFixed(2)}×10⁻⁵`).join(' · ')
        : 'Caged / crystalline (α < 0.25 · D suppressed)';
      const out = element('output', 'pa-current', defaultTxt);
      const headRight = element('div', 'pa-head-right');
      let msdGraph = null;
      headRight.append(out, exportButtons('species-msd', () => {
        const taus = spList[0].tau_ps;
        const hdr = ['tau_ps', ...spList.map((s) => 'msd_' + s.element + '_A2')];
        return [hdr.join(','), ...taus.map((t, i) => [t, ...spList.map((s) => s.msd_A2[i] ?? '')].join(','))].join('\n') + '\n';
      }, () => msdGraph?.svg));
      head.append(element('h3', '', 'Species-resolved MSD(τ)'), headRight);
      const eqNote = gp.msd.equilibration_discarded_ps > 0
        ? `First ${formatTime(gp.msd.equilibration_discarded_ps * 1000)} equilibration discarded · `
        : '';
      group.append(
        head,
        element('p', 'pa-sub', `${eqNote}Unwrapped COM-corrected atomic MSD per element · D suppressed if α < 0.25`),
      );

      const msdSeries = spList.map((sp, idx) => ({
        key: sp.element,
        label: sp.element,
        badge: sp.caged
          ? `caged (α=${sp.alpha != null ? sp.alpha.toFixed(2) : '—'})`
          : `D=${sp.D_1e5_cm2_s.toFixed(2)}×10⁻⁵`,
        x: sp.tau_ps,
        y: sp.msd_A2,
        color: SERIES_PALETTE[idx % SERIES_PALETTE.length],
        width: 2.0,
        visible: true,
      }));
      const legend = element('div', 'pa-legend pa-compact-legend');
      for (const s of msdSeries) {
        legend.append(legendItem(s.label, { color: s.color, badge: s.badge, title: 'Toggle ' + s.label },
          (visible) => { s.visible = visible; msdGraph.render(); }));
      }
      group.append(legend);

      const tauEnd = Math.max(...spList.map((s) => s.tau_ps.at(-1)));
      const maxY = Math.max(0.05, ...spList.flatMap((s) => s.msd_A2));
      const { range: yRange, ticks: yTicks } = niceScale(0, maxY * 1.12, { zero: true, divs: 4, minSpan: 0.02 });
      const firstSp = spList[0];
      const shadeBand = { x0: firstSp.fit_start_ps, x1: firstSp.fit_end_ps, color: '#1f6f8b', opacity: 0.08, visible: true };
      const surface = element('div', 'pa-surface pa-scalar');
      group.append(surface);
      msdGraph = curveChart(surface, {
        xRange: [0, tauEnd],
        yRange,
        yTicks,
        xLabel: 'Lag time τ (ps)',
        yLabel: 'MSD (Å²)',
        shadeX: shadeBand,
        series: msdSeries,
        onHover: (tau, vals) => {
          if (tau === null) { out.textContent = defaultTxt; return; }
          const bits = [`τ = ${tau.toFixed(tauEnd >= 100 ? 0 : 2)} ps`];
          for (const s of msdSeries) if (vals[s.key] !== undefined) bits.push(`${s.key} ${vals[s.key].toFixed(2)} Å²`);
          out.textContent = bits.join(' · ');
        },
      });
      graphs.push(msdGraph);
      cards.push(group);
    }

    if (cards.length === 1) {
      host.append(cards[0]);
    } else if (cards.length > 1) {
      const grid = element('div', 'pa-plots pa-water-top');
      grid.append(...cards);
      host.append(grid);
    }
  }

  // H-Bond Count N_HB(t), Top Persistent H-Bonds (clickable to highlight in 3D),
  // and Water Intermittent H-Bond Lifetime C_HB(tau) / tau_HB.
  function hbondAnalysis(hbonds, isWater) {
    if (!hbonds) return;
    if (isWater && n < 2) return; // Snapshot preview already shows H-bonds/H2O in RDF header
    const cards = [];

    const hasTrace = n >= 2 && hbonds.count?.length === n;
    const hasPersistent = Array.isArray(hbonds.persistent) && hbonds.persistent.length > 0;
    if (hasTrace || hasPersistent) {
      const group = element('section', 'pa-group');
      const head = element('div', 'pa-heading');
      const readout = element('output', 'pa-current', `${hbonds.mean.toFixed(1)} avg`);
      if (hasTrace) readouts.push({ output: readout, values: hbonds.count, unit: 'H-bonds', digits: 0 });
      const headRight = element('div', 'pa-head-right');
      let hbGraph = null;
      headRight.append(readout, exportButtons('hbonds', () => {
        if (hasTrace) {
          const bk = hbonds.by_kind;
          const hdr = bk
            ? [axis.label + (axis.unit ? ' (' + axis.unit + ')' : ''), 'N_HB_total', 'alpha_i4', 'helix310_i3', 'other']
            : [axis.label + (axis.unit ? ' (' + axis.unit + ')' : ''), 'N_HB'];
          return [hdr.join(','), ...axis.x.map((x, i) => bk
            ? [x, hbonds.count[i], bk.i4[i], bk.i3[i], bk.other[i]].join(',')
            : [x, hbonds.count[i]].join(','))].join('\n') + '\n';
        }
        return 'pair,kind,occupancy,mean_r_DA_A\n' + hbonds.persistent.map((p) => `"${String(p.label).replace(/"/g, '""')}",${p.kind},${p.occupancy},${p.mean_r_DA}`).join('\n') + '\n';
      }, hasTrace ? () => hbGraph?.svg : null));
      head.append(element('h3', '', hasTrace ? 'H-bond network · N_HB(t)' : 'H-bond network'), headRight);
      group.append(
        head,
        element('p', 'pa-sub', `Mean ${hbonds.mean.toFixed(1)} ± ${hbonds.std.toFixed(1)} · Range ${hbonds.min}–${hbonds.max} · r_DA ≤ 3.5 Å, ∠(H–D···A) ≤ 30°`),
      );

      if (hasTrace) {
        const series = [{ name: 'Total', values: hbonds.count, color: '#0f8a8c', visible: true }];
        if (hbonds.by_kind) {
          const { i4, i3, other } = hbonds.by_kind;
          if (i4.some((v) => v > 0)) series.push({ name: 'α-helix (i→i+4)', values: i4, color: '#c95715', visible: true });
          if (i3.some((v) => v > 0)) series.push({ name: '3₁₀-helix (i→i+3)', values: i3, color: '#2879b3', visible: true });
          if (other.some((v) => v > 0)) series.push({ name: 'Other', values: other, color: '#686b70', visible: false });
          const legend = element('div', 'pa-legend pa-compact-legend');
          for (const s of series) {
            const btn = legendItem(s.name, { color: s.color, title: 'Toggle ' + s.name },
              (visible) => { s.visible = visible; hbGraph.render(); });
            if (!s.visible) btn.setAttribute('aria-pressed', 'false');
            legend.append(btn);
          }
          group.append(legend);
        }
        const surface = element('div', 'pa-surface pa-scalar');
        group.append(surface);
        const { range, ticks } = niceScale(0, Math.max(2, hbonds.max * 1.1), { zero: true, divs: 4, minSpan: 1 });
        hbGraph = chart(surface, {
          axis, yRange: range, yTicks: ticks, series,
          name: 'H-bond count', onFrame: go, small: true,
        });
        graphs.push(hbGraph);
      }

      if (hasPersistent) {
        const listWrap = element('div', 'pa-hbond-list');
        const listHead = element('div', 'pa-hbond-list-head');
        listHead.append(element('span', '', 'Top persistent H-bonds'), element('span', '', onHighlightHBond ? 'Click to highlight in 3D' : ''));
        const grid = element('div', 'pa-hbond-grid');
        const rowBtns = [];
        const kindColor = (k) => k === 'i→i+4' ? '#c95715' : k === 'i→i+3' ? '#2879b3' : '#0f8a8c';
        for (const p of hbonds.persistent) {
          const key = `${p.donor}-${p.acceptor}`;
          const btn = element('button', 'pa-hbond-row');
          btn.type = 'button';
          btn.setAttribute('aria-pressed', String(activeHBondKey === key));
          btn.title = `${p.label} · ${(p.occupancy * 100).toFixed(1)}% occupancy · ⟨r_DA⟩ = ${p.mean_r_DA.toFixed(2)} Å`;
          const dot = element('i', 'pa-hb-dot');
          dot.style.background = kindColor(p.kind);
          const lbl = element('span', 'pa-hb-label', p.label);
          const bar = element('span', 'pa-hb-bar');
          const fill = element('span');
          fill.style.width = Math.round(p.occupancy * 100) + '%';
          fill.style.background = kindColor(p.kind);
          bar.append(fill);
          const occ = element('span', 'pa-hb-occ', Math.round(p.occupancy * 100) + '%');
          btn.append(dot, lbl);
          if (p.kind === 'i→i+4' || p.kind === 'i→i+3') btn.append(element('span', 'pa-hb-tag', p.kind));
          btn.append(bar, occ);
          btn.onclick = () => {
            const next = activeHBondKey === key ? null : key;
            activeHBondKey = next;
            for (const [k2, b2] of rowBtns) b2.setAttribute('aria-pressed', String(k2 === next));
            onHighlightHBond?.(next ? [p.donor, p.acceptor] : null, next ? p : null);
          };
          rowBtns.push([key, btn]);
          grid.append(btn);
        }
        listWrap.append(listHead, grid);
        group.append(listWrap);
      }
      cards.push(group);
    }

    // Water intermittent H-bond lifetime C_HB(tau)
    if (hbonds.lifetime?.tau_ps?.length >= 4) {
      const lt = hbonds.lifetime;
      const group = element('section', 'pa-group');
      const head = element('div', 'pa-heading');
      const tauTxt = Number.isFinite(lt.tau_hb_ps)
        ? `τ_HB ${lt.extrapolated ? '≈ ' : '= '}${lt.tau_hb_ps.toFixed(2)} ps`
        : 'Decay curve';
      const out = element('output', 'pa-current', tauTxt);
      const headRight = element('div', 'pa-head-right');
      let ltGraph = null;
      headRight.append(out, exportButtons('hbond-lifetime', () => (
        'tau_ps,C_HB\n' + lt.tau_ps.map((t, i) => `${t},${lt.c_hb[i]}`).join('\n') + '\n'
      ), () => ltGraph?.svg));
      head.append(element('h3', '', 'H-bond lifetime · C_HB(τ)'), headRight);
      group.append(
        head,
        subtitle(
          'Intermittent H-bond autocorrelation ⟨h(0)h(τ)⟩ / ⟨h⟩ · ',
          refLink('Luzar & Chandler 1996', 'https://doi.org/10.1038/379055a0', 'Hydrogen-bond kinetics in liquid water, Nature 379, 55 (1996)'),
        ),
      );
      const surface = element('div', 'pa-surface pa-scalar');
      group.append(surface);
      const tauEnd = lt.tau_ps.at(-1);
      ltGraph = curveChart(surface, {
        xRange: [0, tauEnd],
        yRange: [0, 1],
        yTicks: [0, 0.25, 0.5, 0.75, 1.0],
        xLabel: 'Lag time τ (ps)',
        yLabel: 'C_HB(τ)',
        hGuides: [{ y: Math.exp(-1), dash: '4 3', color: '#c95715', label: '1/e = 0.368 relaxation threshold' }],
        vGuides: Number.isFinite(lt.tau_1e_ps) ? [{ x: lt.tau_1e_ps, dash: '3 3', color: '#c95715', label: `τ_1/e = ${lt.tau_1e_ps.toFixed(2)} ps` }] : [],
        series: [{ key: 'c_hb', label: 'C_HB(τ)', x: lt.tau_ps, y: lt.c_hb, color: '#0f8a8c', width: 2.1, area: true, visible: true }],
        onHover: (tau, vals) => {
          if (tau === null) { out.textContent = tauTxt; return; }
          out.textContent = `τ = ${tau.toFixed(2)} ps` + (vals.c_hb !== undefined ? ` · C_HB = ${vals.c_hb.toFixed(3)}` : '');
        },
      });
      graphs.push(ltGraph);
      cards.push(group);
    }

    if (cards.length === 1) {
      host.append(cards[0]);
    } else if (cards.length > 1) {
      const wrap = element('div', 'pa-plots');
      wrap.append(...cards);
      host.append(wrap);
    }
  }

  // Reactive Bond Events card (completely silent when no events occur!)
  function bondEventsCard(be) {
    if (!be?.events?.length) return;
    const group = element('section', 'pa-group pa-bond-events');
    const head = element('div', 'pa-heading');
    const summary = `${be.total_events} event${be.total_events === 1 ? '' : 's'} · ${be.broken_count} broke · ${be.formed_count} formed`;
    const headRight = element('div', 'pa-head-right');
    headRight.append(element('output', 'pa-current', summary), exportButtons('bond-events', () => (
      'frame,time_fs,event,pair,atom_i,atom_j,distance_A\n'
      + be.events.map((ev) => `${ev.frame + 1},${ev.time_fs ?? ''},${ev.type},"${String(ev.label).replace(/"/g, '""')}",${ev.atoms[0] + 1},${ev.atoms[1] + 1},${ev.distance_A}`).join('\n') + '\n'
    ), null));
    head.append(element('h3', '', 'Bond events'), headRight);
    group.append(
      head,
      element('p', 'pa-sub', 'Hysteretic covalent connectivity changes (break > 1.35(rᵢ+rⱼ), form < 1.15(rᵢ+rⱼ), ≥ 2 frames) · click to jump & inspect'),
    );
    const list = element('div', 'pa-bond-list');
    for (const ev of be.events) {
      const wrap = element('div', 'pa-bond-row-wrap');
      const row = element('button', 'pa-bond-row');
      row.type = 'button';
      const tStr = Number.isFinite(ev.time_fs) ? `t = ${formatTime(ev.time_fs)}` : `Frame ${ev.frame + 1}`;
      row.append(
        element('span', 'pa-bond-time', tStr),
        element('span', 'pa-bond-pair', ev.label),
        element('span', 'pa-bond-badge ' + ev.type, ev.type),
        element('span', 'pa-bond-dist', `${ev.distance_A.toFixed(2)} Å`),
      );
      row.onclick = () => {
        go(ev.frame);
        onSelectPair?.(ev.atoms);
      };
      wrap.append(row);
      if (onFindTs && (result?.task === 'md' || result?.analysis?.has_time)) {
        const tsBtn = element('button', 'pa-bond-ts-btn', 'Find Exact TS');
        tsBtn.type = 'button';
        tsBtn.title = `Launch CI-NEB + Dimer TS search bracketing ${ev.label} ${ev.type} at frame ${ev.frame + 1}`;
        tsBtn.onclick = (e) => {
          e.stopPropagation();
          onFindTs(ev);
        };
        wrap.append(tsBtn);
      }
      bondEventRows.push({ row, frame: ev.frame });
      list.append(wrap);
    }
    group.append(list);
    host.append(group);
  }

  // Excess proton & Grotthuss hopping card (silent when no H3O+ or OH- defects appear).
  function protonCard(parent, result) {
    const pr = result?.analysis?.protons;
    if (!pr || !(pr.max_h3o > 0 || pr.max_oh > 0)) return;
    const hasTrace = n >= 2 && pr.n_h3o?.length === n;
    const group = element('section', 'pa-group pa-protons');
    const head = element('div', 'pa-heading');
    const headRight = element('div', 'pa-head-right');
    const formatFrame = (i) => {
      const h3o = pr.n_h3o?.[i] ?? 0, zun = pr.n_zundel?.[i] ?? 0, oh = pr.n_oh?.[i] ?? 0;
      const parts = [];
      if (h3o > 0) parts.push(`${h3o} H₃O⁺${zun > 0 ? ` (${zun} H₅O₂⁺)` : ''}`);
      if (oh > 0) parts.push(`${oh} OH⁻`);
      return parts.length ? parts.join(' · ') : '0 defects';
    };
    const readout = element('output', 'pa-current', formatFrame(Math.min(activeIndex, Math.max(0, (pr.n_h3o?.length ?? 1) - 1))));
    if (hasTrace) readouts.push({ output: readout, format: formatFrame });
    let g = null;
    headRight.append(readout, exportButtons('protons', () => {
      if (hasTrace) {
        return [`${axis.label}${axis.unit ? ' (' + axis.unit + ')' : ''},n_H3O+,n_H5O2+_Zundel,n_OH-`,
          ...axis.x.map((x, i) => [x, pr.n_h3o[i] ?? 0, pr.n_zundel?.[i] ?? 0, pr.n_oh?.[i] ?? 0].join(','))].join('\n') + '\n';
      }
      return 'mean_h3o_2nd_half,zundel_fraction,net_hops,total_hops,unique_oxygens\n'
        + `${pr.mean_h3o_2nd_half ?? 0},${pr.zundel_fraction ?? 0},${pr.net_hops ?? 0},${pr.total_hops ?? 0},${pr.unique_oxygens ?? 0}\n`;
    }, hasTrace ? () => g?.svg : null));
    head.append(element('h3', '', 'Excess proton & Grotthuss hopping'), headRight);

    const stats = element('div', 'pa-proton-stats');
    const addStat = (label, value, title) => {
      const pill = element('div', 'pa-proton-stat');
      if (title) pill.title = title;
      pill.append(element('span', '', label), element('strong', '', String(value)));
      stats.append(pill);
    };
    if (pr.max_h3o > 0) {
      addStat('Mean H₃O⁺', numeric(pr.mean_h3o_2nd_half, 2), 'Mean excess protons over second half of trajectory');
      addStat('Zundel H₅O₂⁺ %', `${Math.round((pr.zundel_fraction ?? 0) * 100)}%`, 'Fraction of excess-proton frames in Zundel H₅O₂⁺ shared-proton geometry (δ < 0.22 Å)');
    }
    addStat('Net hops', pr.net_hops ?? 0, `${pr.total_hops ?? 0} total raw transitions; non-rattling hops with ≥ 2-frame dwell`);
    addStat("Unique O's", pr.unique_oxygens ?? 0, 'Distinct water oxygens visited by proton defects');
    if (pr.max_oh > 0) addStat('Max OH⁻', pr.max_oh, 'Maximum hydroxide proton-hole count');

    group.append(
      head,
      element('p', 'pa-sub', 'Hydronium H₃O⁺ (n_H ≥ 3) & Zundel H₅O₂⁺ (δ < 0.22 Å, r_OO < 2.85 Å) · click chart or hop chip to jump'),
      stats,
    );

    if (hasTrace) {
      const series = [];
      if (pr.max_h3o > 0) {
        series.push(
          { name: 'Excess protons (H₃O⁺)', values: pr.n_h3o, color: '#e11d48', visible: true },
          { name: 'Zundel (H₅O₂⁺)', values: pr.n_zundel ?? pr.n_h3o.map(() => 0), color: '#7c3aed', visible: true },
        );
      }
      if (pr.max_oh > 0 && pr.n_oh?.length === n) {
        series.push({ name: 'Hydroxide (OH⁻)', values: pr.n_oh, color: OH_COLOR, visible: true });
      }
      const legend = element('div', 'pa-legend pa-compact-legend');
      for (const s of series) {
        legend.append(legendItem(s.name, { color: s.color }, (btn) => {
          s.visible = !s.visible;
          btn.setAttribute('aria-pressed', String(s.visible));
          g?.render();
        }));
      }
      group.append(legend);
      const surface = element('div', 'pa-surface pa-scalar');
      group.append(surface);
      const yTop = Math.max(2, pr.max_h3o || 0, pr.max_oh || 0);
      const yStep = yTop <= 6 ? 1 : Math.ceil(yTop / 4);
      const yTicks = [];
      for (let v = 0; v <= yTop; v += yStep) yTicks.push(v);
      if (yTicks.at(-1) < yTop) yTicks.push(yTicks.at(-1) + yStep);
      g = chart(surface, {
        axis, yRange: [0, yTicks.at(-1)], yTicks, series,
        name: 'Excess proton count', onFrame: go, step: true, small: true,
      });
      graphs.push(g);
    }

    if (pr.hop_events?.length) {
      const hopWrap = element('div', 'pa-hop-list');
      const hopHead = element('div', 'pa-hop-head');
      const countText = pr.net_hops > pr.hop_events.length
        ? `Net Grotthuss hops (${pr.hop_events.length} of ${pr.net_hops})`
        : `Net Grotthuss hops (${pr.hop_events.length})`;
      hopHead.append(element('span', '', countText), element('span', '', 'Click to jump & track in 3D'));
      const chips = element('div', 'pa-hop-chips');
      for (const ev of pr.hop_events) {
        const btn = element('button', 'pa-hop-chip');
        btn.type = 'button';
        const col = ev.kind === 'oh' ? OH_COLOR : PROTON_COLORS[(ev.colorIdx ?? 0) % PROTON_COLORS.length];
        const dot = element('span', 'pa-hop-dot');
        dot.style.background = col;
        const tStr = Number.isFinite(ev.time_fs) ? formatTime(ev.time_fs) : `Frame ${ev.frame + 1}`;
        btn.append(
          dot,
          element('span', '', ev.label || `O${ev.fromO + 1} → O${ev.toO + 1}`),
          element('span', 'pa-hop-time', `· ${tStr}`),
        );
        btn.onclick = () => {
          if (onSelectProtonHop) onSelectProtonHop(ev.frame, ev.fromO, ev.toO);
          else go(ev.frame);
        };
        protonHopRows.push({ row: btn, frame: ev.frame });
        chips.append(btn);
      }
      hopWrap.append(hopHead, chips);
      group.append(hopWrap);
    }

    parent.append(group);
  }

  function scalarGraph(grid,{name,values,unit,color,caption,captionRef,digits=3,zero=false,reference,eqEnd}) {
    if(n<2 || values?.length!==n || !values.every(Number.isFinite))return;
    const group=element('section','pa-group'),head=element('div','pa-heading');
    const output=element('output','pa-current');
    readouts.push({output,values,unit,digits});
    const headRight=element('div','pa-head-right');
    let g=null;
    headRight.append(output, exportButtons(slugify(name), () => (
      `${axis.label}${axis.unit ? ' (' + axis.unit + ')' : ''},${name} (${unit})\n`
      + axis.x.map((x, i) => `${x},${values[i]}`).join('\n') + '\n'
    ), () => g?.svg));
    head.append(element('h3','',name),headRight);
    group.append(head,captionRef?subtitle(caption+' · ',refLink(captionRef.label,captionRef.href,captionRef.title)):element('p','pa-sub',caption));
    const surface=element('div','pa-surface pa-scalar');group.append(surface);grid.append(group);
    const min=Math.min(...values,reference??Infinity),max=Math.max(...values,reference??-Infinity);
    const {range,ticks}=niceScale(min,max,{zero,minSpan:unit==='K'||unit==='bar'?1:.001});
    g=chart(surface,{axis,yRange:range,yTicks:ticks,series:[{values,color}],
      name:name+' ('+unit+')',onFrame:go,reference,eqEnd,small:true});
    graphs.push(g);
  }

  function mountCvCard(cv) {
    const finite = cv.values.filter(Number.isFinite);
    if (!finite.length) return null;
    if (!cvHost) {
      cvHost = element('div', 'pa-cv-section');
      host.append(cvHost);
    }
    const existing = [...cvHost.children].find((el) => el.dataset.cvId === cv.id);
    if (existing) {
      existing.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      return existing;
    }
    const group = element('section', 'pa-group pa-cv-card');
    group.dataset.cvId = cv.id;
    const head = element('div', 'pa-heading');
    const kindTitle = cv.kind === 'distance' ? 'Distance' : cv.kind === 'angle' ? 'Angle' : 'Dihedral';
    const title = `${kindTitle} · ${cv.label}`;
    const output = element('output', 'pa-current', numeric(cv.values[activeIndex], cv.kind === 'distance' ? 3 : 1) + ' ' + cv.unit);
    const readoutEntry = { output, values: cv.values, unit: cv.unit, digits: cv.kind === 'distance' ? 3 : 1 };
    readouts.push(readoutEntry);

    const removeBtn = element('button', 'pa-export-btn', '×');
    removeBtn.type = 'button';
    removeBtn.title = 'Remove tracked coordinate';
    removeBtn.setAttribute('aria-label', 'Remove ' + title);

    const headRight = element('div', 'pa-head-right');
    let traceGraph = null, histGraph = null;
    headRight.append(output, exportButtons(slugify('cv-' + cv.label), () => (
      `${axis.label}${axis.unit ? ' (' + axis.unit + ')' : ''},${title} (${cv.unit})\n`
      + axis.x.map((x, i) => `${x},${cv.values[i]}`).join('\n') + '\n'
    ), () => traceGraph?.svg, [removeBtn]));
    head.append(element('h3', '', title), headRight);

    // Summary stats (circular mean/std for dihedrals)
    const minV = Math.min(...finite), maxV = Math.max(...finite);
    let statsText = '';
    if (cv.kind === 'dihedral') {
      let sSin = 0, sCos = 0;
      for (const d of finite) { const r = (d * Math.PI) / 180; sSin += Math.sin(r); sCos += Math.cos(r); }
      const meanDeg = (Math.atan2(sSin / finite.length, sCos / finite.length) * 180) / Math.PI;
      const R = Math.hypot(sSin, sCos) / finite.length;
      const circStd = (Math.sqrt(Math.max(0, -2 * Math.log(Math.max(1e-6, R)))) * 180) / Math.PI;
      statsText = `Circular mean ${meanDeg.toFixed(1)}° ± ${circStd.toFixed(1)}° · Range [${minV.toFixed(1)}°, ${maxV.toFixed(1)}°]`;
    } else {
      const mean = finite.reduce((a, b) => a + b, 0) / finite.length;
      const sd = Math.sqrt(finite.reduce((a, b) => a + (b - mean) ** 2, 0) / finite.length);
      const dig = cv.kind === 'distance' ? 2 : 1;
      statsText = `Mean ${mean.toFixed(dig)} ± ${sd.toFixed(dig)} ${cv.unit} · Range [${minV.toFixed(dig)}, ${maxV.toFixed(dig)} ${cv.unit}]`;
    }
    group.append(head, element('p', 'pa-sub', statsText + ' · Shift-click tracked CV'));

    const body = element('div', 'pa-cv-body');
    const traceHost = element('div', 'pa-surface');
    const histHost = element('div', 'pa-surface');
    body.append(traceHost, histHost);
    group.append(body);
    cvHost.append(group);

    const color = cv.kind === 'distance' ? '#b45309' : cv.kind === 'angle' ? '#2879b3' : '#795d98';
    const { range, ticks } = cv.kind === 'dihedral'
      ? { range: [-180, 180], ticks: [-180, -90, 0, 90, 180] }
      : niceScale(minV, maxV, { zero: false, divs: 4, minSpan: cv.kind === 'distance' ? 0.05 : 2 });

    traceGraph = chart(traceHost, {
      axis, yRange: range, yTicks: ticks, series: [{ values: cv.values, color }],
      name: title, onFrame: go, small: true,
    });
    histGraph = marginalHistogram(histHost, {
      values: cv.values, yRange: range, color,
      height: traceGraph.height, top: traceGraph.top, bottom: traceGraph.bottom,
    });
    traceGraph.move(activeIndex);
    histGraph.move(activeIndex);
    graphs.push(traceGraph, histGraph);

    removeBtn.onclick = () => {
      traceGraph.dispose();
      histGraph.dispose();
      graphs = graphs.filter((g) => g !== traceGraph && g !== histGraph);
      readouts = readouts.filter((r) => r !== readoutEntry);
      trackedCvs = trackedCvs.filter((c) => c.id !== cv.id);
      group.remove();
      if (cvHost && !cvHost.children.length) { cvHost.remove(); cvHost = null; }
    };
    return group;
  }

  function conformerAnalysis(result, structure) {
    const conf = result.conformers;
    if (!conf?.items?.length) return false;
    const isTautomer = conf.mode === 'tautomer';
    const isPoseAudit = conf.mode === 'pose-strain' && Boolean(conf.poseStrain);
    const items = conf.items;
    let currentT = Math.round(conf.temperatureK ?? 298);
    let currentStats = computeBoltzmannStats(items, currentT);
    const hasDipole = items.some((c) => Number.isFinite(c.dipole_mag));
    let xAxisMode = isTautomer ? 'dipole' : 'rmsd';
    let activeTautIdx = 0;

    const section = element('section', 'pa-group pa-conf');
    const head = element('div', 'pa-heading');
    const headRight = element('div', 'pa-head-right');
    const titleText = isTautomer
      ? 'Tautomer / isomer ensemble'
      : isPoseAudit
        ? 'Bioactive pose-strain audit & Boltzmann ensemble'
        : 'Boltzmann conformer ensemble';

    let scatterSvg = null;
    const slug = slugify((structure?.name || 'molecule') + '-' + (isTautomer ? 'tautomers' : 'conformers'));
    const extxyzBtn = element('button', 'pa-export-btn', 'EXTXYZ');
    extxyzBtn.type = 'button';
    extxyzBtn.title = 'Download ranked multi-conformer .extxyz with Boltzmann weights';
    extxyzBtn.onclick = () => triggerDownload(
      slug + '.extxyz',
      formatConformersExtxyz(structure ?? { elements: items[0].elements ?? [], charge: 0 }, conf, currentT),
      'text/plain;charset=utf-8',
    );
    const sdfBtn = element('button', 'pa-export-btn', 'SDF');
    sdfBtn.type = 'button';
    sdfBtn.title = 'Download ranked multi-conformer V2000 .sdf with SO3LR properties';
    sdfBtn.onclick = () => triggerDownload(
      slug + '.sdf',
      formatConformersSdf(structure ?? { elements: items[0].elements ?? [], charge: 0 }, conf, currentT),
      'chemical/x-mdl-sdfile;charset=utf-8',
    );
    headRight.append(
      exportButtons(slug, () => formatConformersCsv(conf, currentStats), () => scatterSvg, [extxyzBtn, sdfBtn]),
    );
    head.append(element('h3', '', titleText), headRight);
    section.append(head);

    const subText = isTautomer
      ? `${items.length} isomers compared (${items[0].formula}, q = ${items[0].charge ?? 0} e) · ${conf.seedMethod}`
      : `${items.length} unique conformers from ${conf.seedsEvaluated ?? items.length} seeds (${conf.seedMethod}) · Kabsch heavy-atom clustering (0.25 Å, 0.1 kcal/mol)`;
    section.append(element('p', 'pa-sub', subText));

    if (isPoseAudit) {
      const ps = conf.poseStrain;
      const banner = element('div', 'pa-strain-banner');
      const left = element('div', 'pa-strain-summary');
      const badge = element('span', 'pa-strain-badge', ps.label);
      badge.style.color = ps.color;
      badge.style.background = ps.bg;
      badge.style.borderColor = ps.border;
      badge.title = ps.detail;
      const headline = element('div', 'pa-strain-headline');
      headline.append(
        badge,
        element('strong', 'pa-strain-val', `ΔE_total = ${signed(ps.deltaE_global_kcal, 2)} kcal/mol`),
        element('span', 'pa-strain-subval', `RMSD = ${ps.rmsd_global_A.toFixed(2)} Å`),
      );
      const dTors = Number.isFinite(ps.deltaE_torsion_kcal)
        ? ps.deltaE_torsion_kcal
        : Math.max(0, ps.deltaE_global_kcal - ps.deltaE_local_kcal);
      const rmsdTors = Number.isFinite(ps.rmsd_local_to_global_A)
        ? ` (${ps.rmsd_local_to_global_A.toFixed(2)} Å)`
        : '';
      const localLine = element('div', 'pa-strain-local');
      localLine.textContent = `Diffusion bond/angle noise ΔE_local = ${signed(ps.deltaE_local_kcal, 2)} kcal/mol (${ps.rmsd_local_A.toFixed(2)} Å, Pose 0 → Local Min)`
        + ` · Conformational torsional strain ΔE_torsion = ${signed(dTors, 2)} kcal/mol${rmsdTors} (Local → Global Min)`
        + (ps.localDistortionWarning && dTors <= 6.0 ? ' · Tip: relax complex to remove diffusion noise' : '');
      left.append(headline, localLine);

      const actions = element('div', 'pa-strain-actions');
      if (onGhostToggle) {
        const ghostLabel = element('label', 'pa-ghost-toggle');
        const ghostChk = document.createElement('input');
        ghostChk.type = 'checkbox';
        ghostChk.checked = true;
        ghostChk.onchange = () => onGhostToggle(ghostChk.checked);
        ghostLabel.append(ghostChk, element('span', '', '3D Ghost Pose 0'));
        actions.append(ghostLabel);
      }
      const btnGlobal = element('button', 'pa-pill', 'Global Min');
      btnGlobal.type = 'button';
      btnGlobal.onclick = () => go(0);
      const btnLocal = element('button', 'pa-pill', 'Local Min');
      btnLocal.type = 'button';
      btnLocal.onclick = () => go(ps.local_min_index ?? 0);
      actions.append(btnGlobal, btnLocal);
      if (conf.pose0FrameIndex != null) {
        const btnPose0 = element('button', 'pa-pill', 'Pose 0');
        btnPose0.type = 'button';
        btnPose0.onclick = () => go(conf.pose0FrameIndex);
        actions.append(btnPose0);
      }
      banner.append(left, actions);
      section.append(banner);
    }

    const controlsRow = element('div', 'pa-conf-controls');
    const tempWrap = element('label', 'pa-temp-slider');
    const tempValOut = element('output', 'pa-temp-val', `${currentT} K`);
    const tempInput = document.createElement('input');
    tempInput.type = 'range';
    tempInput.min = '100';
    tempInput.max = '600';
    tempInput.step = '5';
    tempInput.value = String(Math.max(100, Math.min(600, currentT)));
    tempInput.setAttribute('aria-label', 'Boltzmann temperature in Kelvin');
    tempWrap.append(element('span', '', 'Temperature'), tempInput, tempValOut);
    controlsRow.append(tempWrap);

    if (!isTautomer && hasDipole) {
      const seg = element('div', 'pa-seg');
      const bRmsd = element('button', 'pa-seg-btn', 'vs RMSD');
      const bDip = element('button', 'pa-seg-btn', 'vs Dipole');
      bRmsd.type = bDip.type = 'button';
      const syncAxisBtns = () => {
        bRmsd.setAttribute('aria-pressed', String(xAxisMode === 'rmsd'));
        bDip.setAttribute('aria-pressed', String(xAxisMode === 'dipole'));
      };
      bRmsd.onclick = () => { xAxisMode = 'rmsd'; syncAxisBtns(); renderScatter(); };
      bDip.onclick = () => { xAxisMode = 'dipole'; syncAxisBtns(); renderScatter(); };
      syncAxisBtns();
      seg.append(bRmsd, bDip);
      controlsRow.append(seg);
    }
    section.append(controlsRow);

    const statsStrip = element('div', 'pa-conf-stats');
    const statEls = {
      neff: element('div', 'pa-conf-stat'),
      sconf: element('div', 'pa-conf-stat'),
      dip: element('div', 'pa-conf-stat'),
      imhb: element('div', 'pa-conf-stat'),
      spread: element('div', 'pa-conf-stat'),
    };
    statsStrip.append(statEls.neff, statEls.sconf, statEls.dip, statEls.imhb, statEls.spread);
    section.append(statsStrip);

    const chartHost = element('div', 'pa-surface pa-conf-chart-host');
    section.append(chartHost);

    const tableWrap = element('div', 'pa-conf-table-wrap');
    const table = element('table', 'pa-conf-table');
    const thead = document.createElement('thead');
    const headRow = document.createElement('tr');
    const cols = isTautomer
      ? ['Rank', 'Isomer / SMILES', 'ΔE (kcal/mol)', 'Pop. p(T)', 'μ (D)', 'IMHB', 'ΔE_SR / Elec / Disp']
      : ['Rank', 'Tag', 'ΔE (kcal/mol)', 'Pop. p(T)', isPoseAudit ? 'RMSD₀ / G (Å)' : 'RMSD (Å)', 'μ (D)', 'IMHB', 'ΔE_SR / Elec / Disp'];
    for (const c of cols) {
      const th = document.createElement('th');
      th.textContent = c;
      headRow.append(th);
    }
    thead.append(headRow);
    const tbody = document.createElement('tbody');
    table.append(thead, tbody);
    tableWrap.append(table);
    section.append(tableWrap);

    const rowRecords = [];

    function updateStatsStrip() {
      const s = currentStats;
      const setStat = (el, label, strongText, sub) => {
        el.replaceChildren(
          element('small', '', label),
          element('strong', '', strongText),
          ...(sub ? [element('span', '', sub)] : []),
        );
      };
      setStat(statEls.neff, isTautomer ? 'Isomers · N_eff' : 'Conformers · N_eff', `${items.length} · ${s.n_eff.toFixed(2)}`, `p₁ = ${(s.weights[0] * 100).toFixed(1)}%`);
      setStat(statEls.sconf, 'Entropy S_conf', `${s.S_conf_cal_mol_K.toFixed(2)} cal/mol·K`, `T·S = ${s.TS_conf_kcal_mol.toFixed(2)} kcal/mol`);
      setStat(statEls.dip, 'Boltzmann ⟨μ⟩_T', s.avg_dipole_debye != null ? `${s.avg_dipole_debye.toFixed(2)} D` : '—', s.avg_dipole_debye != null ? 'Charge-neutral dipole' : 'Charged system');
      setStat(statEls.imhb, 'Intramol. ⟨H-bonds⟩', `${s.avg_imhb.toFixed(2)}`, `Max ${Math.max(...items.map((c) => c.imhb_count ?? 0))} IMHB`);
      if (s.component_spread) {
        const sp = s.component_spread;
        setStat(
          statEls.spread,
          'Energy spread (kcal/mol)',
          `SR ${sp.short.span.toFixed(1)} · El ${sp.elec.span.toFixed(1)}`,
          `Disp ${sp.disp.span.toFixed(1)} · ZBL ${sp.zbl.span.toFixed(1)}`,
        );
      } else {
        setStat(statEls.spread, 'Mean ⟨ΔE⟩_T', `${s.avg_energy_kcal.toFixed(2)} kcal/mol`, `T = ${Math.round(s.temperatureK)} K`);
      }
    }

    function renderTable() {
      tbody.replaceChildren();
      rowRecords.length = 0;
      const addRow = (idx, isPose0Row = false) => {
        const tr = document.createElement('tr');
        tr.className = 'pa-conf-row' + (isPose0Row ? ' is-pose0' : '');
        tr.tabIndex = 0;
        const activate = () => {
          if (isTautomer) {
            activeTautIdx = idx;
            onSelectTautomer?.(items[idx], idx);
            syncActiveVisuals();
          } else {
            go(isPose0Row ? conf.pose0FrameIndex : items[idx].frameIndex);
          }
        };
        tr.onclick = activate;
        tr.onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); activate(); } };

        if (isPose0Row) {
          const ps = conf.poseStrain;
          const cells = [
            'Ref',
            'Pose 0 (input)',
            `+${ps.deltaE_global_kcal.toFixed(2)}`,
            '—',
            `${ps.rmsd_global_A.toFixed(2)} Å`,
            ps.pose0_dipole_mag != null ? ps.pose0_dipole_mag.toFixed(2) : '—',
            String(ps.pose0_imhb ?? 0),
            'Reference input',
          ];
          for (const txt of cells) { const td = document.createElement('td'); td.textContent = txt; tr.append(td); }
          rowRecords.push({ tr, frameIdx: conf.pose0FrameIndex, tautIdx: -1 });
          tbody.append(tr);
          return;
        }

        const c = items[idx];
        const wPct = (currentStats.weights[idx] ?? 0) * 100;
        const tag = isTautomer
          ? (c.label || c.smiles || `Isomer ${c.rank}`)
          : (c.rank === 1 ? (c.isLocalMin ? 'Global + Local Min' : 'Global Min') : (c.isLocalMin ? 'Local Min' : `Basin #${c.rank}${c.degeneracy > 1 ? ` (×${c.degeneracy})` : ''}`));
        const rmsdStr = isPoseAudit
          ? `${(c.rmsd_to_ref ?? 0).toFixed(2)} / ${(c.rmsd_to_global ?? 0).toFixed(2)}`
          : `${(c.rmsd_to_global ?? 0).toFixed(2)}`;
        const rc = c.rel_components_kcal;
        const compStr = rc ? `${signed(rc.short, 1)} / ${signed(rc.elec, 1)} / ${signed(rc.disp, 1)}` : '—';

        const tdRank = document.createElement('td'); tdRank.textContent = `#${c.rank}`;
        const tdTag = document.createElement('td'); tdTag.textContent = tag; tdTag.className = 'pa-conf-tag-cell';
        const tdE = document.createElement('td'); tdE.textContent = c.rel_kcal_mol < 0.005 ? '0.00' : `+${c.rel_kcal_mol.toFixed(2)}`;
        const tdPop = document.createElement('td');
        const popWrap = element('span', 'pa-pop-cell');
        const bar = element('span', 'pa-pop-bar');
        const fill = document.createElement('i');
        fill.style.width = `${Math.max(1.5, Math.min(100, wPct)).toFixed(1)}%`;
        bar.append(fill);
        popWrap.append(element('span', '', `${wPct < 0.1 && wPct > 0 ? '<0.1' : wPct.toFixed(1)}%`), bar);
        tdPop.append(popWrap);

        tr.append(tdRank, tdTag, tdE, tdPop);
        if (!isTautomer) {
          const tdRmsd = document.createElement('td'); tdRmsd.textContent = rmsdStr; tr.append(tdRmsd);
        }
        const tdDip = document.createElement('td'); tdDip.textContent = Number.isFinite(c.dipole_mag) ? c.dipole_mag.toFixed(2) : '—';
        const tdHb = document.createElement('td'); tdHb.textContent = String(c.imhb_count ?? 0);
        const tdComp = document.createElement('td'); tdComp.textContent = compStr;
        tr.append(tdDip, tdHb, tdComp);

        rowRecords.push({ tr, frameIdx: c.frameIndex, tautIdx: idx });
        tbody.append(tr);
      };

      for (let i = 0; i < items.length; i++) addRow(i, false);
      if (isPoseAudit && conf.pose0FrameIndex != null) addRow(-1, true);
      syncActiveVisuals();
    }

    function renderScatter() {
      const width = Math.max(300, Math.round(chartHost.clientWidth || 560));
      const height = 216;
      const m = { top: 18, right: 20, bottom: 38, left: 54 };
      const innerW = Math.max(120, width - m.left - m.right);
      const innerH = Math.max(80, height - m.top - m.bottom);

      const svg = vector('svg', {
        class: 'pa-chart pa-conf-scatter',
        viewBox: `0 0 ${width} ${height}`,
        role: 'img',
        'aria-label': isTautomer ? 'Relative energy of tautomers' : 'Conformer relative energy scatter plot',
      });
      scatterSvg = svg;

      const pts = items.map((c, idx) => {
        const xv = isTautomer
          ? idx + 1
          : (xAxisMode === 'dipole' ? (c.dipole_mag ?? 0) : (isPoseAudit ? (c.rmsd_to_ref ?? c.rmsd_to_global ?? 0) : (c.rmsd_to_global ?? 0)));
        return {
          idx,
          frameIdx: c.frameIndex,
          x: xv,
          y: c.rel_kcal_mol,
          weight: currentStats.weights[idx] ?? 0,
          isGlobal: idx === 0,
          isLocal: Boolean(c.isLocalMin),
          label: isTautomer ? c.label : `#${c.rank}`,
        };
      });

      let pose0Pt = null;
      if (isPoseAudit && conf.poseStrain) {
        const ps = conf.poseStrain;
        pose0Pt = {
          frameIdx: conf.pose0FrameIndex,
          x: xAxisMode === 'dipole' ? (ps.pose0_dipole_mag ?? 0) : 0,
          y: Math.max(0, ps.deltaE_global_kcal),
          label: 'Pose 0 (input)',
        };
      }

      const allX = [...pts.map((p) => p.x), ...(pose0Pt ? [pose0Pt.x] : [])];
      const allY = [...pts.map((p) => p.y), ...(pose0Pt ? [pose0Pt.y] : [])];
      const maxYVal = allY.length ? Math.max(...allY) : 2.0;
      const xScale = isTautomer
        ? { range: [0.5, items.length + 0.5], ticks: items.map((_, i) => i + 1) }
        : niceScale(Math.min(0, ...allX), Math.max(0.5, ...allX), { zero: true, divs: 4, minSpan: 0.25 });
      const yScale = niceScale(0, Math.max(2.0, maxYVal * 1.12), { zero: true, divs: 4, minSpan: 1.0 });

      const sx = (v) => m.left + ((v - xScale.range[0]) / Math.max(1e-9, xScale.range[1] - xScale.range[0])) * innerW;
      const sy = (v) => m.top + innerH - ((v - yScale.range[0]) / Math.max(1e-9, yScale.range[1] - yScale.range[0])) * innerH;

      for (const yt of yScale.ticks) {
        const py = sy(yt);
        svg.append(vector('line', { class: 'pa-grid', x1: m.left, y1: py, x2: m.left + innerW, y2: py }));
        svg.append(vector('text', { x: m.left - 8, y: py + 3.5, 'text-anchor': 'end' }, yt.toFixed(yt < 10 ? 1 : 0)));
      }
      if (yScale.range[1] >= 3.2) {
        const py3 = sy(3.0);
        svg.append(vector('line', { class: 'pa-reference', x1: m.left, y1: py3, x2: m.left + innerW, y2: py3 }));
        svg.append(vector('text', { x: m.left + innerW - 3, y: py3 - 4, 'text-anchor': 'end', style: 'fill:#4a738a;font-size:9.5px' }, '3 kcal/mol'));
      }
      for (const xt of xScale.ticks) {
        const px = sx(xt);
        svg.append(vector('line', { class: 'pa-grid', x1: px, y1: m.top, x2: px, y2: m.top + innerH, opacity: '0.45' }));
        const lbl = isTautomer ? `#${xt}` : xt.toFixed(xt < 10 ? 2 : 1).replace(/\.00$/, '');
        svg.append(vector('text', { x: px, y: m.top + innerH + 15, 'text-anchor': 'middle' }, lbl));
      }
      const xTitle = isTautomer
        ? 'Isomer rank'
        : xAxisMode === 'dipole'
          ? 'Dipole moment |μ| (D)'
          : isPoseAudit ? 'Heavy-atom Kabsch RMSD to Pose 0 (Å)' : 'Heavy-atom Kabsch RMSD to Global Min (Å)';
      svg.append(vector('text', { class: 'pa-axis-title', x: m.left + innerW / 2, y: height - 6, 'text-anchor': 'middle' }, xTitle));
      svg.append(vector('text', {
        class: 'pa-axis-title',
        x: 15,
        y: m.top + innerH / 2,
        'text-anchor': 'middle',
        transform: `rotate(-90 15 ${m.top + innerH / 2})`,
      }, 'ΔE (kcal/mol)'));

      for (const p of pts) {
        const cx = sx(p.x), cy = sy(p.y);
        const rad = 4.2 + 7.2 * Math.sqrt(Math.max(0, p.weight));
        const isSel = isTautomer ? p.idx === activeTautIdx : p.frameIdx === activeIndex;
        const fill = p.isGlobal ? '#1f7a53' : p.isLocal ? '#2879b3' : '#795d98';
        const g = vector('g', { class: 'pa-conf-dot', style: 'cursor:pointer' });
        if (isSel) {
          g.append(vector('circle', { cx, cy, r: rad + 3.5, fill: 'none', stroke: '#ae4e18', 'stroke-width': 2.2 }));
        }
        g.append(vector('circle', {
          cx, cy, r: rad,
          fill,
          'fill-opacity': isSel ? '0.92' : '0.72',
          stroke: '#ffffff',
          'stroke-width': 1.4,
        }));
        const tip = `${p.label}: ΔE = +${p.y.toFixed(2)} kcal/mol · p(${currentT} K) = ${(p.weight * 100).toFixed(1)}%`;
        g.append(vector('title', {}, tip));
        g.onclick = () => {
          if (isTautomer) {
            activeTautIdx = p.idx;
            onSelectTautomer?.(items[p.idx], p.idx);
            syncActiveVisuals();
          } else {
            go(p.frameIdx);
          }
        };
        svg.append(g);
      }

      if (pose0Pt) {
        const cx = sx(pose0Pt.x), cy = sy(pose0Pt.y);
        const isSel = activeIndex === pose0Pt.frameIdx;
        const dSize = 7.5;
        const g = vector('g', { style: 'cursor:pointer' });
        const polyPts = `${cx},${cy - dSize} ${cx + dSize},${cy} ${cx},${cy + dSize} ${cx - dSize},${cy}`;
        g.append(vector('polygon', {
          points: polyPts,
          fill: '#c95715',
          stroke: isSel ? '#202226' : '#ffffff',
          'stroke-width': isSel ? 2.2 : 1.5,
        }));
        g.append(vector('text', { x: cx + 10, y: cy + 3.5, style: 'fill:#9a4312;font:600 10px var(--mono)' }, 'Pose 0'));
        g.append(vector('title', {}, `Reference Pose 0: ΔE_global = +${pose0Pt.y.toFixed(2)} kcal/mol (click to inspect)`));
        g.onclick = () => { if (pose0Pt.frameIdx != null) go(pose0Pt.frameIdx); };
        svg.append(g);
      }

      chartHost.replaceChildren(svg);
    }

    function syncActiveVisuals() {
      for (const r of rowRecords) {
        const active = isTautomer ? r.tautIdx === activeTautIdx : r.frameIdx === activeIndex;
        r.tr.classList.toggle('is-active', active);
      }
      renderScatter();
    }

    tempInput.oninput = () => {
      currentT = Number(tempInput.value) || 298;
      tempValOut.textContent = `${currentT} K`;
      currentStats = computeBoltzmannStats(items, currentT);
      updateStatsStrip();
      renderTable();
    };

    updateStatsStrip();
    renderTable();
    const stopObs = observeWidth(chartHost, renderScatter);
    graphs.push({ move: () => syncActiveVisuals(), dispose: stopObs });
    frameCallbacks.push(() => syncActiveVisuals());
    host.append(section);
    return true;
  }

  function addCvTrace(cv) {
    if (!cv || !Array.isArray(cv.values) || cv.values.length !== n || n < 2) return null;
    host.hidden = false;
    if (!trackedCvs.some((c) => c.id === cv.id)) trackedCvs.push(cv);
    const el = mountCvCard(cv);
    el?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    return el;
  }

  function load(result, { preserveCvs = false } = {}) {
    const savedCvs = preserveCvs ? trackedCvs.slice() : [];
    const savedHBond = preserveCvs ? activeHBondKey : null;
    const savedIdx = preserveCvs ? activeIndex : null;
    clear();
    data = result?.analysis ?? {};
    n = result?.frames?.length || 0;
    if (!n) { data = null; return; }
    activeHBondKey = savedHBond;

    const scan = result?.scan;
    if (scan?.values?.length === n && scan?.rel_kcal_mol?.length === n) {
      axis = { x: scan.values, label: scan.axis_label || scan.label, unit: scan.unit, scale: 1 };
      host.hidden = false;
      pesAnalysis(scan);
      if (savedCvs.length) {
        trackedCvs = savedCvs.filter((c) => c.values?.length === n);
        for (const cv of trackedCvs) mountCvCard(cv);
      }
      frame(savedIdx != null ? Math.min(savedIdx, n - 1) : (scan.min_index ?? 0));
      return;
    }

    if (result?.conformers?.items?.length) {
      host.hidden = false;
      conformerAnalysis(result, result._structure ?? null);
      const hasDecompConf = Boolean(result.energy_components && DECOMP_TERMS.every((t) => result.energy_components[t.key]?.length === n && result.energy_components[t.key].every(Number.isFinite)));
      if (hasDecompConf) energyDecompositionCard(host, result);
      frame(savedIdx != null ? Math.min(savedIdx, n - 1) : 0);
      return;
    }

    const candidate = data.peptide;
    const fits = (p) => Object.keys(classes).every((code) => p?.fractions?.[code]?.length === n);
    peptides = (candidate?.residue_count ?? candidate?.residues?.length) >= 3 && fits(candidate)
      ? [candidate]
      : (data.peptides ?? []).filter(fits);
    const water = data.water;
    const gp = data.general_periodic;
    const rmsf = data.rmsf;
    const rama = data.ramachandran;
    const hbonds = data.hbonds;
    const bondEvents = data.bond_events;
    const protons = data.protons;

    const vols = cellVolumes(result);
    const varyingVolumes = !water && !gp?.density?.is_npt && vols?.length === n && Math.max(...vols) - Math.min(...vols) > 1e-4;
    axis = timeAxis(result, n);
    const eqFs = water?.equilibration_duration_fs
      ?? gp?.equilibration_duration_fs
      ?? ((water?.msd?.equilibration_discarded_ps ?? gp?.msd?.equilibration_discarded_ps ?? 0) * 1000);
    const condEqEnd = (water || gp) && axis.unit && eqFs > 0 && result.times_fs?.length === n
      ? (result.times_fs[0] + eqFs) / axis.scale
      : undefined;

    const waterKappaStr = Number.isFinite(water?.density?.kappa_T_inv_GPa)
      ? ` · κ_T = ${water.density.kappa_T_inv_GPa.toFixed(2)} GPa⁻¹ (exp 0.45)`
      : '';
    const gpKappaStr = Number.isFinite(gp?.density?.kappa_T_inv_GPa)
      ? ` · κ_T = ${gp.density.kappa_T_inv_GPa.toFixed(2)} GPa⁻¹`
      : '';

    const plots = [
      ...(water?.density?.is_npt ? [
        {
          name: 'Mass density ρ', values: water.density.series_g_cm3, unit: 'g/cm³', color: '#32769a', digits: 4,
          caption: `g/cm³ · Mean ${water.density.mean_g_cm3.toFixed(3)} ± ${water.density.std_g_cm3.toFixed(3)} g/cm³ (${water.density.deviation_pct >= 0 ? '+' : ''}${water.density.deviation_pct.toFixed(1)}%)${waterKappaStr} · Target ${water.density.exp_g_cm3.toFixed(3)} g/cm³${Number.isFinite(water.density.exp_T_K) ? ` (${Math.round(water.density.exp_T_K)} K)` : ''}`,
          captionRef: { label: 'Wagner & Pruß 2002', href: 'https://doi.org/10.1063/1.1461829', title: 'The IAPWS Formulation 1995 for the Thermodynamic Properties of Ordinary Water Substance, J. Phys. Chem. Ref. Data 31, 387 (2002)' },
          reference: water.density.exp_g_cm3, eqEnd: condEqEnd,
        },
      ] : []),
      ...(!water && gp?.density?.is_npt ? [
        {
          name: 'Mass density ρ', values: gp.density.series_g_cm3, unit: 'g/cm³', color: '#32769a', digits: 4,
          caption: `g/cm³ · Mean ${gp.density.mean_g_cm3.toFixed(3)} ± ${gp.density.std_g_cm3.toFixed(3)} g/cm³${gpKappaStr}`,
          eqEnd: condEqEnd,
        },
      ] : []),
      {
        name: 'Pressure', values: result.pressures_bar, unit: 'bar', color: '#b45309', digits: 1,
        reference: Number.isFinite(result.md?.pressure_bar) ? result.md.pressure_bar : undefined,
        caption: 'bar · Instantaneous virial pressure' + (Number.isFinite(result.md?.pressure_bar) ? ' · Target ' + result.md.pressure_bar + ' bar' : ''), eqEnd: condEqEnd,
      },
      {
        name: 'Heavy-atom RMSD', values: !result.cells && !result.cell && data.heavy_atom_count ? data.rmsd : null, unit: 'Å', color: '#516da1',
        caption: 'Å · Aligned to frame 1 · ' + data.heavy_atom_count + ' heavy atoms', zero: true,
      },
      {
        name: 'Diffusive displacement', values: !water && !gp?.msd ? data.displacement : null, unit: 'Å', color: '#3c7a89',
        caption: 'Å · Root-mean-square unwrapped displacement from frame 1 · ' + data.heavy_atom_count + ' heavy atoms', zero: true,
      },
      { name: 'Unit cell volume', values: varyingVolumes ? vols : null, unit: 'Å³', color: '#32769a', caption: 'Å³ · Volume of the periodic cell' },
      { name: 'Potential energy', values: result.energies, unit: 'eV', color: '#795d98', caption: 'eV · Potential energy of the structure', eqEnd: condEqEnd },
      { name: 'Kinetic energy', values: result.kinetic_energies, unit: 'eV', color: classes.H.color, caption: 'eV · Sum over all atoms', eqEnd: condEqEnd },
      {
        name: 'Temperature', values: result.temperatures, unit: 'K', color: classes.G.color, digits: 1, reference: Number.isFinite(result.md?.temperature) ? result.md.temperature : undefined,
        caption: 'K · Instantaneous kinetic temperature' + (Number.isFinite(result.md?.temperature) ? ' · Target ' + result.md.temperature + ' K' : ''), eqEnd: condEqEnd,
      },
    ];
    const hasScalars = n >= 2 && plots.some((p) => p.values?.length === n && p.values.every(Number.isFinite));
    const hasDecomp = Boolean(result.energy_components && DECOMP_TERMS.every((t) => result.energy_components[t.key]?.length === n && result.energy_components[t.key].every(Number.isFinite)));
    const hasFragments = Boolean(result.fragments?.components?.length >= 2 && onFragmentInteraction);
    const hasAtlas = Boolean(rmsf?.chains?.length || rama?.chains?.length);
    const hasHB = Boolean(hbonds && (!water || n >= 2));
    const hasBE = Boolean(bondEvents?.events?.length);
    const hasProtons = Boolean(protons && (protons.max_h3o > 0 || protons.max_oh > 0));
    if (!peptides.length && !hasAtlas && !water && !gp && !hasDecomp && !hasFragments && !hasHB && !hasBE && !hasProtons && !hasScalars && !savedCvs.length) {
      data = null;
      return;
    }

    host.hidden = false;
    if (hasProtons) protonCard(host, result);
    if (hasBE) bondEventsCard(bondEvents);
    for (const peptide of peptides) populations(result, peptide);
    if (hasAtlas) peptideAtlasRow(rmsf, rama);
    if (water) waterAnalysis(result, water);
    if (gp) generalPeriodicAnalysis(gp);
    if (hasDecomp || hasFragments) {
      const physicsParent = (hasDecomp && hasFragments) ? element('div', 'pa-plots pa-physics-top') : host;
      if (physicsParent !== host) host.append(physicsParent);
      if (hasDecomp) energyDecompositionCard(physicsParent, result);
      if (hasFragments) fragmentInteractionCard(physicsParent, result);
    }
    if (hasHB) hbondAnalysis(hbonds, Boolean(water));
    if (hasScalars) {
      if (water || gp) host.append(element('div', 'pa-section-label', 'Trajectory time series · click or drag to scrub frames'));
      const grid = element('div', 'pa-plots');
      host.append(grid);
      for (const plot of plots) scalarGraph(grid, plot);
    }
    if (savedCvs.length) {
      trackedCvs = savedCvs.filter((c) => c.values?.length === n);
      for (const cv of trackedCvs) mountCvCard(cv);
    }
    frame(savedIdx != null ? Math.min(savedIdx, n - 1) : n - 1);
  }

  return { load, frame, clear, addCvTrace };
}
