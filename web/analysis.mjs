import {secondaryClasses as classes} from './secondary.mjs';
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
function numeric(value,digits=3) {return Number(value.toFixed(digits)).toString();}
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

function exportButtons(slug, getCsv, getSvg) {
  const wrap = element('span', 'pa-actions');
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
    index=i;
    if(!marker)return;
    const x=px(xs[i]);marker.setAttribute('x1',x);marker.setAttribute('x2',x);
    for(const [point,line] of points){
      const y=line.values[i];
      point.setAttribute('visibility',Number.isFinite(y)?'visible':'hidden');
      if(Number.isFinite(y)){point.setAttribute('cx',x);point.setAttribute('cy',py(y));}
    }
    svg.setAttribute('aria-valuenow',i+1);
    svg.setAttribute('aria-valuetext',axis.label+' '+numeric(xs[i])+' '+axis.unit);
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
    const fallbackTicks = width < 330 ? [lo, (lo + hi) / 2, hi] : [lo, lo + (hi - lo) * 0.25, (lo + hi) / 2, lo + (hi - lo) * 0.75, hi];
    let ticks;
    if (axis.unit && hi > lo) {
      const divs = width < 330 ? 2 : 4;
      const nice = niceScale(lo, hi, { divs, minSpan: 1e-6 }).ticks.filter((v) => v >= lo - 1e-9 && v <= hi + 1e-9);
      ticks = nice.length >= 2 ? nice : fallbackTicks;
      if (px(ticks[0]) - start > 34) ticks = [lo, ...ticks];
      if (end - px(ticks.at(-1)) > 34) ticks = [...ticks, hi];
    } else {
      ticks = axis.unit ? fallbackTicks : [...new Set(fallbackTicks.map(Math.round))];
    }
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
  return {move,render,svg,dispose};
}

// A curve against a quantity other than time, read by hovering or keyboard arrows; with guides and a shaded fit window.
function curveChart(host, {
  xRange, xTicks, yRange, yTicks, xLabel, yLabel = '', shadeX = null, series, hGuides = [], vGuides = [], onHover,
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
  const height = 204, top = 12, bottom = height - 38;
  const fmtY = (t) => Number(t.toPrecision(6)).toString();
  const start = Math.max(32, Math.max(...yTicks.map((t) => fmtY(t).length)) * 7.3 + 11);
  const px = (v) => start + ((v - lo) / (hi - lo || 1)) * (end - start);
  const py = (v) => bottom - ((v - yRange[0]) / (yRange[1] - yRange[0] || 1)) * (bottom - top);

  function render() {
    width = Math.max(160, Math.floor(host.clientWidth));
    end = width - 12;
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
    for (const g of hGuides) {
      if (g.y < yRange[0] || g.y > yRange[1]) continue;
      const line = vector('line', {
        x1: start, y1: py(g.y), x2: end, y2: py(g.y),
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
    svg.append(vector('text', {
      x: (start + end) / 2, y: height - 2, 'text-anchor': 'middle', class: 'pa-axis-title',
    }, yLabel ? `${xLabel} · ${yLabel}` : xLabel));

    const plotLayer = vector('g', { 'clip-path': `url(#${clipId})` });
    svg.append(plotLayer);

    for (const s of series.filter((item) => item.visible !== false)) {
      let d = '', open = false;
      for (let i = 0; i < s.x.length; i++) {
        const xv = s.x[i], yv = s.y[i];
        if (!Number.isFinite(xv) || !Number.isFinite(yv)) { open = false; continue; }
        d += `${open ? 'L' : 'M'}${numeric(px(xv), 2)},${numeric(py(yv), 2)}`;
        open = true;
      }
      if (!d) continue;
      const attrs = {
        d, stroke: s.color, fill: 'none', 'stroke-width': s.width ?? 1.85,
        'stroke-linejoin': 'round', 'stroke-linecap': 'round', 'vector-effect': 'non-scaling-stroke',
      };
      if (s.dash) attrs['stroke-dasharray'] = s.dash;
      plotLayer.append(vector('path', attrs));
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
      if (Number.isFinite(yVal) && yVal >= yRange[0] && yVal <= yRange[1]) {
        dot.setAttribute('cx', cx);
        dot.setAttribute('cy', py(yVal));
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

export function createAnalysis(host,{onFrame,onFragmentInteraction}={}) {
  host.hidden=true;
  let graphs=[],data,peptides=[],axis,n,activeIndex=0;
  let readouts=[],frameCallbacks=[];

  function clear() {
    graphs.forEach(graph=>graph.dispose());
    graphs=[];readouts=[];frameCallbacks=[];data=null;peptides=[];activeIndex=0;
    host.replaceChildren();host.hidden=true;
  }
  function go(i) {
    if(!data || !Number.isInteger(i) || i<0 || i>=n)return;
    frame(i);onFrame?.(i);
  }
  function frame(i) {
    if(!data || !Number.isInteger(i)||i<0||i>=n)return;
    activeIndex=i;
    for(const {output,values,unit,digits} of readouts)output.textContent=numeric(values[i],digits)+' '+unit;
    for(const fn of frameCallbacks)fn(i);
    for(const graph of graphs)graph.move(i);
  }
  function populations(result,peptide) {
    const section=element('div','pa-group pa-population');
    const head=element('div','pa-heading');
    const title=peptide.label??(n>1?'Secondary structure over time':'Secondary structure');
    head.append(element('h3','',title));
    section.append(head);host.append(section);
    if(n>1){
      const span=result.recording?.production_duration_fs??(result.times_fs?.at(-1)-result.times_fs?.[0]);
      const period=Number.isFinite(span) && span>0?formatTime(span):'the trajectory';
      section.append(element('p','pa-sub',(peptide.label?'Secondary structure over time · ':'')+'Percentages averaged across '+period));
    }
    const fractionSeries=[];
    let populationGraph;
    const legend=element('div','pa-legend');section.append(legend);
    for(const [code,type] of Object.entries(classes)){
      const values=peptide.fractions[code];
      if(!['H','G','T','C'].includes(code)&&!values.some(v=>v>0))continue;
      const series={code,name:type.name,values,color:type.color,visible:true};fractionSeries.push(series);
      const percent=values.reduce((sum,value)=>sum+value,0)/values.length*100;
      const badge=percent>0 && percent<0.05?'<0.1%':numeric(percent,1)+'%';
      legend.append(legendItem(type.name,{color:type.color,badge,title:'Toggle '+type.name},
        n>1&&(visible=>{series.visible=visible;populationGraph.render();})));
    }
    if(n>1){
      section.append(element('div','pa-axis-caption','Fraction of residues'));
      const surface=element('div','pa-surface');section.append(surface);
      populationGraph=chart(surface,{axis,yRange:[0,1],yTicks:[0,.25,.5,.75,1],series:fractionSeries,
        name:'Secondary structure population',onFrame:go,step:true});
      graphs.push(populationGraph);
      head.append(exportButtons(slugify(title), () => {
        const hdr = [axis.label + (axis.unit ? ' (' + axis.unit + ')' : ''), ...fractionSeries.map(s => s.code + '_' + s.name)];
        return [hdr.join(','), ...axis.x.map((x, i) => [x, ...fractionSeries.map(s => s.values[i])].join(','))].join('\n') + '\n';
      }, () => populationGraph?.svg));
      if(fractionSeries.every(s=>s.values.every(value=>value===s.values[0]))){
        section.append(element('p','pa-note','The populations stay constant across all '+n+' saved frames.'));
      }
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

    // 1. Half-Width Intermolecular Partial RDF Card (1.2–5.0 Å): g_OO, g_OH, g_HH + Skinner 2013 X-ray g_OO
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
      headRight.append(readout, exportButtons('water-rdf', () => (
        'r_A,g_OO,g_OH,g_HH\n' + rdf.r.map((rv, i) => `${rv},${rdf.g_OO[i]},${rdf.g_OH[i]},${rdf.g_HH[i]}`).join('\n') + '\n'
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
      const rSub = [], gOOSub = [], gOHSub = [], gHHSub = [];
      for (let i = 0; i < rdf.r.length; i++) {
        if (rdf.r[i] <= rMax + 1e-6) {
          rSub.push(rdf.r[i]);
          gOOSub.push(rdf.g_OO[i]);
          gOHSub.push(rdf.g_OH[i]);
          gHHSub.push(rdf.g_HH[i]);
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
      const cleanXTicks = [];
      for (let x = 1.5; x <= rMax + 1e-6; x += 0.5) cleanXTicks.push(Number(x.toFixed(1)));

      const surface = element('div', 'pa-surface pa-scalar');
      section.append(surface);
      rdfGraph = curveChart(surface, {
        xRange: [1.2, rMax],
        xTicks: cleanXTicks,
        yRange,
        yTicks,
        xLabel: 'Pair distance r (Å)',
        yLabel: 'g(r)',
        series: rdfSeries,
        hGuides: [{ y: 1.0, label: 'Bulk ideal-gas limit g(r) = 1' }],
        vGuides: [{ x: rdf.oo_min_r, dash: '2 3', color: '#9aa3b0', label: `1st O–O shell cutoff ${rdf.oo_min_r.toFixed(2)} Å` }],
        onHover: (rVal, vals) => {
          if (rVal === null) { readout.textContent = defaultReadout; return; }
          const parts = [`r = ${rVal.toFixed(2)} Å`];
          if (vals.g_OO !== undefined) parts.push(`O–O ${vals.g_OO.toFixed(2)}`);
          if (vals.exp_OO !== undefined) parts.push(`Exp ${vals.exp_OO.toFixed(2)}`);
          if (vals.g_OH !== undefined) parts.push(`O–H ${vals.g_OH.toFixed(2)}`);
          if (vals.g_HH !== undefined) parts.push(`H–H ${vals.g_HH.toFixed(2)}`);
          readout.textContent = parts.join(' · ');
        },
      });
      graphs.push(rdfGraph);
      topCards.push(section);
    }

    // 2. Half-Width Single-Panel Self-Diffusion Card (Linear Einstein Fit + Linearity R² / α & Equilibration Discard)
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
        const barSurface = element('div', 'pa-surface pa-scalar');
        outputWrap.append(barSurface);
        fragBarGraph = signedBarsChart(barSurface, () => [
          {
            label: 'ΔE_SR+ZBL', shortLabel: 'SR+ZBL', color: '#6d598a', value: c.sr_zbl_kcal,
            text: `${signed(c.sr_zbl_kcal, 2)} kcal/mol`,
            title: `ΔE_SR+ZBL = ${signed(c.sr_zbl_kcal, 3)} kcal/mol (${signed(c.sr_zbl_eV, 5)} eV; short = ${signed(c.short_eV, 5)} eV, ZBL = ${signed(c.zbl_eV, 5)} eV)`,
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
        ], { unit: 'kcal/mol', digits: 2, splitFirst: false, labelWidth: 86, valWidth: 120 });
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

  function load(result) {
    clear();data=result?.analysis??{};n=result?.frames?.length||0;
    if(!n){data=null;return;}
    const candidate=data.peptide;
    const fits=p=>Object.keys(classes).every(code=>p?.fractions?.[code]?.length===n);
    peptides=(candidate?.residue_count??candidate?.residues?.length)>=3 && fits(candidate)?[candidate]:(data.peptides??[]).filter(fits);
    const water=data.water;
    const vols=cellVolumes(result);
    const varyingVolumes=!water && vols?.length===n && Math.max(...vols)-Math.min(...vols)>1e-4;
    axis=timeAxis(result,n);
    const eqFs = water?.equilibration_duration_fs ?? ((water?.msd?.equilibration_discarded_ps ?? 0) * 1000);
    const waterEqEnd = water && axis.unit && eqFs > 0 && result.times_fs?.length === n
      ? (result.times_fs[0] + eqFs) / axis.scale
      : undefined;
    const plots=[
      ...(water?.density?.is_npt ? [
        {name:'Mass density ρ',values:water.density.series_g_cm3,unit:'g/cm³',color:'#32769a',digits:4,
         caption:`g/cm³ · Mean ${water.density.mean_g_cm3.toFixed(3)} ± ${water.density.std_g_cm3.toFixed(3)} g/cm³ (${water.density.deviation_pct>=0?'+':''}${water.density.deviation_pct.toFixed(1)}%) · Target ${water.density.exp_g_cm3.toFixed(3)} g/cm³${Number.isFinite(water.density.exp_T_K)?` (${Math.round(water.density.exp_T_K)} K)`:''}`,
         captionRef:{label:'Wagner & Pruß 2002',href:'https://doi.org/10.1063/1.1461829',title:'The IAPWS Formulation 1995 for the Thermodynamic Properties of Ordinary Water Substance, J. Phys. Chem. Ref. Data 31, 387 (2002)'},
         reference:water.density.exp_g_cm3,eqEnd:waterEqEnd},
      ] : []),
      {name:'Pressure',values:result.pressures_bar,unit:'bar',color:'#b45309',digits:1,
       reference:Number.isFinite(result.md?.pressure_bar)?result.md.pressure_bar:undefined,
       caption:'bar · Instantaneous virial pressure'+(Number.isFinite(result.md?.pressure_bar)?' · Target '+result.md.pressure_bar+' bar':''),eqEnd:waterEqEnd},
      {name:'Heavy-atom RMSD',values:!result.cells && !result.cell && data.heavy_atom_count?data.rmsd:null,unit:'Å',color:'#516da1',
       caption:'Å · Aligned to frame 1 · '+data.heavy_atom_count+' heavy atoms',zero:true},
      {name:'Diffusive displacement',values:!water?data.displacement:null,unit:'Å',color:'#3c7a89',
       caption:'Å · Root-mean-square unwrapped displacement from frame 1 · '+data.heavy_atom_count+' heavy atoms',zero:true},
      {name:'Unit cell volume',values:varyingVolumes?vols:null,unit:'Å³',color:'#32769a',caption:'Å³ · Volume of the periodic cell'},
      {name:'Potential energy',values:result.energies,unit:'eV',color:'#795d98',caption:'eV · Potential energy of the structure',eqEnd:waterEqEnd},
      {name:'Kinetic energy',values:result.kinetic_energies,unit:'eV',color:classes.H.color,caption:'eV · Sum over all atoms',eqEnd:waterEqEnd},
      {name:'Temperature',values:result.temperatures,unit:'K',color:classes.G.color,digits:1,reference:Number.isFinite(result.md?.temperature)?result.md.temperature:undefined,
       caption:'K · Instantaneous kinetic temperature'+(Number.isFinite(result.md?.temperature)?' · Target '+result.md.temperature+' K':''),eqEnd:waterEqEnd},
    ];
    const hasScalars = n >= 2 && plots.some(p=>p.values?.length===n && p.values.every(Number.isFinite));
    const hasDecomp = Boolean(result.energy_components && DECOMP_TERMS.every(t => result.energy_components[t.key]?.length === n && result.energy_components[t.key].every(Number.isFinite)));
    const hasFragments = Boolean(result.fragments?.components?.length >= 2 && onFragmentInteraction);
    if(!peptides.length && !water && !hasScalars && !hasDecomp && !hasFragments){data=null;return;}
    host.hidden=false;
    for(const peptide of peptides)populations(result,peptide);
    if(water)waterAnalysis(result,water);
    if(hasDecomp || hasFragments){
      const physicsParent = (hasDecomp && hasFragments) ? element('div', 'pa-plots pa-physics-top') : host;
      if (physicsParent !== host) host.append(physicsParent);
      if (hasDecomp) energyDecompositionCard(physicsParent, result);
      if (hasFragments) fragmentInteractionCard(physicsParent, result);
    }
    if(hasScalars){
      if(water)host.append(element('div','pa-section-label','Trajectory time series · click or drag to scrub frames'));
      const grid=element('div','pa-plots');host.append(grid);
      for(const plot of plots)scalarGraph(grid,plot);
    }
    frame(n-1);
  }
  return {load,frame,clear};
}
