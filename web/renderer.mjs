import {cellGeometry,lattice} from './cell.mjs';
import {findBackbone,assignSecondary,loadDssp,cartoonClass,cartoonColor} from './secondary.mjs';

// A browser-local molecular viewport. Coordinates and display connectivity use Å.
const palette = {
  H: '#f1f1ee', C: '#a3aab5', N: '#718deb', O: '#ed726b', F: '#7fd7b3',
  S: '#e5be52', P: '#eb9859', Cl: '#87bd74', Br: '#b47d64', I: '#a282ca',
  Si: '#d3b496', B: '#ddacaa', Fe: '#c08156', Cu: '#b88966', Zn: '#a7bfc6',
  Na: '#af9acb', Mg: '#a5c57e', K: '#a999c7', Ca: '#afd789'
};
export function tint(symbol) {
  return palette[symbol] ?? '#9db6c2';
}

const symbols = 'H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At'.split(' ');
const radii = [0.31,0.28,1.28,0.96,0.84,0.76,0.71,0.66,0.57,0.58,1.66,1.41,1.21,1.11,1.07,1.05,1.02,1.06,2.03,1.76,1.70,1.60,1.53,1.39,1.39,1.32,1.26,1.24,1.32,1.22,1.22,1.20,1.19,1.20,1.20,1.16,2.20,1.95,1.90,1.75,1.64,1.54,1.47,1.46,1.42,1.39,1.45,1.44,1.42,1.39,1.39,1.38,1.39,1.40,2.44,2.15,2.07,2.04,2.03,2.01,1.99,1.98,1.98,1.96,1.94,1.92,1.92,1.89,1.90,1.87,1.87,1.75,1.70,1.62,1.51,1.44,1.41,1.36,1.36,1.32,1.45,1.46,1.48,1.40,1.50];
const covalent = new Map(symbols.map((s,i) => [s,radii[i]]));
const vdw = {H:1.20,C:1.70,N:1.55,O:1.52,F:1.47,P:1.80,S:1.80,Cl:1.75,Br:1.85,I:1.98};
const bondRadius = s => covalent.get(s) ?? 0.88;
const radius = (s, mode) => mode === 'space' ? (vdw[s] ?? 1 + bondRadius(s)*0.8)
  : mode === 'wire' ? 0.17 : mode === 'sticks' ? 0.2 : s === 'H' ? 0.26 : 0.35 + 0.11*bondRadius(s);
// half the width of a bond, Å
const rodWidth = {ball: 0.096, wire: 0.112, sticks: 0.2, cartoon: 0.096};

const scale = (v, a) => v.map(n => n*a);
const minus = (a,b) => a.map((v,i) => v-b[i]);
const plus = (a,b) => a.map((v,i) => v+b[i]);
const inner = (a,b) => a.reduce((sum,n,i) => sum+n*b[i], 0);
const unit = v => scale(v, 1/(Math.hypot(...v) || 1));
const cross = ([a,b,c],[x,y,z]) => [b*z-c*y,c*x-a*z,a*y-b*x];
const identity = [1,0,0,0];

function quaternion(axis, radians) {
  return [Math.cos(radians/2), ...scale(unit(axis), Math.sin(radians/2))];
}
function compose([w,x,y,z],[s,i,j,k]) {
  return unit([w*s-x*i-y*j-z*k, w*i+x*s+y*k-z*j,
    w*j-x*k+y*s+z*i, w*k+x*j-y*i+z*s]);
}
function turn([w,x,y,z], [a,b,c]) {
  const u=2*(y*c-z*b), v=2*(z*a-x*c), t=2*(x*b-y*a);
  return [a+w*u+y*t-z*v,b+w*v+z*u-x*t,c+w*t+x*v-y*u];
}

// Use the heavy-atom span and the widest perpendicular dimension to place
// long molecules diagonally across the viewport, keeping ring faces visible.
function molecularFrame(elements, coords) {
  let anchors = coords.filter((_, i) => elements[i] !== 'H');
  if (anchors.length < 2) anchors = coords;
  if (anchors.length < 2) return [[1,0,0],[0,1,0],[0,0,1]];
  const farthest = from => anchors.reduce((best, p) =>
    inner(minus(p,from),minus(p,from)) > inner(minus(best,from),minus(best,from)) ? p : best);
  const first = farthest(anchors[0]);
  const horizontal = unit(minus(farthest(first),first));
  let vertical = [0,0,0], width = 0;
  for (const atom of anchors) {
    const v = minus(atom,first);
    const side = minus(v, scale(horizontal,inner(v,horizontal)));
    const d = inner(side,side);
    if (d > width) { vertical = side; width = d; }
  }
  if (width < 1e-12) vertical = cross(Math.abs(horizontal[1]) < 0.9 ? [0,1,0] : [0,0,1], horizontal);
  vertical = unit(vertical);
  return [horizontal,vertical,cross(horizontal,vertical)];
}

// Bonded pairs [i, j] (j < i) by an integer-keyed grid of cells as wide as the longest possible
// bond: allocation-free spatial hashing keeps per-frame redraws smooth.
export function neighbors(elements, coords) {
  const links = [], n = coords.length;
  if (n < 2) return links;
  const rad = new Float64Array(n);
  let maxR = 0;
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i < n; i++) {
    const r = bondRadius(elements[i]);
    rad[i] = r;
    if (r > maxR) maxR = r;
    const p = coords[i];
    if (p[0] < x0) x0 = p[0]; if (p[0] > x1) x1 = p[0];
    if (p[1] < y0) y0 = p[1]; if (p[1] > y1) y1 = p[1];
    if (p[2] < z0) z0 = p[2]; if (p[2] > z1) z1 = p[2];
  }
  const inv = 1 / (2.38 * maxR || 1);
  const nx = Math.floor((x1 - x0) * inv) + 1, ny = Math.floor((y1 - y0) * inv) + 1, nz = Math.floor((z1 - z0) * inv) + 1;
  const nc = nx * ny * nz, sparse = nc > 8 * n + 4096;
  const first = sparse ? new Map() : new Int32Array(nc).fill(-1), next = new Int32Array(n);
  const cx = new Int32Array(n), cy = new Int32Array(n), cz = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const p = coords[i];
    const a = Math.floor((p[0] - x0) * inv), b = Math.floor((p[1] - y0) * inv), c = Math.floor((p[2] - z0) * inv);
    cx[i] = a; cy[i] = b; cz[i] = c;
    const id = (a * ny + b) * nz + c;
    if (sparse) { next[i] = first.get(id) ?? -1; first.set(id, i); }
    else { next[i] = first[id]; first[id] = i; }
  }
  for (let i = 0; i < n; i++) {
    const a = cx[i], b = cy[i], c = cz[i], p = coords[i], ri = rad[i];
    const xl = a > 0 ? a - 1 : 0, xh = a + 1 < nx ? a + 1 : nx - 1;
    const yl = b > 0 ? b - 1 : 0, yh = b + 1 < ny ? b + 1 : ny - 1;
    const zl = c > 0 ? c - 1 : 0, zh = c + 1 < nz ? c + 1 : nz - 1;
    for (let x = xl; x <= xh; x++) for (let y = yl; y <= yh; y++) for (let z = zl; z <= zh; z++) {
      const id = (x * ny + y) * nz + z;
      for (let j = sparse ? (first.get(id) ?? -1) : first[id]; j >= 0; j = next[j]) {
        if (j >= i) continue;
        const cutoff = 1.19 * (ri + rad[j]);
        const q = coords[j], dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > 0.0625 && d2 <= cutoff * cutoff) links.push([i, j]);
      }
    }
  }
  return links;
}

// The key light, from the upper left in front, in screen axes (y down) for the sprites and in
// camera axes (y up) for the cartoon.
const diffuse = [-0.46,-0.61,0.645];
const softbox = unit([diffuse[0],diffuse[1],diffuse[2]+1]);
const keyLight = unit([diffuse[0],-diffuse[1],diffuse[2]]);
const highlight = unit([keyLight[0],keyLight[1],keyLight[2]+1]);
const sphereCache = new Map();
function rgb(hex) {
  return [1,3,5].map(i => parseInt(hex.slice(i,i+2),16));
}
const css = ([r,g,b]) => 'rgb('+Math.round(r)+','+Math.round(g)+','+Math.round(b)+')';
const mix = (a, b, t) => a.map((v,i) => v+(b[i]-v)*t);

// Cache a softly lit, antialiased sphere for each material. Painting sprites
// keeps rotation smooth and retains a fixed light direction as the atoms turn.
// A darker rim outlines each sphere against its neighbours.
function sphere(owner, key, size=160) {
  const id = key+'|'+size;
  if (sphereCache.has(id)) return sphereCache.get(id);
  const half=size/2-1;
  const tile = owner.createElement('canvas');
  tile.width=tile.height=size;
  const ctx=tile.getContext('2d'), pixels=ctx.createImageData(size,size);
  const base=rgb(key);
  for (let y=0; y<size; y++) for (let x=0; x<size; x++) {
    const nx=(x+0.5-size/2)/half, ny=(y+0.5-size/2)/half;
    const d=nx*nx+ny*ny;
    if (d > 1.0125) continue;
    const nz=Math.sqrt(Math.max(0,1-d)), r=Math.sqrt(d);
    const keyLight=Math.max(0,nx*diffuse[0]+ny*diffuse[1]+nz*diffuse[2]);
    const sky=Math.max(0,0.65*nx-0.15*ny+0.74*nz);
    const spec=Math.pow(Math.max(0,nx*softbox[0]+ny*softbox[1]+nz*softbox[2]),20);
    const rim=Math.max(0,-0.64*nx-0.62*ny-0.45*nz)*(1-nz);
    const edge=r>0.8?1-0.5*Math.min(1,(r-0.8)/0.2)**1.6:1;
    const light=(0.34+0.58*keyLight+0.11*sky)*edge;
    const k=4*(y*size+x);
    for (let c=0;c<3;c++) pixels.data[k+c]=Math.min(255,base[c]*light+(46*spec+21*rim)*edge+c*1.7*(1-keyLight));
    pixels.data[k+3]=Math.round(255*Math.max(0,Math.min(1,(1-r)*half+0.5)));
  }
  ctx.putImageData(pixels,0,0);
  sphereCache.set(id,tile);
  return tile;
}
// The same sphere faded toward the background by depth (one of 12 steps).
const fogSteps = 12;
function fogged(owner, key, amount, fog, size) {
  const step = Math.round(amount*fogSteps);
  if (!step) return sphere(owner, key, size);
  const id = key+'|'+size+'|'+step+'|'+fog;
  if (sphereCache.has(id)) return sphereCache.get(id);
  const tile = owner.createElement('canvas');
  tile.width=tile.height=size;
  const ctx=tile.getContext('2d');
  ctx.drawImage(sphere(owner,key,size),0,0);
  ctx.globalCompositeOperation='source-atop';ctx.globalAlpha=step/fogSteps;
  ctx.fillStyle=fog;ctx.fillRect(0,0,size,size);
  sphereCache.set(id,tile);
  return tile;
}

function rod(ctx, a, b, width, color, fade=0, fog=null) {
  const dx=b[0]-a[0], dy=b[1]-a[1], distance=Math.hypot(dx,dy);
  if (distance < 0.1) return;
  let nx=-dy/distance*width, ny=dx/distance*width;
  if (0.6*nx+ny<0) {nx=-nx;ny=-ny;}
  const grad=ctx.createLinearGradient(a[0]-nx,a[1]-ny,a[0]+nx,a[1]+ny);
  const base=rgb(color);
  for (const [stop,lit,gloss] of [[0,.42,0],[.2,.84,6],[.36,1.01,12],[.58,.89,2],[.83,.62,0],[1,.4,0]]) {
    const shade=base.map(v=>Math.min(255,v*lit+gloss));
    grad.addColorStop(stop,css(fade?mix(shade,fog,fade):shade));
  }
  ctx.fillStyle=grad;
  ctx.beginPath();
  ctx.moveTo(a[0]-nx,a[1]-ny); ctx.lineTo(b[0]-nx,b[1]-ny);
  ctx.lineTo(b[0]+nx,b[1]+ny); ctx.lineTo(a[0]+nx,a[1]+ny);
  ctx.closePath();ctx.fill();
}

// The cartoon of each chain: a spline through the CA atoms (and the caps' carbons at either
// end), oriented by each residue's C=O, with an elliptical cross-section: flat ribbons for
// helices, flat arrows for strands (when the classes include them), thin tubes elsewhere. Returns rings of vertices and normals
// (K per ring) in the scene's axes; rings marked `back` close an arrow's base.
const sections = {H:[1.25,.26], G:[1.25,.26], I:[1.25,.26], E:[1.05,.3], T:[.3,.3], C:[.3,.3]};
const smooth = t => t<=0?0:t>=1?1:t*t*(3-2*t);
function catmull(p0,p1,p2,p3,t) {
  const t2=t*t, t3=t2*t;
  return [0,1,2].map(k=>0.5*(2*p1[k]+(p2[k]-p0[k])*t+(2*p0[k]-5*p1[k]+4*p2[k]-p3[k])*t2+(3*p1[k]-p0[k]-3*p2[k]+p3[k])*t3));
}
const ringTrig = new Map();
function trigTable(K) {
  let tab = ringTrig.get(K);
  if (!tab) {
    const cos = new Float64Array(K), sin = new Float64Array(K);
    for (let j = 0; j < K; j++) { cos[j] = Math.cos((2 * Math.PI * j) / K); sin[j] = Math.sin((2 * Math.PI * j) / K); }
    tab = { cos, sin };
    ringTrig.set(K, tab);
  }
  return tab;
}
function cartoon(protein, P, codes, S, K, coil=sections.C[0]) {
  const { cos: cosT, sin: sinT } = trigTable(K);
  const section=c=>c==='C'||c==='T'?[coil,coil]:sections[c];
  const tubes=[];
  let offset=0;
  for (const chain of protein.chains) {
    const guide=[], side=[], cls=[];
    if (chain.head!=null) {guide.push(P[chain.head]);side.push(null);cls.push('C');}
    chain.residues.forEach((r,i)=>{
      guide.push(P[r.ca]);side.push(minus(P[r.o],P[r.c]));
      cls.push(codes?cartoonClass(codes[offset+i]):'C');
    });
    offset+=chain.residues.length;
    if (chain.tail!=null) {guide.push(P[chain.tail]);side.push(null);cls.push('C');}
    const g=guide.length;
    for (let k=0;k<g;k++) side[k]??=side[k+1]??side[k-1];
    const tangent=k=>unit(minus(guide[Math.min(g-1,k+1)],guide[Math.max(0,k-1)]));
    // A helix's ribbon faces its axis: CA(k-1) + CA(k+1) - 2 CA(k) points inward. Its C=O
    // directions swing too much from residue to residue, 3₁₀-helices most.
    for (let k=1;k<g-1;k++) if ('HGI'.includes(cls[k]))
      side[k]=cross(tangent(k),minus(plus(guide[k-1],guide[k+1]),scale(guide[k],2)));
    for (let k=0;k<g;k++) {
      const t=tangent(k);
      let d=unit(minus(side[k],scale(t,inner(side[k],t))));
      if (k && inner(d,side[k-1])<0) d=scale(d,-1);
      side[k]=d;
    }
    // smooth the twist, then square it to the trace again
    const raw=side.slice();
    for (let k=0;k<g;k++) {
      const t=tangent(k), d=plus(plus(raw[Math.max(0,k-1)],scale(raw[k],2)),raw[Math.min(g-1,k+1)]);
      side[k]=unit(minus(d,scale(t,inner(d,t))));
    }
    const samples=[];
    for (let k=0;k<g-1;k++) {
      const p0=guide[Math.max(0,k-1)], p1=guide[k], p2=guide[k+1], p3=guide[Math.min(g-1,k+2)];
      const [a0,b0]=section(cls[k]), [a1,b1]=section(cls[k+1]);
      const arrow=cls[k]==='E' && cls[k+1]!=='E';
      for (let s=0;s<=S;s++) {
        if (s===S && k<g-2) break;
        const t=s/S, X=catmull(p0,p1,p2,p3,t), D=plus(scale(side[k],1-t),scale(side[k+1],t));
        if (arrow) {
          if (s===0) samples.push({X,D,a:a0,b:b0,color:cls[k]});
          samples.push({X,D,a:1.75*(1-t)+a1*t,b:b0+(b1-b0)*t,color:cls[k],back:s===0});
        } else {
          const w=cls[k]===cls[k+1]?0:smooth((t-.2)/.6);
          samples.push({X,D,a:a0+(a1-a0)*w,b:b0+(b1-b0)*w,color:t<.5?cls[k]:cls[k+1]});
        }
      }
    }
    const rings=samples.map((q,s)=>{
      const prev=samples[Math.max(0,s-1)].X, next=samples[Math.min(samples.length-1,s+1)].X;
      let T=minus(next,prev);
      if (Math.hypot(...T)<1e-9) T=minus(samples[Math.min(samples.length-1,s+2)].X,samples[Math.max(0,s-2)].X);
      T=unit(T);
      const D=unit(minus(q.D,scale(T,inner(q.D,T)))), N=cross(T,D);
      const points=[], normals=[];
      for (let j=0;j<K;j++) {
        const c=cosT[j], s2=sinT[j];
        points.push([q.X[0]+D[0]*q.a*c+N[0]*q.b*s2, q.X[1]+D[1]*q.a*c+N[1]*q.b*s2, q.X[2]+D[2]*q.a*c+N[2]*q.b*s2]);
        normals.push(unit([D[0]*q.b*c+N[0]*q.a*s2, D[1]*q.b*c+N[1]*q.a*s2, D[2]*q.b*c+N[2]*q.a*s2]));
      }
      return {points,normals,T,color:cartoonColor(q.color),back:q.back};
    });
    tubes.push(rings);
  }
  return tubes;
}

export function createScene(canvas, {onSelect,onSecondary,interactive=true,insets=null}={}) {
  const ctx=canvas.getContext('2d', {alpha:true});
  let elements=[], sketch=[], reference=[], links=[], basis=[], origin=[0,0,0];
  let picked=null, hover=null, mode='ball', factor=1, disposed=false, dots=[];
  const initialCamera=compose(quaternion([0,0,1],0.25),compose(quaternion([0,1,0],0.3),quaternion([1,0,0],-0.9)));
  // the view reset returns to: tilted from the molecule's own frame, or the coordinates' axes as given
  let home=initialCamera;
  // The fit: the view's box (home orientation) over every frame shown since the structure loaded,
  // and frames to come (cover), so a run that turns or stretches the molecule zooms out, never in;
  // and the canvas edges the heading and the camera buttons cover (insets(), measured on a resize).
  let span=null, edges=null;
  // the radius of the cartoon's coil tube (Å), wider for a structure that asks for it
  let coil=sections.C[0];
  let camera=identity, dipole=null, cell=null, corners=[], outside=[];
  // the protein found at load (null without one, or with a cell), its links, and per frame
  // its DSSP codes and cartoon
  let protein=null, pureProtein=false, cartoonGuides=null, covered=null, linksDirty=false, topology=[], codes=null, tubes=null, fresh=false;
  // classes the caller gives for this frame (a smoothed trajectory), in place of its own DSSP
  let given=null;
  // the background far atoms fade toward
  let fog=null;
  const colorAt=i=>tint(elements[i]);
  const convert = p => basis.map(axis => inner(minus(p,origin),axis));
  const drawn=()=>mode==='cartoon'&&protein?'cartoon':mode==='cartoon'?'ball':mode;
  // The cartoon draws the protein as its trace alone (no side chains) and every other atom as
  // ball and stick.
  const shown=i=>drawn()!=='cartoon'||protein.role[i]===0;
  const radiusAt=i=>radius(elements[i],drawn()==='cartoon'?'ball':mode);
  const boundPoints=pts=>drawn()==='cartoon'&&cartoonGuides?.length?cartoonGuides.map(i=>pts[i]):pts;
  const boundPad=()=>drawn()==='cartoon'&&protein
    ?Math.max(1.45,coil,cartoonGuides.reduce((n,i)=>protein.role[i]===0?Math.max(n,radiusAt(i)):n,0))
    :sketch.reduce((n,_,i)=>Math.max(n,radiusAt(i)),0);
  function current(coords, keepLinks=false) {
    if(cell){
      const view=cellGeometry(cell,coords,elements,bondRadius,elements.length<=2500);
      sketch=view.points.map(convert); corners=view.corners.map(convert);links=view.links;
      outside=view.outside.map(([a,b,i])=>[convert(a),convert(b),i]);
      linksDirty=false;
    }else{
      // A gas-phase trajectory can translate as a whole. Center the current frame
      // for display while preserving its Cartesian coordinates for analysis/export.
      origin=[0,1,2].map(i=>coords.reduce((sum,p)=>sum+p[i],0)/coords.length);
      sketch=coords.map(convert); corners=[];outside=[];
      if (drawn()==='cartoon' && pureProtein) {
        links=[];linksDirty=true;
      } else if (!keepLinks) {
        links=elements.length<=2500?neighbors(elements,sketch):[];
        linksDirty=false;
      }
    }
    fresh=true;tubes=null;
  }
  function backdrop() {
    if (interactive) return 'rgb(43,52,68)';
    for (let el=canvas; el; el=el.parentElement) {
      const c=getComputedStyle(el).backgroundColor, m=c.match(/[\d.]+/g);
      if (m && (m.length<4 || +m[3]>0)) return 'rgb('+m.slice(0,3).join(',')+')';
    }
    return 'rgb(230,234,240)';
  }
  function draw() {
    if (disposed || !ctx) return;
    const w=canvas.clientWidth, h=canvas.clientHeight;
    if (!w || !h) return;
    const ratio=Math.min(3,window.devicePixelRatio || 1);
    if (canvas.width!==Math.round(w*ratio)) canvas.width=Math.round(w*ratio);
    if (canvas.height!==Math.round(h*ratio)) canvas.height=Math.round(h*ratio);
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,w,h);
    dots=[];
    if (!sketch.length) return;
    fog??=backdrop();
    const fogRGB=fog.match(/\d+/g).map(Number), style=drawn();
    const bounds=cell?corners:reference;
    const {extent,focal}=depth();
    // depth cue: from nothing at the front of the bounding sphere to `deepest` at its back,
    // slight for small molecules, which need little help to read in depth
    const deepest=Math.min(interactive?.5:.38,.06+.024*extent);
    const fade=z=>deepest*Math.max(0,Math.min(1,(extent-z)/(2*extent)))**1.4;
    let box;
    if(cell)box=extend(null,corners,focal,0.5);
    else{
      span=extend(extend(span,boundPoints(reference),focal),boundPoints(sketch),focal);
      const pad=boundPad();
      box={left:span.left-pad,right:span.right+pad,bottom:span.bottom-pad,top:span.top+pad};
    }
    edges??=insets?.()??{top:0,bottom:0,camWidth:0};
    const boxW=Math.max(1e-3,box.right-box.left), boxH=Math.max(1e-3,box.top-box.bottom);
    const above=interactive?Math.min(edges.top,h*.3):0;
    const floorPad=interactive?14:0, camBelow=interactive?Math.min(edges.bottom,h*.3):0;
    const fillW=interactive?.9:.9, fillH=interactive?.93:.84;
    let baseSize=Math.min(65, w*fillW/boxW, Math.max(1,h-above-floorPad)*fillH/boxH);
    let below=floorPad;
    if (interactive && edges.camWidth>0 && w/2+0.5*boxW*baseSize > w-edges.camWidth) {
      below=camBelow;
      baseSize=Math.min(65, w*fillW/boxW, Math.max(1,h-above-below)*fillH/boxH);
    }
    const size=factor*baseSize, room=h-above-below;
    const ox=w/2-(box.left+box.right)*size/2, oy=above+room/2+(box.bottom+box.top)*size/2;
    dots=[];
    sketch.forEach((p,i) => {
      if (!shown(i)) return;
      const [x,y,z]=turn(camera,p), f=size*focal/Math.max(focal*0.18,focal-z), r=radiusAt(i);
      dots[i]={x:ox+x*f,y:oy-y*f,z,r:r*f,f,i,depth:z+0.4*r};
    });
    const project=p=>{
      const [x,y,z]=turn(camera,p), f=size*focal/Math.max(focal*.18,focal-z);
      return [ox+x*f,oy-y*f,z,f];
    };
    if(cell){
      const vertices=corners.map(project);
      ctx.save();ctx.lineWidth=1;ctx.strokeStyle=interactive?'#8fa1b1':'#7a899a';ctx.globalAlpha=.78;
      ctx.beginPath();
      for(let i=0;i<8;i++)for(const bit of [1,2,4]){
        if(i&bit)continue;
        ctx.moveTo(vertices[i][0],vertices[i][1]);ctx.lineTo(vertices[i|bit][0],vertices[i|bit][1]);
      }
      ctx.stroke();ctx.restore();
    }
    const owner=canvas.ownerDocument;
    if(style==='points' || (elements.length>2500 && style!=='cartoon')){
      const ordered=dots.filter(Boolean).sort((a,b)=>a.z-b.z);
      for(const d of ordered){
        const r=Math.max(1.1,d.r);
        ctx.drawImage(fogged(owner,colorAt(d.i),fade(d.z),fog,r>6?64:24),d.x-r,d.y-r,2*r,2*r);
      }
      if(picked!=null&&dots[picked]){
        ctx.strokeStyle='#f3d084';ctx.beginPath();ctx.arc(dots[picked].x,dots[picked].y,5,0,2*Math.PI);ctx.stroke();
      }
    }else{
      const items=dots.filter(Boolean);
      const bonds=style==='cartoon'&&elements.length>2500?topology:links;
      if (style!=='space') for (const [i,j] of bonds) {
        const a=dots[i], b=dots[j];
        if (!a || !b) continue;
        const mx=(a.x+b.x)/2, my=(a.y+b.y)/2, mz=(a.z+b.z)/2;
        for (const end of [a,b]) {
          const dx=mx-end.x,dy=my-end.y,d=Math.hypot(dx,dy);
          if (d<0.1) continue;
          const cut=Math.min(.92,end.r*.70/d);
          items.push({a:[end.x+dx*cut,end.y+dy*cut],b:[mx+.25*dx/d,my+.25*dy/d],
            width:end.f*rodWidth[style],color:colorAt(end.i),depth:end.z+(mz-end.z)*(.5+.5*cut)});
        }
      }
      if(style!=='space')for(const [p,q,i] of outside){
        const a=project(p),b=project(q);
        items.push({a,b,width:a[3]*rodWidth[style],color:colorAt(i),depth:(a[2]+b[2])/2});
      }
      if(style==='cartoon')items.push(...ribbons(project));
      items.sort((a,b)=>a.depth-b.depth);
      ctx.lineJoin='round';
      for (const item of items) {
        if (item.poly) {
          const q=item.poly;
          ctx.beginPath();ctx.moveTo(q[0],q[1]);
          for(let k=2;k<q.length;k+=2)ctx.lineTo(q[k],q[k+1]);
          ctx.closePath();
          ctx.fillStyle=ctx.strokeStyle=item.fill;ctx.lineWidth=.7;ctx.fill();ctx.stroke();
          continue;
        }
        if (item.i===undefined) {rod(ctx,item.a,item.b,item.width,item.color,fade(item.depth),fogRGB);continue;}
        const {x,y,r,i}=item;
        if (i===picked || i===hover) {
          ctx.beginPath();ctx.arc(x,y,r+3,0,2*Math.PI);
          ctx.strokeStyle=i===picked?'#f3d084':'rgba(236,238,244,.78)';ctx.lineWidth=i===picked?2:1;ctx.stroke();
        }
        // a blurred shadow per atom costs GPU time that larger structures' runs need
        const shadow=interactive && style!=='wire' && style!=='cartoon' && elements.length<=256;
        if (shadow) {
          ctx.shadowColor='rgba(3,5,9,.24)';
          ctx.shadowBlur=r*0.14; ctx.shadowOffsetX=r*0.05; ctx.shadowOffsetY=r*0.10;
        }
        ctx.drawImage(fogged(owner,colorAt(i),fade(item.z),fog,r>12?160:64),x-r,y-r,r*2,r*2);
        if (shadow) {ctx.shadowColor='transparent';ctx.shadowBlur=ctx.shadowOffsetX=ctx.shadowOffsetY=0;}
      }
    }
    if (dipole && Math.hypot(...dipole)>1e-6) {
      const direction=turn(camera,basis.map(axis=>inner(unit(dipole),axis)));
      const center=sketch.reduce((sum,p)=>sum.map((v,j)=>v+p[j]/sketch.length),[0,0,0]);
      const [cx,cy,cz]=turn(camera,center), projection=size*focal/Math.max(.18*focal,focal-cz);
      const x=ox+cx*projection, y=oy-cy*projection, len=Math.min(w,h)*.23;
      const dx=direction[0]*len, dy=-direction[1]*len, a=Math.atan2(dy,dx);
      ctx.save();ctx.strokeStyle=ctx.fillStyle='#ffdb85';ctx.shadowColor='#27221c';ctx.shadowBlur=2;ctx.lineWidth=3;
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+dx,y+dy);ctx.stroke();
      if(Math.hypot(dx,dy)>5){
        ctx.beginPath();ctx.moveTo(x+dx,y+dy);
        for(const side of [-.5,.5])ctx.lineTo(x+dx-10*Math.cos(a+side),y+dy-10*Math.sin(a+side));
        ctx.closePath();ctx.fill();
      } else {ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.stroke();}
      ctx.font='bold 15px system-ui';ctx.fillText('μ',x+dx+7,y+dy-5);ctx.restore();
    }

    // The cartoon's faces as shaded polygons, each with its depth for the painter's sort.
    function ribbons(project) {
      if (fresh) {
        const next=given?.length===protein.residues?given:assignSecondary(protein,sketch);
        if (next) {fresh=false;if(next!==codes){codes=next;onSecondary?.(codes);}}
      }
      if (!tubes) {
        // finer for small chains, whose faces are drawn large
        const r=protein.residues;
        tubes=cartoon(protein,sketch,codes,r>300?3:r>80?6:10,r>300?6:r>80?10:16,coil);
      }
      const out=[];
      const face=(points,normal,base)=>{
        const n=turn(camera,normal);
        if (n[2]<-.3) return;
        const poly=[];let z=0;
        for (const p of points) {const v=project(p);poly.push(v[0],v[1]);z+=v[2];}
        z/=points.length;
        // a broad highlight: faces are flat, and a sharp one would show each of them
        const lit=.34+.6*Math.max(0,inner(n,keyLight))+.1*Math.max(0,n[2]);
        const spec=38*Math.max(0,inner(n,highlight))**10;
        out.push({poly,depth:z,fill:css(mix(base.map(v=>Math.min(255,v*lit+spec)),fogRGB,fade(z)))});
      };
      for (const rings of tubes) {
        for (let s=0;s+1<rings.length;s++) {
          const A=rings[s], B=rings[s+1], base=rgb(A.color), K=A.points.length;
          for (let j=0;j<K;j++) {
            const k=(j+1)%K;
            const normal=B.back?scale(B.T,-1):unit(plus(plus(A.normals[j],A.normals[k]),plus(B.normals[j],B.normals[k])));
            face([A.points[j],A.points[k],B.points[k],B.points[j]],normal,base);
          }
        }
        const first=rings[0], last=rings.at(-1);
        face(first.points,scale(first.T,-1),rgb(first.color));
        face(last.points,last.T,rgb(last.color));
      }
      return out;
    }
  }

  // `given` keeps the coordinates' axes (x to the right, y up, z toward the viewer) without a tilt,
  // for structures laid out to be seen one way, such as two molecules side by side; `coil` widens
  // the cartoon's coil tube, so a chain that loses its helices still reads as a cartoon.
  // the perspective, from the first frame's reach
  function depth() {
    const bounds=cell?corners:boundPoints(reference);
    const pad=cell?0.5:boundPad();
    const extent=bounds.reduce((n,p) => Math.max(n,Math.hypot(...p)+pad),1);
    return {extent,focal:Math.max(6,extent*5.5)};
  }
  // a box (home orientation, in perspective) grown to hold the points, each of radius r
  function extend(box,points,focal,r=0) {
    box??={left:Infinity,right:-Infinity,bottom:Infinity,top:-Infinity};
    for(const p of points){
      const [x,y,z]=turn(home,p), f=focal/Math.max(focal*.18,focal-z);
      box.left=Math.min(box.left,(x-r)*f); box.right=Math.max(box.right,(x+r)*f);
      box.bottom=Math.min(box.bottom,(y-r)*f); box.top=Math.max(box.top,(y+r)*f);
    }
    return box;
  }
  function fitCovered() {
    if(!covered || cell || !reference.length)return;
    const kept=origin, {focal}=depth();
    for(const coords of covered){
      if(coords.length!==elements.length)continue;
      origin=[0,1,2].map(i=>coords.reduce((sum,p)=>sum+p[i],0)/coords.length);
      span=extend(span,boundPoints(coords).map(convert),focal);
    }
    origin=kept;
  }
  // frames to be shown (positions as they will be given), so their playback keeps one zoom
  function cover(frames) {
    if(cell || !reference.length)return;
    covered=frames;
    fitCovered();
    draw();
  }
  function load(nextElements, coords, nextCell=null, {given=false, coil:coilRadius=null}={}) {
    if (nextElements.length!==coords.length) throw new Error('Expected one position per atom.');
    elements=Array.from(nextElements);
    cell=nextCell;
    basis=cell || given || elements.length>2500?[[1,0,0],[0,1,0],[0,0,1]]:molecularFrame(elements,coords);
    home=given?identity:initialCamera;
    coil=coilRadius??sections.C[0];
    origin=[0,1,2].map(i=>coords.reduce((s,p)=>s+p[i],0)/(coords.length || 1));
    if(cell)origin=lattice(cell).cart([.5,.5,.5]);
    topology=cell?[]:neighbors(elements,coords);
    protein=cell?null:findBackbone(elements,topology);
    cartoonGuides=protein?[
      ...protein.chains.flatMap(c=>[c.head,...c.residues.map(r=>r.ca),c.tail].filter(i=>i!=null)),
      ...elements.map((_,i)=>i).filter(i=>protein.role[i]===0),
    ]:null;
    const otherSet=new Set(elements.filter((_,i)=>!protein?.role[i]));
    pureProtein=Boolean(protein) && otherSet.size===0;
    codes=null;fog=null;given=null;covered=null;
    if (protein) loadDssp().then(()=>{if(!disposed){fresh=true;tubes=null;draw();}}).catch(()=>{});
    current(coords);
    reference=sketch;span=null;edges=null;
    picked=hover=null;dipole=null;
    reset();
    // the elements of the atoms the cartoon still draws: those outside the protein
    return {residues:protein?.residues??0, otherElements:otherSet};
  }
  function positions(coords, vector=null, nextCell=cell, classes=null, keepLinks=false) {
    cell=nextCell;dipole=vector;given=classes;
    if(cell)origin=lattice(cell).cart([.5,.5,.5]);
    if (coords.length!==elements.length) throw new Error('The atom count changed between frames.');
    current(coords, keepLinks);
    draw();
  }
  // DSSP codes of each frame (coordinates as given to load), or null without a protein
  async function secondarySeries(frames) {
    const chain=protein;
    if (!chain) return null;
    await loadDssp();
    return frames.map(f=>assignSecondary(chain,f));
  }
  function style(name) {
    if (!['ball','sticks','space','wire','points','cartoon'].includes(name)) return;
    const wasCartoon=drawn()==='cartoon';
    mode=name;
    if ((drawn()==='cartoon')!==wasCartoon) { span=null; fitCovered(); }
    if (linksDirty && drawn()!=='cartoon' && !cell && sketch.length) {
      links=elements.length<=2500?neighbors(elements,sketch):[];
      linksDirty=false;
    }
    draw();
  }
  function zoom(amount) {
    if (!(amount>0) || !Number.isFinite(amount)) return;
    factor=Math.max(.22,Math.min(6,factor*amount)); draw();
  }
  function reset() {
    camera=home; factor=1; draw();
  }
  function at(x,y) {
    let index=null, nearest=-Infinity;
    for(const p of dots){
      if (!p) continue;
      const inside=p.r*p.r-(x-p.x)**2-(y-p.y)**2;
      if (inside<0) continue;
      const front=p.z+Math.sqrt(inside)/p.f;
      if (front>nearest) {nearest=front;index=p.i;}
    }
    return index;
  }
  const orbit=(dx,dy) => {
    const angle=Math.hypot(dx,dy);
    if (!angle) return;
    camera=compose(quaternion([dy,dx,0],angle),camera);
    draw();
  };
  const events=new AbortController();
  if (interactive) {
    const active=new Map();let dragging=false, start;
    canvas.style.touchAction='none';
    canvas.style.cursor='grab';
    if (!canvas.hasAttribute('tabindex')) canvas.tabIndex=0;
    if (!canvas.hasAttribute('aria-label')) canvas.setAttribute('aria-label','Molecule. Arrow keys rotate, plus and minus zoom, Home resets.');
    const on=(type,fn,extra={}) => canvas.addEventListener(type,fn,{signal:events.signal,...extra});
    const point=e=>{const r=canvas.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top];};
    const spread=()=>{const [a,b]=active.values();return Math.hypot(a[0]-b[0],a[1]-b[1]);};
    on('pointerdown',e=>{
      if (e.button!==0) return;
      canvas.focus({preventScroll:true}); canvas.setPointerCapture(e.pointerId);
      start=point(e); active.set(e.pointerId,start); dragging=active.size>1;
      hover=null;canvas.style.cursor='grabbing';draw();
    });
    on('pointermove',e=>{
      const p=point(e), prev=active.get(e.pointerId);
      if (!prev) {
        if (active.size || e.pointerType==='touch') return;
        const hit=at(...p);
        if (hover!==hit) {hover=hit;canvas.style.cursor=hover===null?'grab':'pointer';draw();}
        return;
      }
      const old=active.size===2?spread():0;
      active.set(e.pointerId,p);
      if (active.size===2 && old>1) { zoom(spread()/old);return; }
      if (active.size!==1) return;
      if (Math.hypot(p[0]-start[0],p[1]-start[1])>3) dragging=true;
      if (dragging) orbit((p[0]-prev[0])*.009,(p[1]-prev[1])*.009);
    });
    const finish=e=>{
      if (!active.has(e.pointerId)) return;
      active.delete(e.pointerId);
      if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
      if (e.type==='pointerup' && !dragging) {
        picked=at(...point(e));onSelect?.(picked);draw();
      }
      if (active.size) start=active.values().next().value;
      canvas.style.cursor=active.size?'grabbing':'grab';
    };
    on('pointerup',finish);on('pointercancel',finish);on('lostpointercapture',finish);
    on('pointerleave',()=>{if(hover!==null){hover=null;draw();}});
    on('wheel',e=>{
      e.preventDefault();
      const pixels=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?canvas.clientHeight:1);
      zoom(Math.exp(-Math.max(-200,Math.min(200,pixels))*.002));
    },{passive:false});
    on('keydown',e=>{
      const rotations={ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,-.12],ArrowDown:[0,.12]};
      if (rotations[e.key]) orbit(...rotations[e.key]);
      else if (e.key==='+' || e.key==='=') zoom(1.18);
      else if (e.key==='-') zoom(1/1.18);
      else if ((e.key==='[' || e.key===']') && elements.length) {
        const direction=e.key===']'?1:-1;
        picked=picked===null?(direction===1?0:elements.length-1):(picked+direction+elements.length)%elements.length;
        onSelect?.(picked);draw();
      } else if (e.key==='Home') reset();
      else return;
      e.preventDefault();
    });
  }
  const resize=new ResizeObserver(()=>{edges=null;draw();});
  resize.observe(canvas);
  function dispose() {disposed=true;resize.disconnect();events.abort();dots=[];}
  return {load,positions,cover,secondarySeries,style,zoom,reset,dispose};
}
