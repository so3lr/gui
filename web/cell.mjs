// ASE convention: each row is a lattice vector, in ångströms.
const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];

export function lattice(cell) {
  const [a,b,c]=cell, dual=[cross(b,c),cross(c,a),cross(a,b)];
  const volume=dot(a,dual[0]);
  if(!Number.isFinite(volume)||Math.abs(volume)<1e-8)throw Error('The unit cell is singular.');
  const reciprocal=dual.map(v=>v.map(x=>x/volume));
  const a0=a[0],a1=a[1],a2=a[2], b0=b[0],b1=b[1],b2=b[2], c0=c[0],c1=c[1],c2=c[2];
  const r0=reciprocal[0], r1=reciprocal[1], r2=reciprocal[2];
  const cart=f=>[f[0]*a0+f[1]*b0+f[2]*c0, f[0]*a1+f[1]*b1+f[2]*c1, f[0]*a2+f[1]*b2+f[2]*c2];
  const fractions=p=>[
    p[0]*r0[0]+p[1]*r0[1]+p[2]*r0[2],
    p[0]*r1[0]+p[1]*r1[1]+p[2]*r1[2],
    p[0]*r2[0]+p[1]*r2[1]+p[2]*r2[2],
  ];
  const corners=Array.from({length:8},(_,i)=>cart([i&1,(i>>1)&1,(i>>2)&1]));
  return {cart,fractions,corners,reciprocal,volume};
}

// A boundary bond is displayed up to each crossed face on the two sides of the cell.
export function cellGeometry(cell,coords,elements,bondRadius,drawBonds) {
  const {corners,reciprocal}=lattice(cell);
  const [a,b,c]=cell;
  const a0=a[0],a1=a[1],a2=a[2], b0=b[0],b1=b[1],b2=b[2], c0=c[0],c1=c[1],c2=c[2];
  const r00=reciprocal[0][0],r01=reciprocal[0][1],r02=reciprocal[0][2];
  const r10=reciprocal[1][0],r11=reciprocal[1][1],r12=reciprocal[1][2];
  const r20=reciprocal[2][0],r21=reciprocal[2][1],r22=reciprocal[2][2];
  const n=coords.length;
  const scaledX=new Float64Array(n), scaledY=new Float64Array(n), scaledZ=new Float64Array(n);
  const points=new Array(n), outside=[], links=[];
  for(let i=0;i<n;i++){
    const p=coords[i], px=p[0], py=p[1], pz=p[2];
    let fx=px*r00+py*r01+pz*r02; fx-=Math.floor(fx);
    let fy=px*r10+py*r11+pz*r12; fy-=Math.floor(fy);
    let fz=px*r20+py*r21+pz*r22; fz-=Math.floor(fz);
    scaledX[i]=fx; scaledY[i]=fy; scaledZ[i]=fz;
    points[i]=[fx*a0+fy*b0+fz*c0, fx*a1+fy*b1+fz*c1, fx*a2+fy*b2+fz*c2];
  }
  if(!drawBonds)return {points,corners,outside,links};
  const radii=new Float64Array(n);
  let maxR=0;
  for(let i=0;i<n;i++){const r=bondRadius(elements[i]); radii[i]=r; if(r>maxR)maxR=r;}
  const distance=2.38*maxR, invD=1/distance;
  const fm0=distance*Math.hypot(r00,r01,r02);
  const fm1=distance*Math.hypot(r10,r11,r12);
  const fm2=distance*Math.hypot(r20,r21,r22);

  // Collect all in-cell and periodic-image entries into flat arrays, then index with a zero-string
  // integer-hashed cell-linked list.
  const eJ=[], eShifted=[], eFx=[], eFy=[], eFz=[], ePx=[], ePy=[], ePz=[];
  let minBx=Infinity, minBy=Infinity, minBz=Infinity, maxBx=-Infinity, maxBy=-Infinity, maxBz=-Infinity;
  const addEntry=(j,shifted,fx,fy,fz,px,py,pz)=>{
    eJ.push(j); eShifted.push(shifted?1:0);
    eFx.push(fx); eFy.push(fy); eFz.push(fz);
    ePx.push(px); ePy.push(py); ePz.push(pz);
    const bx=Math.floor(px*invD), by=Math.floor(py*invD), bz=Math.floor(pz*invD);
    if(bx<minBx)minBx=bx; if(bx>maxBx)maxBx=bx;
    if(by<minBy)minBy=by; if(by>maxBy)maxBy=by;
    if(bz<minBz)minBz=bz; if(bz>maxBz)maxBz=bz;
  };
  for(let j=0;j<n;j++){
    const fx=scaledX[j], fy=scaledY[j], fz=scaledZ[j], p=points[j];
    const sx0=0, sx1=fx<fm0?1:(1-fx<fm0?-1:0), sx2=fx<fm0&&1-fx<fm0?-1:0;
    const sy0=0, sy1=fy<fm1?1:(1-fy<fm1?-1:0), sy2=fy<fm1&&1-fy<fm1?-1:0;
    const sz0=0, sz1=fz<fm2?1:(1-fz<fm2?-1:0), sz2=fz<fm2&&1-fz<fm2?-1:0;
    const xs=sx2?[sx0,sx1,sx2]:(sx1?[sx0,sx1]:[sx0]);
    const ys=sy2?[sy0,sy1,sy2]:(sy1?[sy0,sy1]:[sy0]);
    const zs=sz2?[sz0,sz1,sz2]:(sz1?[sz0,sz1]:[sz0]);
    for(let xi=0;xi<xs.length;xi++){
      const sx=xs[xi];
      for(let yi=0;yi<ys.length;yi++){
        const sy=ys[yi];
        for(let zi=0;zi<zs.length;zi++){
          const sz=zs[zi];
          if(sx===0&&sy===0&&sz===0){
            addEntry(j,false,fx,fy,fz,p[0],p[1],p[2]);
          }else{
            const nfx=fx+sx, nfy=fy+sy, nfz=fz+sz;
            addEntry(j,true,nfx,nfy,nfz,nfx*a0+nfy*b0+nfz*c0, nfx*a1+nfy*b1+nfz*c1, nfx*a2+nfy*b2+nfz*c2);
          }
        }
      }
    }
  }
  const m=eJ.length;
  const nx=maxBx-minBx+1, ny=maxBy-minBy+1, nz=maxBz-minBz+1;
  const nCells=nx*ny*nz;
  const next=new Int32Array(m);
  const dense=nCells<=262144;
  const head=dense?new Int32Array(nCells).fill(-1):null;
  const sparse=dense?null:new Map();
  for(let e=0;e<m;e++){
    const bx=Math.floor(ePx[e]*invD)-minBx, by=Math.floor(ePy[e]*invD)-minBy, bz=Math.floor(ePz[e]*invD)-minBz;
    if(dense){
      const cid=(bx*ny+by)*nz+bz;
      next[e]=head[cid]; head[cid]=e;
    }else{
      const key=((bx+32768)*65536+(by+32768))*65536+(bz+32768);
      next[e]=sparse.get(key)??-1; sparse.set(key,e);
    }
  }
  for(let i=0;i<n;i++){
    const p=points[i], px=p[0], py=p[1], pz=p[2], fx=scaledX[i], fy=scaledY[i], fz=scaledZ[i], ri=radii[i];
    const bx=Math.floor(px*invD)-minBx, by=Math.floor(py*invD)-minBy, bz=Math.floor(pz*invD)-minBz;
    const u0=dense?Math.max(0,bx-1):bx-1, u1=dense?Math.min(nx-1,bx+1):bx+1;
    const v0=dense?Math.max(0,by-1):by-1, v1=dense?Math.min(ny-1,by+1):by+1;
    const w0=dense?Math.max(0,bz-1):bz-1, w1=dense?Math.min(nz-1,bz+1):bz+1;
    for(let u=u0;u<=u1;u++)for(let v=v0;v<=v1;v++)for(let w=w0;w<=w1;w++){
      let e=dense?head[(u*ny+v)*nz+w]:(sparse.get(((u+32768)*65536+(v+32768))*65536+(w+32768))??-1);
      for(;e!==-1;e=next[e]){
        const shifted=eShifted[e], j=eJ[e];
        if(!shifted&&j>=i)continue;
        const ex=ePx[e], ey=ePy[e], ez=ePz[e];
        const dx=px-ex, dy=py-ey, dz=pz-ez, d2=dx*dx+dy*dy+dz*dz;
        const cut=1.19*(ri+radii[j]);
        if(d2<0.0625||d2>cut*cut)continue;
        if(!shifted){links.push([i,j]);continue;}
        let end=1;
        const dfx=eFx[e]-fx, dfy=eFy[e]-fy, dfz=eFz[e]-fz;
        if(eFx[e]<0)end=Math.min(end,-fx/dfx); if(eFx[e]>1)end=Math.min(end,(1-fx)/dfx);
        if(eFy[e]<0)end=Math.min(end,-fy/dfy); if(eFy[e]>1)end=Math.min(end,(1-fy)/dfy);
        if(eFz[e]<0)end=Math.min(end,-fz/dfz); if(eFz[e]>1)end=Math.min(end,(1-fz)/dfz);
        const t1=Math.min(end,.5), ox=ex-px, oy=ey-py, oz=ez-pz;
        const mid=[px+t1*ox, py+t1*oy, pz+t1*oz];
        outside.push([p,mid,i]);
        if(end>.5)outside.push([mid,[px+end*ox, py+end*oy, pz+end*oz],j]);
      }
    }
  }
  return {points,corners,outside,links};
}
