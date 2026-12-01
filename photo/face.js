// Ruwaid face module (v3 PATH): the face is stitched from tones of the photo itself.
// Landmarks are used for LOCATION only (face check, thin-thread zones). Nothing here draws lines from landmark points.
// Everything is relative to dIO (distance between the eyes).

const idxOf=(FL,name)=>Array.from(new Set(FL[name].flatMap(c=>[c.start,c.end])));

function hull(pts){
  const p=pts.slice().sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
  const cr=(o,a,b)=>(a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0]);
  const lo=[];for(const q of p){while(lo.length>=2&&cr(lo[lo.length-2],lo[lo.length-1],q)<=0)lo.pop();lo.push(q)}
  const up=[];for(let i=p.length-1;i>=0;i--){const q=p[i];while(up.length>=2&&cr(up[up.length-2],up[up.length-1],q)<=0)up.pop();up.push(q)}
  lo.pop();up.pop();return lo.concat(up);
}

export function rasterPoly(cv,W,H,poly){
  const c=cv(W,H),g=c.getContext('2d');g.fillStyle='#000';g.fillRect(0,0,W,H);g.fillStyle='#fff';
  g.beginPath();poly.forEach((p,i)=>i?g.lineTo(p[0],p[1]):g.moveTo(p[0],p[1]));g.closePath();g.fill();
  const d=g.getImageData(0,0,W,H).data;const m=new Uint8Array(W*H);for(let i=0;i<W*H;i++)m[i]=d[i*4]>128?1:0;return m;
}

export function compsOf(mask,W,H,minArea){
  const lab=new Int32Array(W*H).fill(-1);const comps=[];const q=new Int32Array(W*H);
  for(let s=0;s<W*H;s++){if(!mask[s]||lab[s]>=0)continue;
    let h=0,t=0;q[t++]=s;lab[s]=comps.length;let x0=1e9,y0=1e9,x1=-1,y1=-1,n=0;
    while(h<t){const i=q[h++];const x=i%W,y=(i/W)|0;n++;if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y;
      if(x>0&&mask[i-1]&&lab[i-1]<0){lab[i-1]=comps.length;q[t++]=i-1}
      if(x<W-1&&mask[i+1]&&lab[i+1]<0){lab[i+1]=comps.length;q[t++]=i+1}
      if(y>0&&mask[i-W]&&lab[i-W]<0){lab[i-W]=comps.length;q[t++]=i-W}
      if(y<H-1&&mask[i+W]&&lab[i+W]<0){lab[i+W]=comps.length;q[t++]=i+W}}
    comps.push({id:comps.length,area:n,bbox:[x0,y0,x1,y1],start:s});}
  return{lab,comps:comps.filter(c=>c.area>=(minArea||0))};
}

// Face landmark sanity check (section 3.7).
export function checkLandmarks(L,FL,cls,W,H,cv){
  try{
    const oval=hull(idxOf(FL,'FACE_LANDMARKS_FACE_OVAL').map(i=>L[i]));
    const m=rasterPoly(cv,W,H,oval);let n=0,ok=0;
    for(let i=0;i<W*H;i++)if(m[i]){n++;if(cls[i]===3||cls[i]===1)ok++}
    const xs=oval.map(p=>p[0]),ys=oval.map(p=>p[1]);const box=[Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)];
    const fw=box[2]-box[0];
    const ce=ids=>[ids.reduce((q,i)=>q+L[i][0],0)/ids.length,ids.reduce((q,i)=>q+L[i][1],0)/ids.length];
    const a=ce(idxOf(FL,'FACE_LANDMARKS_LEFT_EYE')),b=ce(idxOf(FL,'FACE_LANDMARKS_RIGHT_EYE'));
    const dIO=Math.hypot(a[0]-b[0],a[1]-b[1]);
    const frac=n?ok/n:0,ratio=dIO/fw;
    return{ok:frac>=0.85&&ratio>=0.25&&ratio<=0.5,frac,ratio,dIO,box,nose:L[1]};
  }catch(e){return{ok:false,frac:0,ratio:0,dIO:0,box:[0,0,1,1]}}
}

// Thin-thread zones from points (location only): eyes+brows and mouth, as AREAS.
export function zonesFromPoints(L,FL,W,H,cv,grow=1.2){
  const mk=ids=>{const h=hull(ids.map(i=>L[i]));const cx=h.reduce((q,p)=>q+p[0],0)/h.length,cy=h.reduce((q,p)=>q+p[1],0)/h.length;return h.map(p=>[cx+(p[0]-cx)*grow,cy+(p[1]-cy)*grow])};
  const polys=[mk(idxOf(FL,'FACE_LANDMARKS_LEFT_EYE').concat(idxOf(FL,'FACE_LANDMARKS_LEFT_EYEBROW'))),
               mk(idxOf(FL,'FACE_LANDMARKS_RIGHT_EYE').concat(idxOf(FL,'FACE_LANDMARKS_RIGHT_EYEBROW'))),
               mk(idxOf(FL,'FACE_LANDMARKS_LIPS'))];
  const z=new Uint8Array(W*H);for(const p of polys){const m=rasterPoly(cv,W,H,p);for(let i=0;i<W*H;i++)if(m[i])z[i]=1}return z;
}

export function dilate(m,W,H,r){
  r=Math.max(1,Math.round(r));const t=new Uint8Array(W*H),o=new Uint8Array(W*H);
  for(let y=0;y<H;y++){let last=-1e9;for(let x=0;x<W;x++){if(m[y*W+x])last=x;}
    for(let x=0;x<W;x++){let v=0;for(let k=-r;k<=r&&!v;k++){const xx=x+k;if(xx>=0&&xx<W&&m[y*W+xx])v=1}t[y*W+x]=v}}
  for(let x=0;x<W;x++)for(let y=0;y<H;y++){let v=0;for(let k=-r;k<=r&&!v;k++){const yy=y+k;if(yy>=0&&yy<H&&t[yy*W+x])v=1}o[y*W+x]=v}
  return o;
}

// Fallback zones when points are not trusted: darkest islands in the upper third (eyes) and lower third (mouth).
export function zonesFromTones(band,mask,W,H,dIO){
  let x0=1e9,y0=1e9,x1=-1,y1=-1;for(let i=0;i<W*H;i++)if(mask[i]){const x=i%W,y=(i/W)|0;if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y}
  const h=y1-y0;const z=new Uint8Array(W*H);
  for(let y=Math.max(0,(y0+0.22*h)|0);y<Math.min(H,y0+0.52*h);y++)for(let x=x0;x<=x1;x++){const i=y*W+x;if(mask[i]&&band[i]<=2)z[i]=1}
  for(let y=Math.max(0,(y0+0.62*h)|0);y<Math.min(H,y0+0.9*h);y++)for(let x=x0;x<=x1;x++){const i=y*W+x;if(mask[i]&&band[i]<=2)z[i]=1}
  return dilate(z,W,H,Math.max(2,0.12*dIO));
}

// CLAHE on L (0..255), only inside the mask. tile ~ 0.5*dIO, clip ~ 2.0
export function claheMasked(L,mask,W,H,tile,clip){
  tile=Math.max(8,Math.round(tile));const nx=Math.ceil(W/tile),ny=Math.ceil(H/tile);const luts=new Array(nx*ny).fill(null);
  for(let ty=0;ty<ny;ty++)for(let tx=0;tx<nx;tx++){
    const hist=new Float32Array(256);let n=0;
    for(let y=ty*tile;y<Math.min(H,(ty+1)*tile);y++)for(let x=tx*tile;x<Math.min(W,(tx+1)*tile);x++){const i=y*W+x;if(mask[i]){hist[Math.max(0,Math.min(255,L[i]|0))]++;n++}}
    if(n<20)continue;
    const lim=Math.max(1,clip*n/256);let ex=0;for(let k=0;k<256;k++)if(hist[k]>lim){ex+=hist[k]-lim;hist[k]=lim}
    const add=ex/256;let c=0;const lut=new Float32Array(256);for(let k=0;k<256;k++){c+=hist[k]+add;lut[k]=255*c/(n+ex)}
    luts[ty*nx+tx]=lut;}
  const out=Float32Array.from(L);
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){const i=y*W+x;if(!mask[i])continue;
    const fx=(x+0.5)/tile-0.5,fy=(y+0.5)/tile-0.5;const tx0=Math.floor(fx),ty0=Math.floor(fy);const wx=fx-tx0,wy=fy-ty0;
    const v=Math.max(0,Math.min(255,L[i]|0));
    const g=(tx,ty)=>{tx=Math.max(0,Math.min(nx-1,tx));ty=Math.max(0,Math.min(ny-1,ty));const l=luts[ty*nx+tx];return l?l[v]:v};
    out[i]=(g(tx0,ty0)*(1-wx)+g(tx0+1,ty0)*wx)*(1-wy)+(g(tx0,ty0+1)*(1-wx)+g(tx0+1,ty0+1)*wx)*wy;}
  return out;
}

// 5 tone bands by quantiles of L inside the mask. band 0 = darkest, 4 = lightest. 255 outside.
export function bandsFromL(L,mask,W,H,qs=[0.15,0.35,0.6,0.85]){
  const vals=[];for(let i=0;i<W*H;i+=1)if(mask[i])vals.push(L[i]);vals.sort((a,b)=>a-b);
  const th=qs.map(q=>vals[Math.min(vals.length-1,Math.floor(q*vals.length))]||0);
  const band=new Uint8Array(W*H).fill(255);
  for(let i=0;i<W*H;i++)if(mask[i]){let b=0;for(const t of th)if(L[i]>t)b++;band[i]=b}
  return band;
}

// Merge small islands into the surrounding band. Dark islands (bands 0,1) touching a protected zone (eye, mouth) stay.
export function cleanIslands(band,mask,W,H,minArea,protect){
  let merged=0,kept=0;
  for(let v=0;v<8;v++){
    const m=new Uint8Array(W*H);for(let i=0;i<W*H;i++)m[i]=(mask[i]&&band[i]===v)?1:0;
    const {lab,comps}=compsOf(m,W,H,0);
    const info=comps.filter(c=>c.area<minArea);if(!info.length)continue;
    const mp=new Map(info.map(c=>[c.id,{c,pix:[],prot:false,votes:new Array(8).fill(0)}]));
    for(let i=0;i<W*H;i++){const l=lab[i];if(l>=0&&mp.has(l)){const e=mp.get(l);e.pix.push(i);if(protect&&protect[i])e.prot=true;
      const x=i%W,y=(i/W)|0;for(const j of[x>0?i-1:-1,x<W-1?i+1:-1,y>0?i-W:-1,y<H-1?i+W:-1]){if(j>=0&&mask[j]&&band[j]!==v&&band[j]<8)e.votes[band[j]]++}}}
    for(const e of mp.values()){
      if(v<=1&&e.prot){kept++;continue}
      let b=-1,bv=0;e.votes.forEach((n,k)=>{if(n>bv){bv=n;b=k}});if(b<0)continue;
      for(const i of e.pix)band[i]=b;merged++}
  }
  return{merged,kept};
}

// Prepare a face luminance image with the shared Lab and bilateral implementations.
export function prepareFace(pixels,mask,W,H,dIO,{lab,bilateral,clip=2.0}){
 const N=W*H,L=new Float32Array(N);
 for(let i=0;i<N;i++){const j=i*4;L[i]=lab(pixels[j],pixels[j+1],pixels[j+2])[0]*2.55}
 const corrected=claheMasked(L,mask,W,H,0.5*dIO,clip);
 const gray=new Uint8ClampedArray(N*4);
 for(let i=0;i<N;i++){const v=Math.max(0,Math.min(255,corrected[i]));gray[i*4]=gray[i*4+1]=gray[i*4+2]=v;gray[i*4+3]=255}
 const radius=Math.max(1,Math.round(0.015*dIO));
 const smooth=bilateral(gray,W,H,radius,Math.max(0.8,radius*0.7),22);
 const light=new Float32Array(N);for(let i=0;i<N;i++)light[i]=smooth[i*4];return light;
}
export function toneBands(light,mask,W,H){return bandsFromL(light,mask,W,H)}
export function fineZones(pointsZones,band,mask,W,H,dIO){return pointsZones||zonesFromTones(band,mask,W,H,dIO)}

// Separable Lanczos-3 resampling for face crops. No external image service.
export function lanczosResize(source,width,height,cv){
 const sw=source.width,sh=source.height,input=source.getContext('2d').getImageData(0,0,sw,sh).data;
 const sinc=x=>Math.abs(x)<1e-7?1:Math.sin(Math.PI*x)/(Math.PI*x);
 const kernel=x=>Math.abs(x)>=3?0:sinc(x)*sinc(x/3);
 const weights=(from,to)=>Array.from({length:to},(_,x)=>{const center=(x+0.5)*from/to-0.5,scale=Math.max(1,from/to),radius=3*scale,arr=[];let sum=0;for(let i=Math.ceil(center-radius);i<=Math.floor(center+radius);i++){const w=kernel((center-i)/scale);if(w){arr.push([Math.max(0,Math.min(from-1,i)),w]);sum+=w}}return arr.map(([i,w])=>[i,w/sum])});
 const wx=weights(sw,width),wy=weights(sh,height),tmp=new Float32Array(width*sh*4),out=cv(width,height),g=out.getContext('2d'),data=g.createImageData(width,height);
 for(let y=0;y<sh;y++)for(let x=0;x<width;x++)for(const [xx,w]of wx[x])for(let c=0;c<4;c++)tmp[(y*width+x)*4+c]+=input[(y*sw+xx)*4+c]*w;
 for(let y=0;y<height;y++)for(let x=0;x<width;x++)for(let c=0;c<4;c++){let sum=0;for(const[yy,w]of wy[y])sum+=tmp[(yy*width+x)*4+c]*w;data.data[(y*width+x)*4+c]=sum}
 g.putImageData(data,0,0);return out;
}

export function prepareFaceFromOriginal(original,cropRect,mask,W,H,dIO,helpers){
 const {cv}=helpers;let x0=W,y0=H,x1=0,y1=0;
 for(let i=0;i<W*H;i++)if(mask[i]){const x=i%W,y=(i/W)|0;x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)}
 const fw=x1-x0,pad=.25*fw;x0=Math.max(0,Math.floor(x0-pad));y0=Math.max(0,Math.floor(y0-pad));x1=Math.min(W,Math.ceil(x1+pad));y1=Math.min(H,Math.ceil(y1+pad));
 const [cx,cy,cw,ch]=cropRect;const rx=cx+x0/W*cw,ry=cy+y0/H*ch,rw=(x1-x0)/W*cw,rh=(y1-y0)/H*ch;
 const patch=cv(Math.max(1,Math.round(rw)),Math.max(1,Math.round(rh)));patch.getContext('2d').drawImage(original,rx,ry,rw,rh,0,0,patch.width,patch.height);
 const scale=Math.max(1,400/Math.max(1,fw/W*cw));const tw=Math.min(1000,Math.max(1,Math.round(rw*scale))),th=Math.max(1,Math.round(tw*rh/rw));
 const resized=lanczosResize(patch,tw,th,cv),pixels=resized.getContext('2d').getImageData(0,0,tw,th).data;
 const bigMask=new Uint8Array(tw*th);for(let y=0;y<th;y++)for(let x=0;x<tw;x++)bigMask[y*tw+x]=mask[Math.min(H-1,y0+Math.floor(y/th*(y1-y0)))*W+Math.min(W-1,x0+Math.floor(x/tw*(x1-x0)))];
 const light=prepareFace(pixels,bigMask,tw,th,dIO*tw/(x1-x0),helpers);
 const result=new Float32Array(W*H);for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x++){const xx=Math.min(tw-1,Math.floor((x-x0)/(x1-x0)*tw)),yy=Math.min(th-1,Math.floor((y-y0)/(y1-y0)*th));result[y*W+x]=light[yy*tw+xx]}
 return result;
}
