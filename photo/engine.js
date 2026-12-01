// Ruwaid photo embroidery lab engine (local, deterministic). All sizes relative to W.
import {prepareFaceFromOriginal,prepareFace,toneBands,fineZones,rasterPoly,compsOf,checkLandmarks,zonesFromPoints,zonesFromTones,claheMasked,bandsFromL,cleanIslands} from './face.js';
export const PRESETS={balanced:{s:0.0055,L:0.03,k:14,hairSp:0.008,hairMax:0.06,smooth:0.006,sig:0.015,outW:0.008},
 fine:{s:0.0044,L:0.022,k:16,hairSp:0.0064,hairMax:0.06,smooth:0.006,sig:0.015,outW:0.008},
 texture:{s:0.0069,L:0.0286,k:12,hairSp:0.008,hairMax:0.07,smooth:0.006,sig:0.015,outW:0.008}};
function rng(seed){let a=seed>>>0;return()=>{a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
const cv=(w,h)=>{const c=document.createElement('canvas');c.width=w;c.height=h;return c};
function lab(r,g,b){const f=v=>{v/=255;return v>.04045?Math.pow((v+.055)/1.055,2.4):v/12.92};r=f(r);g=f(g);b=f(b);
 let x=(r*.4124+g*.3576+b*.1805)/.95047,y=r*.2126+g*.7152+b*.0722,z=(r*.0193+g*.1192+b*.9505)/1.08883;const h2=t=>t>.008856?Math.cbrt(t):7.787*t+16/116;x=h2(x);y=h2(y);z=h2(z);return[116*y-16,500*(x-y),200*(y-z)]}
async function loadImg(url){const i=new Image();i.src=url;await i.decode();return i}
function segment(canvas){const r=window.SG.segment(canvas);const m=r.categoryMask.getAsUint8Array().slice();const w=r.categoryMask.width,h=r.categoryMask.height;r.close();return{m,w,h}}
function bboxOf(m,w,h){let x0=w,y0=h,x1=0,y1=0;for(let y=0;y<h;y++)for(let x=0;x<w;x++)if(m[y*w+x]){if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y}return{x0,y0,x1,y1}}
function cleanMask(m,w,h){ // keep biggest non-bg component, fill small holes, 3x3 majority
 const lab_=new Int32Array(w*h),sizes=[0];let n=0;const st=[];
 for(let i=0;i<w*h;i++)if(m[i]&&!lab_[i]){n++;let c=0;st.push(i);lab_[i]=n;while(st.length){const p=st.pop();c++;const x=p%w,y=(p/w)|0;for(const q of[x>0?p-1:-1,x<w-1?p+1:-1,y>0?p-w:-1,y<h-1?p+w:-1])if(q>=0&&m[q]&&!lab_[q]){lab_[q]=n;st.push(q)}}sizes.push(c)}
 let best=1;for(let k=1;k<=n;k++)if(sizes[k]>sizes[best])best=k;
 const o=new Uint8Array(w*h);for(let i=0;i<w*h;i++)if(lab_[i]===best||(lab_[i]&&sizes[lab_[i]]>0.02*sizes[best]))o[i]=m[i];
 for(let pass=0;pass<2;pass++){const t=o.slice();for(let y=1;y<h-1;y++)for(let x=1;x<w-1;x++){const cnt={};let bk=0,bc=0;for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){const v=t[(y+dy)*w+x+dx];cnt[v]=(cnt[v]||0)+1;if(cnt[v]>bc){bc=cnt[v];bk=v}}if(bc>=5)o[y*w+x]=bk}}
 // fill bg holes (bg regions not touching border)
 const seen=new Uint8Array(w*h);st.length=0;for(let x=0;x<w;x++){st.push(x,(h-1)*w+x)}for(let y=0;y<h;y++){st.push(y*w,y*w+w-1)}
 while(st.length){const p=st.pop();if(seen[p]||o[p])continue;seen[p]=1;const x=p%w,y=(p/w)|0;if(x>0)st.push(p-1);if(x<w-1)st.push(p+1);if(y>0)st.push(p-w);if(y<h-1)st.push(p+w)}
 for(let i=0;i<w*h;i++)if(!o[i]&&!seen[i])o[i]=4;
 return o}
function bilateral(src,w,h,rad,ss,sr){const o=new Uint8ClampedArray(src.length);const sp=[];for(let dy=-rad;dy<=rad;dy++)for(let dx=-rad;dx<=rad;dx++)sp.push([dx,dy,Math.exp(-(dx*dx+dy*dy)/(2*ss*ss))]);
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=(y*w+x)*4;let r=0,g=0,b=0,ws=0;for(const[dx,dy,wsp]of sp){const xx=x+dx,yy=y+dy;if(xx<0||yy<0||xx>=w||yy>=h)continue;const j=(yy*w+xx)*4;const d=(src[j]-src[i])**2+(src[j+1]-src[i+1])**2+(src[j+2]-src[i+2])**2;const wt=wsp*Math.exp(-d/(2*sr*sr));r+=src[j]*wt;g+=src[j+1]*wt;b+=src[j+2]*wt;ws+=wt}o[i]=r/ws;o[i+1]=g/ws;o[i+2]=b/ws;o[i+3]=255}return o}
function kmeans(px,k,rnd){ // px: array of [L,a,b,r,g,bb]
 const C=[];for(let i=0;i<k;i++)C.push(px[Math.floor(rnd()*px.length)].slice());const A=new Int32Array(px.length);
 for(let it=0;it<12;it++){const S=C.map(()=>[0,0,0,0,0,0,0]);for(let i=0;i<px.length;i++){let bd=1e9,bi=0;for(let c=0;c<k;c++){const d=(px[i][0]-C[c][0])**2+(px[i][1]-C[c][1])**2+(px[i][2]-C[c][2])**2;if(d<bd){bd=d;bi=c}}A[i]=bi;const s=S[bi];for(let q=0;q<6;q++)s[q]+=px[i][q];s[6]++}
  for(let c=0;c<k;c++)if(S[c][6])for(let q=0;q<6;q++)C[c][q]=S[c][q]/S[c][6]}
 const cnt=new Array(k).fill(0);for(const a of A)cnt[a]++;return C.map((c,i)=>({lab:c.slice(0,3),rgb:c.slice(3,6).map(Math.round),n:cnt[i]})).filter(c=>c.n>0)}
function dp(pts,eps){if(pts.length<3)return pts;let md=0,mi=0;const a=pts[0],b=pts[pts.length-1];const dx=b[0]-a[0],dy=b[1]-a[1],l=Math.hypot(dx,dy)||1;for(let i=1;i<pts.length-1;i++){const d=Math.abs((pts[i][0]-a[0])*dy-(pts[i][1]-a[1])*dx)/l;if(d>md){md=d;mi=i}}
 if(md>eps){const L=dp(pts.slice(0,mi+1),eps),R=dp(pts.slice(mi),eps);return L.slice(0,-1).concat(R)}return[a,b]}
function chaikin(p,n){for(let k=0;k<n;k++){const o=[p[0]];for(let i=0;i<p.length-1;i++){o.push([.75*p[i][0]+.25*p[i+1][0],.75*p[i][1]+.25*p[i+1][1]],[.25*p[i][0]+.75*p[i+1][0],.25*p[i][1]+.75*p[i+1][1]])}o.push(p[p.length-1]);p=o}return p}
function contours(bin,w,h){ // marching squares on binary grid -> chained polylines
 const segs=new Map();const key=(x,y)=>x*4096+y;const add=(a,b)=>{const ka=key(a[0]*2,a[1]*2),kb=key(b[0]*2,b[1]*2);if(!segs.has(ka))segs.set(ka,[]);if(!segs.has(kb))segs.set(kb,[]);segs.get(ka).push(b);segs.get(kb).push(a)};
 for(let y=0;y<h-1;y++)for(let x=0;x<w-1;x++){const c=(bin[y*w+x]?8:0)|(bin[y*w+x+1]?4:0)|(bin[(y+1)*w+x+1]?2:0)|(bin[(y+1)*w+x]?1:0);if(c===0||c===15)continue;
  const T=[x+.5,y],R=[x+1,y+.5],B=[x+.5,y+1],Lf=[x,y+.5];
  const E={1:[[Lf,B]],2:[[B,R]],3:[[Lf,R]],4:[[T,R]],5:[[Lf,T],[B,R]],6:[[T,B]],7:[[Lf,T]],8:[[Lf,T]],9:[[T,B]],10:[[Lf,B],[T,R]],11:[[T,R]],12:[[Lf,R]],13:[[B,R]],14:[[Lf,B]]}[c];for(const[a,b]of E)add(a,b)}
 const used=new Set();const out=[];const k2=p=>key(p[0]*2,p[1]*2);
 for(const[k0,nb]of segs){if(used.has(k0))continue;// start at endpoint-ish: just walk
  const start=[Math.floor(k0/4096)/2,(k0%4096)/2];let cur=start,line=[start];used.add(k0);let go=true;
  while(go){go=false;const nbs=segs.get(k2(cur))||[];for(const n of nbs){const kn=k2(n);if(!used.has(kn)){used.add(kn);line.push(n);cur=n;go=true;break}}}
  if(line.length>4)out.push(line)}
 return out}
export async function run(url,P=PRESETS.balanced,opt={}){
 const T0=performance.now();const img=(typeof url==='string')?await loadImg(url):url;const Wc=(opt&&opt.workW)||720;
 // 1. orientation-aware decode via canvas, working copy
 let sc=Math.min(1,1800/Math.max((img.naturalWidth||img.width),(img.naturalHeight||img.height)));let full=cv(Math.round((img.naturalWidth||img.width)*sc),Math.round((img.naturalHeight||img.height)*sc));full.getContext('2d').drawImage(img,0,0,full.width,full.height);
 const original=cv((img.naturalWidth||img.width),(img.naturalHeight||img.height));original.getContext('2d').drawImage(img,0,0);let orientedOriginal=original;
 // 2. segment full -> subject bbox -> crop with margin
 {const rot=(c,q)=>{const o=q%2?cv(c.height,c.width):cv(c.width,c.height);const g=o.getContext('2d');g.translate(o.width/2,o.height/2);g.rotate(q*Math.PI/2);g.drawImage(c,-c.width/2,-c.height/2);return o};
 let best=null;for(const q of[0,1,3,2]){const t=q?rot(full,q):full;const r=window.FL.detect(t);if(r.faceLandmarks&&r.faceLandmarks[0]){const L=r.faceLandmarks[0];const xs=L.map(p=>p.x),ys=L.map(p=>p.y);const sz=(Math.max(...xs)-Math.min(...xs))*(Math.max(...ys)-Math.min(...ys));if(q===0&&sz>0.003){best=null;break}if(!best||sz>best.sz)best={q,sz,t}}}
 if(best){full=best.t;orientedOriginal=rot(original,best.q)}}
 let s0=segment(full);let m0=new Uint8Array(s0.w*s0.h);for(let i=0;i<m0.length;i++)m0[i]=s0.m[i]?1:0;const c0=cleanMask(m0,s0.w,s0.h);let bb=bboxOf(c0,s0.w,s0.h);
 const mw=bb.x1-bb.x0,mh=bb.y1-bb.y0,mg=0.08*Math.max(mw,mh);let x0=Math.max(0,bb.x0-mg),y0=Math.max(0,bb.y0-mg),x1=Math.min(full.width,bb.x1+mg),y1=Math.min(full.height,bb.y1+mg);
 const fr0=window.FL.detect(full);let fbox=null;const toBox=(L,ox,oy,sx,sy)=>{const xs=L.map(p=>ox+p.x*sx),ys=L.map(p=>oy+p.y*sy);return{x0:Math.min(...xs),x1:Math.max(...xs),y0:Math.min(...ys),y1:Math.max(...ys)}};let whole=false;
 if(fr0.faceLandmarks&&fr0.faceLandmarks[0])fbox=toBox(fr0.faceLandmarks[0],0,0,full.width,full.height);
 if(!fbox){const bw=x1-x0,bh=y1-y0;const regs=[[x0,y0,bw,bh],[x0,y0,bw,bh*0.4],[x0,y0,bw*0.6,bh*0.4],[x0+bw*0.4,y0,bw*0.6,bh*0.4],[x0+bw*0.2,y0,bw*0.6,bh*0.3]];
  for(const[rx,ry,rw,rh]of regs){const k=Math.min(8,1100/rw);const tc=cv(Math.round(rw*k),Math.round(rh*k));tc.getContext('2d').drawImage(full,rx,ry,rw,rh,0,0,tc.width,tc.height);const tr=window.FL.detect(tc);if(tr.faceLandmarks&&tr.faceLandmarks[0]){fbox=toBox(tr.faceLandmarks[0],rx,ry,rw,rh);break}}}
 if(fbox){const fw=fbox.x1-fbox.x0,fcx=(fbox.x0+fbox.x1)/2;
  if(fw/(x1-x0)<0.26){x0=Math.max(0,fcx-1.9*fw);x1=Math.min(full.width,fcx+1.9*fw);y0=Math.max(0,fbox.y0-1.0*fw);y1=Math.min(full.height,fbox.y1+2.4*fw)}}
 else{const area=c0.reduce((q,v)=>q+(v?1:0),0)/c0.length;if(area<0.5){whole=true;x0=0;y0=0;x1=full.width;y1=full.height}}
 const cw=x1-x0,ch=y1-y0;const H=Math.round(Wc*ch/cw);const crop=cv(Wc,H);const cx=crop.getContext('2d');cx.imageSmoothingQuality='high';cx.drawImage(full,x0,y0,cw,ch,0,0,Wc,H);
 // 3. masks on crop
 const s1=segment(crop);const cls0=new Uint8Array(Wc*H);if(s1.w!==Wc||s1.h!==H){const t=cv(s1.w,s1.h);/* resample nearest */for(let y=0;y<H;y++)for(let x=0;x<Wc;x++)cls0[y*Wc+x]=s1.m[Math.min(s1.h-1,(y*s1.h/H)|0)*s1.w+Math.min(s1.w-1,(x*s1.w/Wc)|0)]}else cls0.set(s1.m);
 const subj=new Uint8Array(Wc*H);for(let i=0;i<subj.length;i++)subj[i]=cls0[i]?1:0;const sj=cleanMask(subj,Wc,H);const cls=new Uint8Array(Wc*H);for(let i=0;i<cls.length;i++)cls[i]=sj[i]?(cls0[i]||4):0;
 if(whole){sj.fill(1);for(let i=0;i<cls.length;i++)cls[i]=cls0[i]||4}
 // class ids: 1 hair,2 bodySkin,3 faceSkin,4 clothes,5 accessories
 const imgd=cx.getImageData(0,0,Wc,H).data;
 // 4. landmarks
 const lr=window.FL.detect(crop);const lmAll=(lr.faceLandmarks||[]).map(L=>L.map(p=>[p.x*Wc,p.y*H])).filter(L=>{const xs=L.map(p=>p[0]);return Math.max(...xs)-Math.min(...xs)>0.07*Wc});const lm=lr.faceLandmarks&&lr.faceLandmarks[0]?lr.faceLandmarks[0].map(p=>[p.x*Wc,p.y*H]):null;
 // 5. smoothed S
 const rad=Math.max(2,Math.round(P.smooth*Wc*1.3));const S=bilateral(imgd,Wc,H,rad,rad*0.7,22);
 const sm2=cv(Wc,H);{const id=new ImageData(S,Wc,H);sm2.getContext('2d').putImageData(id,0,0)}
 // 6. palette
 const rnd=rng(12345);const px=[];for(let i=0;i<Wc*H;i+=3)if(cls[i]){const j=i*4;px.push([...lab(S[j],S[j+1],S[j+2]),S[j],S[j+1],S[j+2]])}
 for(let i=0;i<Wc*H;i+=1)if(cls[i]===3||cls[i]===5){const j=i*4;px.push([...lab(S[j],S[j+1],S[j+2]),S[j],S[j+1],S[j+2]]);if((i&3)===0)px.push([...lab(S[j],S[j+1],S[j+2]),S[j],S[j+1],S[j+2]])}
 let pal=kmeans(px,P.k,rnd);
 const nearest=(r,g,b)=>{const l=lab(r,g,b);let bd=1e9,bi=0;for(let i=0;i<pal.length;i++){const d=(l[0]-pal[i].lab[0])**2+(l[1]-pal[i].lab[1])**2+(l[2]-pal[i].lab[2])**2;if(d<bd){bd=d;bi=i}}return pal[bi].rgb};
 const colAtS=(x,y)=>{x=Math.max(0,Math.min(Wc-1,x|0));y=Math.max(0,Math.min(H-1,y|0));const j=(y*Wc+x)*4;const q=nearest(S[j],S[j+1],S[j+2]);const k=cls[y*Wc+x];
  // v6: no invented colour. Skin keeps the photo's own colour; the chart palette only pulls a little,
  // and if that pull moves the colour too far from what the photo has here, the photo's colour wins.
  const m=k===1?0.82:(k===2||k===3?0.85:0.55);
  const sx=S[j],sy=S[j+1],sz=S[j+2];
  let r=q[0]*(1-m)+sx*m,g=q[1]*(1-m)+sy*m,b=q[2]*(1-m)+sz*m;
  const l1=lab(r,g,b),l2=lab(sx,sy,sz);
  if(Math.sqrt((l1[0]-l2[0])**2+(l1[1]-l2[1])**2+(l1[2]-l2[2])**2)>9){r=sx;g=sy;b=sz}
  return[r,g,b]};
 // 7. direction field
 const Lm=new Float32Array(Wc*H);for(let i=0;i<Wc*H;i++)Lm[i]=.299*S[i*4]+.587*S[i*4+1]+.114*S[i*4+2];
 const gauss=(a,sg)=>{const r=Math.ceil(sg*2.5),k=[];let t=0;for(let i=-r;i<=r;i++){const v=Math.exp(-i*i/(2*sg*sg));k.push(v);t+=v}const tmp=new Float32Array(a.length),o=new Float32Array(a.length);
  for(let y=0;y<H;y++)for(let x=0;x<Wc;x++){let s=0;for(let i=-r;i<=r;i++){const xx=Math.min(Wc-1,Math.max(0,x+i));s+=a[y*Wc+xx]*k[i+r]}tmp[y*Wc+x]=s/t}
  for(let y=0;y<H;y++)for(let x=0;x<Wc;x++){let s=0;for(let i=-r;i<=r;i++){const yy=Math.min(H-1,Math.max(0,y+i));s+=tmp[yy*Wc+x]*k[i+r]}o[y*Wc+x]=s/t}return o};
 const Jxx=new Float32Array(Wc*H),Jxy=new Float32Array(Wc*H),Jyy=new Float32Array(Wc*H);
 for(let y=1;y<H-1;y++)for(let x=1;x<Wc-1;x++){const i=y*Wc+x;const gx=(Lm[i+1]-Lm[i-1])/2,gy=(Lm[i+Wc]-Lm[i-Wc])/2;Jxx[i]=gx*gx;Jxy[i]=gx*gy;Jyy[i]=gy*gy}
 const sg1=P.sig*Wc;const A=gauss(Jxx,sg1),B=gauss(Jxy,sg1),Cc=gauss(Jyy,sg1);
 const c2=new Float32Array(Wc*H),s2=new Float32Array(Wc*H),coh=new Float32Array(Wc*H);
 // distance to mask edge gradient for priors (cheap: blurred subject mask)
 const dm=gauss(Float32Array.from(sj,v=>v?1:0),0.03*Wc);
 for(let i=0;i<Wc*H;i++){const th=0.5*Math.atan2(2*B[i],A[i]-Cc[i]);// gradient direction angle; tangent = +90deg
  const tr=A[i]+Cc[i]+1e-6,df=Math.hypot(A[i]-Cc[i],2*B[i]);coh[i]=df/tr;let tan=th+Math.PI/2;
  // prior: tangent of iso-distance lines of the blurred mask
  const x=i%Wc,y=(i/Wc)|0;const px_=x<Wc-1&&x>0?(dm[i+1]-dm[i-1]):0,py_=y<H-1&&y>0?(dm[i+Wc]-dm[i-Wc]):0;let pr=Math.atan2(py_,px_)+Math.PI/2;if(Math.hypot(px_,py_)<1e-4)pr=Math.PI/2;
  const cl=cls[i];const lowW=Math.max(0,Math.min(1,(0.3-coh[i])/0.3));let prior=(cl===4||cl===0)?Math.PI/2:pr;
  const cs=Math.cos(2*tan)*(1-lowW)+Math.cos(2*prior)*lowW,sn=Math.sin(2*tan)*(1-lowW)+Math.sin(2*prior)*lowW;c2[i]=cs;s2[i]=sn}
 const sg2=0.01*Wc;const C2=gauss(c2,sg2),S2=gauss(s2,sg2);const theta=new Float32Array(Wc*H);for(let i=0;i<Wc*H;i++)theta[i]=0.5*Math.atan2(S2[i],C2[i]);
 // 8. stitch planning
 const faceGroups=[];let activeFaceGroup=-1;
 const stitches=[];// {layer,x1,y1,x2,y2,r,g,b,w}
 let fadeInfo=null;let lastDIO=0;
 const s=P.s*Wc,Ls=P.L*Wc;
 let curMap=null;let TH=theta;const inReg=(x,y,set)=>{x|=0;y|=0;if(x<0||y<0||x>=Wc||y>=H)return false;return set((curMap||cls)[y*Wc+x])};
 function streamFill(set,spacing,maxLen,minLen,layer,wmul,lenF,rr,order){
  const occ=new Uint8Array(Math.ceil(Wc/(spacing*.8))*Math.ceil(H/(spacing*.8))+8);const cs=spacing*.8,cw_=Math.ceil(Wc/cs);
  const seeds=[];for(let y=0;y<H;y+=spacing*0.9)for(let x=0;x<Wc;x+=spacing*0.9){const sx=x+(rr()-.5)*spacing,sy=y+(rr()-.5)*spacing;if(inReg(sx,sy,set))seeds.push([sx,sy])}
  for(let i=seeds.length-1;i>0;i--){const j=(rr()*(i+1))|0;[seeds[i],seeds[j]]=[seeds[j],seeds[i]]}
  const step=Math.max(0.8,spacing*0.5);const made=[];
  for(const[sx,sy]of seeds){const ck=((sy/cs)|0)*cw_+((sx/cs)|0);if(occ[ck])continue;
   const dir=sgn=>{const pts=[];let x=sx,y=sy,pt=null,tot=0,turn=0;while(tot<maxLen/2){const i=(y|0)*Wc+(x|0);if(x<1||y<1||x>=Wc-1||y>=H-1)break;let a=TH[i];let dx=Math.cos(a),dy=Math.sin(a);if(pt&&dx*pt[0]+dy*pt[1]<0){dx=-dx;dy=-dy}if(!pt&&sgn<0){dx=-dx;dy=-dy}
     if(pt){const cr=Math.acos(Math.max(-1,Math.min(1,dx*pt[0]+dy*pt[1])));turn+=cr;if(turn>1.05)break}
     x+=dx*step*(1);y+=dy*step;pt=[dx,dy];tot+=step;if(!inReg(x,y,set))break;const k2=((y/cs)|0)*cw_+((x/cs)|0);if(occ[k2]&&pts.length>2)break;pts.push([x,y])}return pts};
   const a=dir(1),b=dir(-1);const line=b.reverse().concat([[sx,sy]],a);if(line.length*step<minLen)continue;
   for(const p of line)occ[((p[1]/cs)|0)*cw_+((p[0]/cs)|0)]=1;made.push(line)}
  return made}
 function emit(lines,layer,wmul,lenF,rr,colFn,shade,o){o=o||{};const wA=o.wAbs||(s*0.8*wmul);const lenA=o.lenAbs||Ls*lenF;const minL=o.minLen||wA*4;const band=o.band;
  for(const line of lines){let target=lenA*(0.8+rr()*.4);let seg=[line[0]];let d=0;let lastIdx=-1;
   for(let i=1;i<line.length;i++){d+=Math.hypot(line[i][0]-line[i-1][0],line[i][1]-line[i-1][1]);seg.push(line[i]);if(d>=target||i===line.length-1){
     if(d<minL&&lastIdx>=0){const pv=stitches[lastIdx];for(let q=1;q<seg.length;q++)pv.pts.push(seg[q]);seg=[seg[seg.length-1]];d=0;continue}
     if(d>=minL*0.999||d>1.2*wA){const mid=seg[(seg.length/2)|0];const c=colFn(mid[0],mid[1]);const k=1+(rr()-.5)*0.06;stitches.push({faceGroup:activeFaceGroup,layer,band,pts:seg,cx:mid[0],cy:mid[1],r:Math.min(255,c[0]*k),g:Math.min(255,c[1]*k),b:Math.min(255,c[2]*k),w:wA});lastIdx=stitches.length-1}
     seg=[line[i]];d=0;target=lenA*(0.8+rr()*.4)}}}}
 const rr=rng(777);
 // Layer 1: hair underlay (dark base), skin, clothes, accessories
 const hairU=streamFill(c=>c===1,s*1.1,Wc*0.05,s*2,1,1,1,rr);emit(hairU,1,1.1,1,rr,(x,y)=>{const c=colAtS(x,y);return c.map(v=>v*0.82)});
 // 7b. tatami fill (experimental, B): parallel rows at a fixed angle, stitch length capped (~3 mm at 9 cm), brick-staggered, laid under the flow strokes
 if(opt.tatami){const th=35*Math.PI/180,cu=Math.cos(th),su=Math.sin(th),sp=s*1.7,maxL=0.034*Wc,diag=Math.hypot(Wc,H);let row=0;
  for(let v=-diag/2;v<diag/2;v+=sp,row++){let run=null;const flush=()=>{if(!run)return;let u0=run.a,u1=run.b;let off=((row*0.37)%1)*maxL;let a=u0;let first=true;while(a<u1-1){let e=first?Math.min(u1,a+Math.max(4,maxL-off)):Math.min(u1,a+maxL);first=false;if(e-a>2){const mx=(a+e)/2;const cx=Wc/2+mx*cu-v*su,cy=H/2+mx*su+v*cu;const c=colAtS(cx,cy);const k=0.86;stitches.push({layer:1,under:true,pts:[[Wc/2+a*cu-v*su,H/2+a*su+v*cu],[Wc/2+e*cu-v*su,H/2+e*su+v*cu]],r:c[0]*k,g:c[1]*k,b:c[2]*k,w:sp*1.05})}a=e}run=null};
   for(let u=-diag/2;u<diag/2;u+=1.5){const x=Wc/2+u*cu-v*su,y=H/2+u*su+v*cu;const ok=x>=2&&y>=2&&x<Wc-2&&y<H-2&&cls[(y|0)*Wc+(x|0)]>0;if(ok){if(!run)run={a:u,b:u};else run.b=u}else flush()}flush()}}
  emit(streamFill(c=>c===2,s*0.95,Wc*0.05,s*2,1,1,1,rr),1,1,1,rr,colAtS);
 emit(streamFill(c=>c===4||c===5,s,Wc*0.06,s*2,1,1,1,rr),1,1,1,rr,colAtS);
 // second sparser pass to close gaps
 for(const set of[c=>c===2,c=>c===4||c===5]){const fc=set(3);emit(streamFill(set,s*(fc?1.1:1.8),Wc*0.04,s*1.5,1,1,1,rr),1,fc?0.7:0.9,fc?0.5:0.9,rr,colAtS)}

 // ---- v3 PATH: face from tones (prepareFace, toneBands, fineZones, checkLandmarks live in face.js) ----
 const faceInfoLog=[]; const toneDebug=new Uint8Array(Wc*H).fill(255);
 const FLc=window.FaceLandmarker;
 const faceRegion=(reg)=>{
  const {mask,dIO}=reg;const N=Wc*H;lastDIO=dIO;
  const light=opt.originalFace?prepareFaceFromOriginal(orientedOriginal,[x0*orientedOriginal.width/full.width,y0*orientedOriginal.height/full.height,cw*orientedOriginal.width/full.width,ch*orientedOriginal.height/full.height],mask,Wc,H,dIO,{lab,bilateral,cv}):prepareFace(imgd,mask,Wc,H,dIO,{lab,bilateral});
  const band=bandsFromL(light,mask,Wc,H,[0.08,0.22,0.38,0.55,0.72,0.88]);const NB=7;
  const zones=fineZones(reg.zones,band,mask,Wc,H,dIO);
  if(opt.zoneBands&&zones){ // experiment: own tone bands inside eye/mouth zones from lightly smoothed raw L (not the heavy-smoothed face L)
   const Lr=new Float32Array(N);for(let i=0;i<N;i++){const j=i*4;Lr[i]=lab(imgd[j],imgd[j+1],imgd[j+2])[0]*2.55}
   const Ls2=new Float32Array(N);for(let y=1;y<H-1;y++)for(let x=1;x<Wc-1;x++){let a=0;for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++)a+=Lr[(y+dy)*Wc+x+dx];Ls2[y*Wc+x]=a/9}
   const v=[];for(let i=0;i<N;i++)if(mask[i]&&zones[i])v.push(Ls2[i]);
   if(v.length>200){v.sort((a,b)=>a-b);const th=[0.15,0.35,0.6,0.85].map(q=>v[Math.floor(q*v.length)]);
    for(let i=0;i<N;i++)if(mask[i]&&zones[i]){let b=0;for(const t of th)if(Ls2[i]>t)b++;band[i]=b}}}
  const ci=cleanIslands(band,mask,Wc,H,(0.05*dIO)**2,zones);
  for(let i=0;i<N;i++)if(mask[i])toneDebug[i]=band[i];
  // direction: calm curves from the nose outward blended with the image direction (no circles on the cheek)
  const thF=Float32Array.from(theta);const cx=reg.nose?reg.nose[0]:reg.center[0],cy=reg.nose?reg.nose[1]:reg.center[1];
  for(let i=0;i<N;i++)if(mask[i]){const x=i%Wc,y=(i/Wc)|0;const a=Math.atan2(y-cy,x-cx);const t=theta[i];const vx=0.42*Math.cos(2*t)+0.58*Math.cos(2*a),vy=0.42*Math.sin(2*t)+0.58*Math.sin(2*a);thF[i]=0.5*Math.atan2(vy,vx)}
  // v6: calm the direction field inside the face so neighbours stay parallel (no brush-stroke criss-cross)
  {const c2f=new Float32Array(N),s2f=new Float32Array(N);for(let i=0;i<N;i++){c2f[i]=Math.cos(2*thF[i]);s2f[i]=Math.sin(2*thF[i])}
   const sgF=0.02*Wc;const Cg=gauss(c2f,sgF),Sg=gauss(s2f,sgF);for(let i=0;i<N;i++)if(mask[i])thF[i]=0.5*Math.atan2(Sg[i],Cg[i])}
  // fineZones + stitching
  const spacing=Math.max(1.05,0.019*dIO),maxLen=0.14*dIO,minLen=0.05*dIO;
  const wTh=Math.max(1.0,0.0115*dIO),wZone=Math.max(0.9,0.0090*dIO); // v6 thread width: about half the old 1.3*spacing
  const bm=new Uint8Array(N);
  const colHard=(x,y)=>{x=Math.max(0,Math.min(Wc-1,x|0));y=Math.max(0,Math.min(H-1,y|0));const j=(y*Wc+x)*4;const q=nearest(imgd[j],imgd[j+1],imgd[j+2]);return[q[0]*0.1+imgd[j]*0.9,q[1]*0.1+imgd[j+1]*0.9,q[2]*0.1+imgd[j+2]*0.9]};
  TH=thF;
  for(let b=NB-1;b>=0;b--){activeFaceGroup=faceGroups.length;faceGroups.push({band:b});bm.fill(0);let n=0;for(let i=0;i<N;i++)if(mask[i]&&band[i]===b){bm[i]=10+b;n++}if(!n)continue;curMap=bm;
   const lines=streamFill(c=>c===10+b,spacing,maxLen,minLen,1,1,1,rr);
   emit(lines,1,1,1,rr,colAtS,null,{wAbs:wTh,lenAbs:maxLen*0.95,minLen:wTh*4,band:b})}
  for(let b=NB-1;b>=0;b--){activeFaceGroup=faceGroups.length-1-b;bm.fill(0);let n=0;for(let i=0;i<N;i++)if(mask[i]&&zones[i]&&band[i]===b){bm[i]=10+b;n++}if(!n)continue;curMap=bm;
   const F=opt.eyeFine||2,fS=Math.sqrt(F);const n0=stitches.length;const lines=streamFill(c=>c===10+b,spacing/fS,maxLen/fS,minLen/fS,1,1,1,rr);
   emit(lines,1,1,1,rr,colAtS,null,{wAbs:wZone,lenAbs:Math.max(wZone*4.2,maxLen*0.95/fS),minLen:wZone*4,band:b});
   if(opt.eyeFine)for(let q=n0;q<stitches.length;q++)stitches[q].zone=true}
  activeFaceGroup=-1;TH=theta;curMap=null;
  faceInfoLog.push({dIO,landmarksTrusted:!!reg.zones,merged:ci.merged,keptDark:ci.kept,spacing,maxLen});
 };
 {const N=Wc*H;const fm=new Uint8Array(N);for(let i=0;i<N;i++)fm[i]=(cls[i]===3||cls[i]===5)?1:0;const used=new Uint8Array(N);
  for(const L of lmAll){const chk=checkLandmarks(L,FLc,cls,Wc,H,cv);if(!chk.ok){faceInfoLog.push({landmarksTrusted:false,rejected:true,frac:chk.frac,ratio:chk.ratio});continue}
   const [x0,y0,x1,y1]=chk.box;const pad=0.1*(x1-x0);const m=new Uint8Array(N);let any=0;
   for(let y=Math.max(0,(y0-pad)|0);y<Math.min(H,y1+pad);y++)for(let x=Math.max(0,(x0-pad)|0);x<Math.min(Wc,x1+pad);x++){const i=y*Wc+x;if(fm[i]&&!used[i]){m[i]=1;used[i]=1;any++}}
   if(any<200)continue;
   faceRegion({mask:m,dIO:chk.dIO,zones:zonesFromPoints(L,FLc,Wc,H,cv),nose:chk.nose,center:[(x0+x1)/2,(y0+y1)/2]})}
  const left=new Uint8Array(N);for(let i=0;i<N;i++)left[i]=(fm[i]&&!used[i])?1:0;
  const {lab:cl,comps}=compsOf(left,Wc,H,0.0015*N);
  for(const c of comps){const m=new Uint8Array(N);for(let i=0;i<N;i++)if(cl[i]===c.id)m[i]=1;const fw=c.bbox[2]-c.bbox[0];
   faceRegion({mask:m,dIO:Math.max(12,0.4*fw),zones:null,nose:null,center:[(c.bbox[0]+c.bbox[2])/2,(c.bbox[1]+c.bbox[3])/2]})}
 }
 // Layer 2: hair streamlines dark->light
 const hl=streamFill(c=>c===1,P.hairSp*Wc,P.hairMax*Wc,0.015*Wc,2,1,1,rr);
 const lumOf=l=>{const c=colAtS(l[(l.length/2)|0][0],l[(l.length/2)|0][1]);return c[0]*.3+c[1]*.59+c[2]*.11};hl.sort((a,b)=>lumOf(a)-lumOf(b));emit(hl,2,1,1.5,rr,colAtS);
 {const sp=0.011*Wc;let hs=0,hn=0;for(let y=0;y<H;y+=4)for(let x=0;x<Wc;x+=4)if(cls[y*Wc+x]===1){const c=colAtS(x,y);hs+=c[0]*.3+c[1]*.59+c[2]*.11;hn++}const mean=hs/Math.max(1,hn);
  for(let y=sp;y<H-sp;y+=sp*0.9)for(let x=sp;x<Wc-sp;x+=sp*0.9){const px=x+(rr()-.5)*sp,py=y+(rr()-.5)*sp;if(cls[(py|0)*Wc+(px|0)]!==1)continue;const c=colAtS(px,py);const l=c[0]*.3+c[1]*.59+c[2]*.11;const k=Math.max(0.72,Math.min(1.35,1+0.55*(l-mean)/Math.max(30,mean)));const a0=rr()*6.28,r0=sp*(0.5+rr()*0.5),pts=[];for(let t=0;t<5;t++){const an=a0+t*0.7;pts.push([px+Math.cos(an)*r0*(t/4),py+Math.sin(an)*r0*(t/4)])}
   if(pts.every(q=>cls[(q[1]|0)*Wc+(q[0]|0)]===1))stitches.push({layer:2,pts,r:Math.max(0,Math.min(255,c[0]*k)),g:Math.max(0,Math.min(255,c[1]*k)),b:Math.max(0,Math.min(255,c[2]*k)),w:0.0042*Wc})}}
 // Layer 3: outlines from mask boundaries
 const dark=(x,y)=>{const c=colAtS(x,y);return c.map(v=>v*0.45)};
 const outl=[];const addOut=(bin,minL,soft)=>{const bl=bin;for(const ln of contours(bl,Wc,H)){let p=dp(ln,0.003*Wc);p=chaikin(p,2);let L=0;for(let i=1;i<p.length;i++)L+=Math.hypot(p[i][0]-p[i-1][0],p[i][1]-p[i-1][1]);if(L<(minL||0.03)*Wc)continue;p.soft=soft;outl.push(p)}};
 const smoothBin=(f)=>{const a=Float32Array.from({length:Wc*H},(_, i)=>f(cls[i])?1:0);const g=gauss(a,1.5);return Uint8Array.from(g,v=>v>0.5?1:0)};
 if(opt.outline)addOut(smoothBin(c=>c>0),0.1); // v6: off by default; the silhouette now comes from tones too // v6: the face-skin contour is gone (it was drawing the glasses frame as a thin line)
 for(const p of outl){const cp=[];for(let i=0;i<p.length;i++)cp.push(p[i]);const segsz=Ls*2;let d=0,seg=[p[0]];for(let i=1;i<p.length;i++){seg.push(p[i]);d+=Math.hypot(p[i][0]-p[i-1][0],p[i][1]-p[i-1][1]);if(d>segsz||i===p.length-1){const m=seg[(seg.length/2)|0];const c0=dark(m[0],m[1]);const c=p.soft?c0.map(v=>v*1.55):c0;stitches.push({layer:3,pts:seg,r:c[0],g:c[1],b:c[2],w:P.outW*Wc*(p.soft?0.55:1)});seg=[p[i]];d=0}}}
 // Layer 4 removed (v3 PATH): the face is stitched from tones, no line is drawn from landmark points.
 // 8a. soft border fade (experimental, D): where the stitched subject runs into the photo edge, thin the stitches out so the thread fades into the knit instead of a hard rectangle
 if(opt.fade){const xs=[],ys=[];for(const st of stitches)for(const p of st.pts){xs.push(p[0]);ys.push(p[1])}xs.sort((a,b)=>a-b);ys.sort((a,b)=>a-b);const q=(a,f)=>a[Math.min(a.length-1,Math.max(0,Math.floor(f*a.length)))];const x0=q(xs,0.01),x1=q(xs,0.99),y0=q(ys,0.01),y1=q(ys,0.995);
  const m=0.035,on=[y1>H*(1-m),y0<H*m,x0<Wc*m,x1>Wc*(1-m)];const band=0.10*Math.min(x1-x0,y1-y0);fadeInfo={on,x0,x1,y0,y1,band};console.log('FADE',JSON.stringify(on),Math.round(x0),Math.round(x1),Math.round(y0),Math.round(y1),Wc,H);
  const sm=t=>{t=Math.max(0,Math.min(1,t));return t*t*(3-2*t)};let seed=12345;const rnd=()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296};
  const keep=st=>{if((st.faceGroup??-1)>=0)return true;let mx=0,my=0;for(const p of st.pts){mx+=p[0];my+=p[1]}mx/=st.pts.length;my/=st.pts.length;let k=1;if(on[0])k=Math.min(k,sm((y1-my)/band));if(on[1])k=Math.min(k,sm((my-y0)/band));if(on[2])k=Math.min(k,sm((mx-x0)/band));if(on[3])k=Math.min(k,sm((x1-mx)/band));return rnd()<k};
  const kept=stitches.filter(keep);stitches.length=0;for(const q of kept)stitches.push(q);}
 // 8b. thread palette (experimental): snap every stitch colour to K chart thread colours (k-means, weighted by stitch width)
 let threadPalette=null;
 if(opt.palette>1){const K=opt.palette;const src=stitches.filter(q=>q.layer<=3);const smp=src.length>6000?src.filter((_,i)=>i%Math.ceil(src.length/6000)===0):src;
  let cen=[];const d2=(a,b)=>(a[0]-b[0])**2+(a[1]-b[1])**2+(a[2]-b[2])**2;
  cen.push([smp[0].r,smp[0].g,smp[0].b]);while(cen.length<K){let best=null,bd=-1;for(const q of smp){const v=[q.r,q.g,q.b];let m=1e18;for(const c of cen)m=Math.min(m,d2(v,c));if(m>bd){bd=m;best=v}}cen.push(best)}
  for(let it=0;it<8;it++){const sum=cen.map(()=>[0,0,0,0]);for(const q of smp){const v=[q.r,q.g,q.b];let bi=0,bd=1e18;cen.forEach((c,i)=>{const d=d2(v,c);if(d<bd){bd=d;bi=i}});const w=q.w||1;sum[bi][0]+=v[0]*w;sum[bi][1]+=v[1]*w;sum[bi][2]+=v[2]*w;sum[bi][3]+=w}cen=cen.map((c,i)=>sum[i][3]?[sum[i][0]/sum[i][3],sum[i][1]/sum[i][3],sum[i][2]/sum[i][3]]:c)}
  const cnt=cen.map(()=>0);for(const q of stitches){if(q.layer>3||q.zone)continue;const v=[q.r,q.g,q.b];let bi=0,bd=1e18;cen.forEach((c,i)=>{const d=d2(v,c);if(d<bd){bd=d;bi=i}});const dl=lab(q.r,q.g,q.b),dc=lab(cen[bi][0],cen[bi][1],cen[bi][2]);const dE=Math.sqrt((dl[0]-dc[0])**2+(dl[1]-dc[1])**2+(dl[2]-dc[2])**2);if(dE>8){continue}q.r=cen[bi][0];q.g=cen[bi][1];q.b=cen[bi][2];q.pal=bi;cnt[bi]++}
  const hx=c=>'#'+c.map(x=>Math.round(x).toString(16).padStart(2,'0')).join('');
  threadPalette=cen.map((c,i)=>({code:'T'+String(i+1).padStart(2,'0'),hex:hx(c),stitches:cnt[i]})).filter(p=>p.stitches>0).sort((a,b)=>b.stitches-a.stitches);}
 // 9. render
 const rs=opt.scale||1;
 // v6 thread renderer: blunt ends with a slight taper, and a thin highlight running along each stitch.
 // Stitches are batched by colour and width so 100k threads still draw fast.
 const render=(maxLayer,minLayer=1,bg=true)=>{const c=cv(Wc*rs,H*rs);const g=c.getContext('2d');if(!opt.transparent){g.fillStyle='#f3ebdf';g.fillRect(0,0,c.width,c.height);}g.lineCap='butt';g.lineJoin='round';
  const pathOf=(list)=>{const P=new Path2D();for(const st of list){const p=st.pts;P.moveTo(p[0][0]*rs,p[0][1]*rs);if(p.length===2)P.lineTo(p[1][0]*rs,p[1][1]*rs);else{for(let i=1;i<p.length-1;i++){const mx=(p[i][0]+p[i+1][0])/2,my=(p[i][1]+p[i+1][1])/2;P.quadraticCurveTo(p[i][0]*rs,p[i][1]*rs,mx*rs,my*rs)}P.lineTo(p[p.length-1][0]*rs,p[p.length-1][1]*rs)}}return P};
  const endPathOf=(list)=>{const P=new Path2D();for(const st of list){const p=st.pts;let L2=0;const seg=[];for(let i=1;i<p.length;i++){const d=Math.hypot(p[i][0]-p[i-1][0],p[i][1]-p[i-1][1]);seg.push(d);L2+=d}if(L2<3)continue;
    const cut=Math.min(0.22*L2,2.2*st.w);let acc=0;const head=[[p[0][0],p[0][1]]],tail=[[p[p.length-1][0],p[p.length-1][1]]];
    for(let i=1;i<p.length;i++){const d=seg[i-1];if(acc+d<=cut){head.push(p[i])}acc+=d}
    acc=0;for(let i=p.length-2;i>=0;i--){const d=seg[i];if(acc+d<=cut){tail.push(p[i])}acc+=d}
    for(const part of[head,tail]){if(part.length<2)continue;P.moveTo(part[0][0]*rs,part[0][1]*rs);for(let i=1;i<part.length;i++)P.lineTo(part[i][0]*rs,part[i][1]*rs)}}
   return P};
  for(const L of[1,2,3,4]){if(L>maxLayer)continue;
   for(const group of[-1,...(L===1?faceGroups.map((_,i)=>i):[])]){const list=stitches.filter(st=>st.layer===L&&(st.faceGroup??-1)===group);if(!list.length)continue;
    // shadow pass, batched
    g.strokeStyle=group>=0?'rgba(0,0,0,.12)':'rgba(0,0,0,.28)';g.lineWidth=Math.max(0.6,list[0].w*0.55)*rs;g.save();g.translate(0.35*rs,0.5*rs);g.stroke(pathOf(list));g.restore();
    // body + taper, batched by colour bucket and width bucket
    const buckets=new Map();
    for(const st of list){const key=((st.r>>3)<<10)|((st.g>>3)<<5)|(st.b>>3);const wk=Math.round(st.w*2)/2;const k=key+'|'+wk;let b=buckets.get(k);if(!b){b={r:0,g:0,b:0,w:wk,n:0,l:[]};buckets.set(k,b)}b.r+=st.r;b.g+=st.g;b.b+=st.b;b.n++;b.l.push(st)}
    for(const b of buckets.values()){const col=`rgb(${(b.r/b.n)|0},${(b.g/b.n)|0},${(b.b/b.n)|0})`;g.strokeStyle=col;g.lineWidth=Math.max(0.7,b.w)*rs;g.stroke(pathOf(b.l));
     g.strokeStyle=col;g.lineWidth=Math.max(0.55,b.w*0.55)*rs;g.stroke(endPathOf(b.l));
     const hl=v=>Math.min(255,v+(255-v)*0.16);g.strokeStyle=`rgba(${hl(b.r/b.n)|0},${hl(b.g/b.n)|0},${hl(b.b/b.n)|0},.5)`;g.lineWidth=Math.max(0.4,b.w*0.22)*rs;g.stroke(pathOf(b.l))}}
  }
  return c};
 // panels
 const panels={};panels.crop=crop;
 {const c=cv(Wc,H),g=c.getContext('2d'),id=g.createImageData(Wc,H);const colors=[[28,22,32],[62,47,60],[104,78,88],[145,111,119],[184,140,132],[214,175,155],[243,220,182]];for(let i=0;i<Wc*H;i++){const col=colors[toneDebug[i]]||[250,249,246];id.data.set([...col,255],i*4)}g.putImageData(id,0,0);panels.tones=c}
 {const c=cv(Wc,H);const g=c.getContext('2d');const id=g.createImageData(Wc,H);const colr=[[243,235,223],[90,60,40],[214,170,140],[236,200,170],[60,120,190],[160,60,160]];for(let i=0;i<Wc*H;i++){const q=colr[cls[i]];id.data.set([q[0],q[1],q[2],255],i*4)}g.putImageData(id,0,0);panels.masks=c}
 {const c=cv(Wc,H);const g=c.getContext('2d');g.drawImage(crop,0,0);if(lm){g.fillStyle='#0f0';for(const p of lm)g.fillRect(p[0]-1,p[1]-1,2,2)}panels.landmarks=c}
 panels.S=sm2;
 {const c=cv(Wc,60);const g=c.getContext('2d');let t=0;pal.forEach(p=>t+=p.n);let x=0;for(const p of pal){const w=Wc*p.n/t;g.fillStyle=`rgb(${p.rgb})`;g.fillRect(x,0,w,60);x+=w}panels.palette=c}
 {const c=cv(Wc,H);const g=c.getContext('2d');g.fillStyle='#fff';g.fillRect(0,0,Wc,H);for(let y=8;y<H;y+=16)for(let x=8;x<Wc;x+=16){if(!cls[y*Wc+x])continue;const a=theta[y*Wc+x],h=coh[y*Wc+x];g.strokeStyle=`hsl(${Math.min(1,h*2)*220},80%,40%)`;g.beginPath();g.moveTo(x-Math.cos(a)*6,y-Math.sin(a)*6);g.lineTo(x+Math.cos(a)*6,y+Math.sin(a)*6);g.stroke()}panels.direction=c}
 panels.L1=render(1);panels.L12=render(2);panels.L123=render(3);panels.final=render(4);
 // stats
 // v6 4.2: coverage is measured inside the person, without the band the fade deliberately thins out.
 const covRuns=(()=>{const c=cv(Wc,H);const g=c.getContext('2d');g.fillStyle='#000';g.fillRect(0,0,Wc,H);g.strokeStyle='#fff';g.lineCap='butt';g.lineJoin='round';for(const st of stitches){if(st.layer>3)continue;g.lineWidth=st.w;g.beginPath();const p=st.pts;g.moveTo(p[0][0],p[0][1]);for(let i=1;i<p.length;i++)g.lineTo(p[i][0],p[i][1]);g.stroke()}const d=g.getImageData(0,0,Wc,H).data;let n=0,t=0,nr=0,tr=0;
  for(let i=0;i<Wc*H;i++){if(!sj[i])continue;tr++;if(d[i*4]>128)nr++;const x=i%Wc,y=(i/Wc)|0;let edge=false;
   if(fadeInfo){const f=fadeInfo;if((f.on[0]&&y>f.y1-f.band)||(f.on[1]&&y<f.y0+f.band)||(f.on[2]&&x<f.x0+f.band)||(f.on[3]&&x>f.x1-f.band))edge=true}
   if(edge)continue;t++;if(d[i*4]>128)n++}
  return{n,t,nr,tr}})();const fadedFrac=covRuns.tr?(covRuns.tr-covRuns.t)/covRuns.tr:0;
 const cov=covRuns.t?covRuns.n/covRuns.t:0;const covRaw=covRuns.tr?covRuns.nr/covRuns.tr:0;
 const facesInfo=(()=>{const FLc=window.FaceLandmarker;const idxs=n=>Array.from(new Set(FLc[n].flatMap(c=>[c.start,c.end])));const bxOf=(L,ids)=>{const xs=ids.map(i=>L[i][0]),ys=ids.map(i=>L[i][1]);return[Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)]};return lmAll.map(L=>{const eL=idxs('FACE_LANDMARKS_LEFT_EYE'),eR=idxs('FACE_LANDMARKS_RIGHT_EYE');const cc=ids=>[ids.reduce((q,i)=>q+L[i][0],0)/ids.length,ids.reduce((q,i)=>q+L[i][1],0)/ids.length];const a=cc(eL),b=cc(eR);return{box:bxOf(L,idxs('FACE_LANDMARKS_FACE_OVAL')),dIO:Math.hypot(a[0]-b[0],a[1]-b[1]),eyeL:bxOf(L,eL.concat(idxs('FACE_LANDMARKS_LEFT_EYEBROW'))),eyeR:bxOf(L,eR.concat(idxs('FACE_LANDMARKS_RIGHT_EYEBROW'))),eyeLOnly:bxOf(L,eL),eyeROnly:bxOf(L,eR),mouth:bxOf(L,idxs('FACE_LANDMARKS_LIPS'))}})})();
 // v6 3.3 stitch metrics, measured on the stitches themselves
 const stitchMetrics=(()=>{
  const lenOf=st=>{let L2=0;for(let i=1;i<st.pts.length;i++)L2+=Math.hypot(st.pts[i][0]-st.pts[i-1][0],st.pts[i][1]-st.pts[i-1][1]);return L2};
  const midOf=st=>(st.cx!=null?[st.cx,st.cy]:st.pts[(st.pts.length/2)|0]);
  const angOf=st=>{const a=st.pts[0],b=st.pts[st.pts.length-1];return Math.atan2(b[1]-a[1],b[0]-a[0])};
  const face=stitches.filter(q=>q.layer<=3&&(q.faceGroup??-1)>=0&&!q.zone);
  // (a) thread shape: mean length/width of skin stitches
  let sum=0,n=0;
  for(const st of face){const m=midOf(st);const k=cls[(m[1]|0)*Wc+(m[0]|0)];if(k!==3&&k!==2)continue;sum+=lenOf(st)/st.w;n++}
  const threadShape=n?sum/n:null;
  // (b) direction consistency: mean angle to the nearest neighbours in the same band
  const cell=Math.max(8,0.05*Wc);const grid=new Map();const key=(x,y)=>{const cx=(x/cell)|0,cy=(y/cell)|0;return cx+','+cy};
  for(const st of face){const m=midOf(st);const k=key(m[0],m[1]);let a=grid.get(k);if(!a){a=[];grid.set(k,a)}a.push(st)}
  let ds=0,dn=0;
  for(const st of face){const m=midOf(st);const a0=angOf(st);const cx=(m[0]/cell)|0,cy=(m[1]/cell)|0;const near=[];
   for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){const arr=grid.get((cx+dx)+','+(cy+dy));if(arr)for(const o of arr){if(o===st)continue;if(o.band!==st.band)continue;const om=midOf(o);near.push([(om[0]-m[0])**2+(om[1]-m[1])**2,o])}}
   if(near.length<2)continue;near.sort((p,q)=>p[0]-q[0]);const k4=near.slice(0,4);let acc=0;
   for(const[_,o]of k4){let d=Math.abs(angOf(o)-a0);d=Math.abs(((d+Math.PI/2)%Math.PI)-Math.PI/2);acc+=d*180/Math.PI}
   ds+=acc/k4.length;dn++}
  const dirConsistency=dn?ds/dn:null;
  // (c) invented colours: face stitches whose colour is far (dE > 15) from any colour in the same area of S
  const labOf=(r,g,b)=>lab(r,g,b);
  const Scol=[];const step=2;for(let i=0;i<Wc*H;i+=step)if(cls[i])Scol.push([i%Wc,(i/Wc)|0]);
  let bad=0,tot=0;const samples=[];const rad=Math.max(6,Math.round(0.09*(lastDIO||0.3*Wc)));
  for(const st of face){const m=midOf(st);tot++;const c=labOf(st.r,st.g,st.b);let best=1e9;
   for(let dy=-rad;dy<=rad;dy++)for(let dx=-rad;dx<=rad;dx++){const x=m[0]+dx|0,y=m[1]+dy|0;if(x<1||y<1||x>=Wc-1||y>=H-1)continue;const i=y*Wc+x;const j=i*4;const L2=lab(S[j],S[j+1],S[j+2]);const d=Math.sqrt((L2[0]-c[0])**2+(L2[1]-c[1])**2+(L2[2]-c[2])**2);if(d<best)best=d;if(best<4)break}
   if(best>15){bad++;if(samples.length<8){const jj=((m[1]|0)*Wc+(m[0]|0))*4;const fresh=colAtS(m[0],m[1]);samples.push({x:Math.round(m[0]),y:Math.round(m[1]),r:Math.round(st.r),g:Math.round(st.g),b:Math.round(st.b),dE:Math.round(best),k:cls[(m[1]|0)*Wc+(m[0]|0)],band:st.band,w:Math.round(st.w*10)/10,Sv:[S[jj],S[jj+1],S[jj+2]],fresh:fresh.map(Math.round),pal:st.pal})}}}
  return{threadShape,dirConsistency,inventedColors:bad,inventedOf:tot,samples,coverage:cov,coverageRaw:covRaw}})();
 return{palette:threadPalette,panels,stitches:stitches.filter(q=>q.layer<=3),rs,Wc,H,stats:{stitchMetrics,stitches:stitches.length,coverage:cov,fadedFraction:fadedFrac,fade:fadeInfo,coverageRaw:covRaw,faceFound:!!lm,ms:Math.round(performance.now()-T0),W:Wc,H,pointStitches:stitches.filter(q=>q.layer===4).length,faces:facesInfo,faceLog:faceInfoLog,advice:(()=>{const w=facesInfo.length?Math.max(...facesInfo.map(f=>f.box[2]-f.box[0])):0;return facesInfo.length>3?'many-faces':(w<0.18*Wc?'small-face':null)})()},stitches}}
