const fs=require('fs'),P=require('../static/pitch.js');
const items=JSON.parse(fs.readFileSync(process.argv[2]+'/items.json')),res={};
for(const it of items){ if(!it.pts.length)continue; const r=P.auto(new Uint8ClampedArray(fs.readFileSync(it.f)),it.w,it.h);
 let e=null; if(r.ok){ const raw=it.pts.map(([u,v,x,y])=>{const m=P.proj(r.toPitch,u,v);return [m[0],m[1],x,y]});
  // annotated pitch coordinates are centred and may be seen from either end: take the best of the four mirrorings
  const meds=[[1,1],[-1,1],[1,-1],[-1,-1]].map(([a,b])=>{const d=raw.map(([px,py,x,y])=>Math.hypot(px-(52.5+a*x),py-(34+b*y))).sort((p,q)=>p-q);return d[d.length>>1]}); e=Math.min(...meds); }
 const o=res[it.v]=res[it.v]||{n:0,conf:0,right:0,wrong:0,anyright:0}; o.n++; if(e!==null&&e<=2)o.anyright++; if(r.ok&&r.confident){o.conf++; if(e<=2)o.right++; else o.wrong++;}
 if(process.env.V)console.log(it.name,it.v,r.ok,r.confident,e&&e.toFixed(1)); }
console.log(JSON.stringify(res));
