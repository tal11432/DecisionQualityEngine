// S=<dir with dec/ caches of eval_decision.js> node app/stage0/camera_eval.js   (from the repository root): error of the camera fit used by the video analysis
const fs=require('fs'),P=require('../static/pitch.js'),S=process.env.S;
for(const c of fs.readdirSync('data/clipset').sort()){const f=S+'/dec/'+c+'.json';if(!fs.existsSync(f))continue;const D=JSON.parse(fs.readFileSync(f)),L=JSON.parse(fs.readFileSync('data/clipset/'+c+'/labels.json'));let n=0,none=0,good=0,mid=0,bad=0;const errs=[];
for(const e of D){const g=L[e.k].filter(a=>a.pitch&&a.pitch[0]!==null&&a.role!=='ball');if(!g.length)continue;n++;if(!e.toPitch){none++;continue}
 const raw=g.map(a=>{const m=P.proj(e.toPitch,a.box[0]+a.box[2]/2,a.box[1]+a.box[3]);return [m[0],m[1],a.pitch[0],a.pitch[1]]});
 const er=Math.min(...[[1,1],[-1,1],[1,-1],[-1,-1]].map(([s,t])=>{const d=raw.map(([px,py,x,y])=>Math.hypot(px-52.5-s*x,py-34-t*y)).sort((a,b)=>a-b);return d[d.length>>1]}));
 if(er<=2)good++;else if(er<=5)mid++;else{bad++;errs.push(e.k+':'+er.toFixed(0))}}
console.log(c.slice(-3),'samples',n,'none',none,'<=2m',good,'2-5m',mid,'>5m',bad,errs.slice(0,6).join(' '))}
