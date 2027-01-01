// S=<scratch dir with cand/SNGS-xxx.json from ball_candidates.js> node app/stage0/ball_path_eval.js
const fs=require('fs'),B=require('../static/ball.js');
for(const [name,clips] of [['dev',['050','116','118','122','128','132']],['held',['124','136','141','145','150','188','192']]]){let T=[0,0,0,0];
for(const c of clips){const F=JSON.parse(fs.readFileSync(process.env.S+'/cand/SNGS-'+c+'.json'));const out=B.bestPath(F);F.forEach((f,t)=>{if(!f.g)return;T[3]++;const o=out[t];if(!o)T[2]++;else if(Math.hypot(o.x-f.g[0],o.y-f.g[1])<20)T[0]++;else T[1]++})}
console.log(name,'right wrong none total',T)}
