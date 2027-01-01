// node app/stage0/ball_candidates.js <clip dir> <out dir>/<clip>.json   (from the repository root; candidates of the ball net on every 2nd frame, with the camera shift)
const fs=require('fs'),path=require('path'),{spawn}=require('child_process'),ort=require('onnxruntime-node'),B=require('../static/ball.js');
const [dir,out]=process.argv.slice(2),W=1920,H=1080,size=W*H*4,L=JSON.parse(fs.readFileSync(path.join(dir,'labels.json')));
async function* frames(){const p=spawn('ffmpeg',['-v','error','-i',path.join(dir,'%05d.jpg'),'-f','rawvideo','-pix_fmt','rgba','-']);let buf=Buffer.alloc(size),n=0,k=0;for await(const ch of p.stdout){let o=0;while(o<ch.length){const c=ch.copy(buf,n,o);n+=c;o+=c;if(n===size){if(k%2===0)yield[k,{data:buf,w:W,h:H}];k++;buf=Buffer.alloc(size);n=0}}}}
(async()=>{const net=await ort.InferenceSession.create('app/static/ball_net.onnx'),res=[];let ps=null,shift=[0,0];
for await(const [k,img] of frames()){const x=B.netInput(img),o=await net.run({x:new ort.Tensor('float32',x.data,[1,9,x.h,x.w])}),h=B.heatMap(o.heat.data,x,img),s=B.small(img,8);if(ps)shift=B.cameraShift(ps,s,shift);ps=s;
 const c=[];for(let v=1;v<h.h-1;v++)for(let u=1;u<h.w-1;u++){const i=v*h.w+u,m=h.p[i];if(m<0.05||m<h.p[i-1]||m<h.p[i+1]||m<h.p[i-h.w]||m<h.p[i+h.w])continue;c.push([Math.round((u+.5)*h.k),Math.round((v+.5)*h.k),+m.toFixed(3)])}
 c.sort((a,b)=>b[2]-a[2]);const g=L[k].find(a=>a.role==='ball');res.push({k,shift,c:c.slice(0,12),g:g?[g.box[0]+g.box[2]/2,g.box[1]+g.box[3]/2]:null})}
fs.writeFileSync(out,JSON.stringify(res))})();
