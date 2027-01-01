import sys,json,os,random
# python app/stage0/tv_make.py <out dir> (from the repository root, needs data/clipset) ; node app/stage0/tv_eval.js <out dir>
from PIL import Image,ImageFilter,ImageDraw,ImageEnhance
import numpy as np
# variants of clip frames: 720p, 480p, and "a phone filming a TV" (smaller, tilted screen in a room, softer, noisy)
out=sys.argv[1]; items=[]
def homog(src,dst):
    A=[];b=[]
    for (x,y),(u,v) in zip(src,dst):
        A.append([x,y,1,0,0,0,-u*x,-u*y]);A.append([0,0,0,x,y,1,-v*x,-v*y]);b+= [u,v]
    return np.append(np.linalg.solve(np.array(A,float),np.array(b,float)),1).reshape(3,3)
for c in sorted(os.listdir('data/clipset')):
    for f,k in (('00001.jpg',0),('00151.jpg',150)):
        p=f'data/clipset/{c}/{f}'
        if not os.path.exists(p): continue
        im=Image.open(p).convert('RGB'); name=f'{c}_{k}'
        variants={'full':(im,np.eye(3)),'720':(im.resize((1280,720),Image.BILINEAR),np.diag([2/3,2/3,1])),'480':(im.resize((854,480),Image.BILINEAR),np.diag([854/1920,480/1080,1]))}
        rnd=random.Random(name); j=lambda: rnd.uniform(-35,35)
        W,H=1920,1080
        quad=[(310+j(),190+j()),(1610+j(),180+j()),(1620+j(),915+j()),(300+j(),905+j())]
        Hm=homog([(0,0),(W,0),(W,H),(0,H)],quad); inv=np.linalg.inv(Hm); inv/=inv[2,2]
        warped=im.transform((W,H),Image.PERSPECTIVE,tuple(inv.ravel()[:8]),Image.BILINEAR)
        room=Image.new('RGB',(W,H),(rnd.randint(40,120),rnd.randint(35,100),rnd.randint(30,90)))
        d=ImageDraw.Draw(room); grow=lambda q,m:[(q[0][0]-m,q[0][1]-m),(q[1][0]+m,q[1][1]-m),(q[2][0]+m,q[2][1]+m),(q[3][0]-m,q[3][1]+m)]
        d.polygon(grow(quad,22),fill=(12,12,14))
        mask=Image.new('L',(W,H),0); ImageDraw.Draw(mask).polygon(quad,fill=255); room.paste(warped,(0,0),mask)
        room=ImageEnhance.Brightness(room.filter(ImageFilter.GaussianBlur(1.0))).enhance(rnd.uniform(0.85,1.15))
        a=np.asarray(room,np.float32)+np.random.default_rng(k+len(c)).normal(0,4,(H,W,3)); room=Image.fromarray(np.clip(a,0,255).astype(np.uint8))
        variants['tv']=(room,Hm)
        # the screen straightened from four corners tapped by hand (each off by up to 6 px), at 1280x720
        t=[(x+rnd.uniform(-6,6),y+rnd.uniform(-6,6)) for x,y in quad]
        R=homog(t,[(0,0),(1280,0),(1280,720),(0,720)]); ri=np.linalg.inv(R); ri/=ri[2,2]
        variants['rect']=(room.transform((1280,720),Image.PERSPECTIVE,tuple(ri.ravel()[:8]),Image.BILINEAR),R@Hm)
        lab=json.load(open(f'data/clipset/{c}/labels.json'))[k]
        pts=[(g['box'][0]+g['box'][2]/2,g['box'][1]+g['box'][3],g['pitch'][0],g['pitch'][1]) for g in lab if g.get('pitch') and g['pitch'][0] is not None and g['role'] in('player','goalkeeper','referee')]
        for v,(img,M) in variants.items():
            q=[]
            for x,y,px,py in pts:
                u=M@[x,y,1]; q.append((u[0]/u[2],u[1]/u[2],px,py))
            fn=f'{out}/{name}_{v}.rgba'; open(fn,'wb').write(img.convert('RGBA').tobytes())
            if v=='tv' and len(items)<12: img.resize((640,360)).save(f'{out}/preview_{name}.jpg')
            items.append({'f':fn,'v':v,'w':img.width,'h':img.height,'pts':q,'name':name})
json.dump(items,open(out+'/items.json','w'))
print(len(items))
