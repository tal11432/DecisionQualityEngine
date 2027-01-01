"""Fit and check the attack-direction rule on annotations (data/dirset/{train,valid,test}, fetched with fetch_labels.py): logistic on differences between the two teams, trained on train with 1 m position noise and 12% wrong teams.
Run from the repository root."""
import glob,json,numpy as np
rng=np.random.default_rng(0)
def frames(split,noise=True):
    for f in sorted(glob.glob(f'data/dirset/{split}/*.json')):
        for fr in json.load(open(f)):
            ppl=[p for p in fr if p[0] in('player','goalkeeper')]
            if len(ppl)<8: continue
            mx=np.median([p[2] for p in ppl])
            if abs(mx)<20: continue
            s=1 if mx>0 else -1
            gk=[p for p in ppl if p[0]=='goalkeeper' and abs(p[2]-s*52.5)<20]
            gk=np.array([52.5-s*gk[0][2],gk[0][3]*s]) if gk else None
            P=[]
            for p in ppl:
                if p[0]!='player' or p[1] not in('left','right'): continue
                t=0 if p[1]=='left' else 1
                d=52.5-s*p[2]; y=s*p[3]
                if noise:
                    d+=rng.normal(0,1.0); y+=rng.normal(0,1.0)
                    if rng.random()<0.12: t=1-t
                P.append((t,d,y))
            if min(sum(1 for q in P if q[0]==t) for t in(0,1))<3: continue
            # label: team 0 ('left') defends the goal in view
            yield f, P, gk, (1 if s<0 else 0)
NAMES=['near3','mean','median','near3c','nearest','box','sdy','sdd','gk3','gk1','back4','far3']
def team_feats(P,gk,t):
    q=[(d,y) for tt,d,y in P if tt==t]; d=np.sort([a for a,b in q]); y=np.array([b for a,b in q])
    c=np.sort([a for a,b in q if abs(b)<=20]); c=c if len(c)>=2 else d
    g=np.sort([np.hypot(a-gk[0],b-gk[1]) for a,b in q]) if gk is not None else None
    return np.array([d[:3].mean(),d.mean(),np.median(d),c[:3].mean(),d[0],-(d<16.5).sum(),y.std(),d.std(),
        g[:3].mean() if g is not None else 0, g[0] if g is not None else 0, d[:4].mean(), d[-3:].mean()])
def data(split,noise=True):
    X=[];Y=[];S=[]
    for f,P,gk,lab in frames(split,noise):
        X.append(team_feats(P,gk,0)-team_feats(P,gk,1)); Y.append(lab); S.append(f)
    return np.array(X),np.array(Y),S
Xtr,Ytr,_=data('train'); Xv,Yv,Sv=data('valid'); Xt,Yt,St=data('test')
sc=Xtr.std(0)+1e-9
def fit(cols,l2=1.0):
    A=Xtr[:,cols]/sc[cols]; w=np.zeros(len(cols))
    for _ in range(30):
        p=1/(1+np.exp(-A@w)); g=A.T@(p-Ytr)+l2*w; H=(A*(p*(1-p))[:,None]).T@A+l2*np.eye(len(cols)); w-=np.linalg.solve(H,g)
    return w
def ev(cols,w,X,Y,S):
    z=(X[:,cols]/sc[cols])@w; ok=(z>0)==Y
    seq={}
    for s,zz,o,y in zip(S,z,ok,Y): seq.setdefault(s,[]).append(zz if y else -zz)
    return ok.mean(), sum(np.sum(np.clip(v,-3,3))>0 for v in seq.values()), len(seq)
print('train',len(Ytr),'valid',len(Yv),'test',len(Yt))
for name,cols in {'current-like near3':[0],'gk3+near3c':[8,3],'all':list(range(12)),'no gk':[0,1,2,3,4,5,6,7,10,11],'compact':[0,1,3,8,9,6,11]}.items():
    w=fit(cols); print(f'{name:20s} valid frames %.3f seq %d/%d'%ev(cols,w,Xv,Yv,Sv))
print('--- held out (test), same noise')
def old_rule(X,gkflag):
    return np.where(gkflag, X[:,8], X[:,3])
for name,cols in {'near3':[0],'gk3+near3c':[8,3],'all':list(range(12)),'no gk':[0,1,2,3,4,5,6,7,10,11]}.items():
    w=fit(cols); print(f'{name:20s} frames %.3f seq %d/%d'%ev(cols,w,Xt,Yt,St))
# the tool's current rule: near keeper if found, else central near3
z=-old_rule(Xt,Xt[:,8]!=0); print('tool rule frames %.3f'%((z>0)==Yt).mean())
w=fit(list(range(12))); zz=(Xt/sc)@w
for th in (1,2):
    m=np.abs(zz)>th; print(f'all, only |logodds|>{th}: covers {m.mean():.2f}, right {((zz[m]>0)==Yt[m]).mean():.3f}')
seq={}
for s,v,y in zip(St,zz,Yt): seq.setdefault(s,[]).append(np.clip(v if y else -v,-3,3))
for need in (3,6,10):
    dec=[];
    for v in seq.values():
        c=np.cumsum(v); i=np.argmax(np.abs(c)>=need) if (np.abs(c)>=need).any() else None
        if i is not None: dec.append(c[i]>0)
    print(f'decide when accumulated |logodds|>={need}: {len(dec)}/{len(seq)} sequences decided, {np.mean(dec):.3f} right')
print('weights', dict(zip(NAMES,np.round(w/sc,4))))
print('RAW', json.dumps([float(x) for x in w/sc]))
# parity sample for the JS port
k=[i for i in range(len(Yt))][:1]
for f,P,gk,lab in frames('test',noise=False):
    x=team_feats(P,gk,0)-team_feats(P,gk,1); print('PAR', json.dumps({'players':[{'p':[105-d,34+y],'team':t} for t,d,y in P],'keeper':None if gk is None else [105-float(gk[0]),34+float(gk[1])],'z':float(x@(w/sc))})); break
