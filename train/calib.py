import numpy as np,csv,re
T=16
data=np.load('/tmp/swl/feats.npz'); m=np.load('/tmp/swl/model.npz')
A='/tmp/swl/dl/ann/ANNOTATIONS/'
def lab(f): return {r[0]:int(r[1]) for r in csv.reader(open(f))}
def resample(s):
    n=len(s); return s[np.clip(np.round(np.linspace(0,n-1,T)).astype(int),0,n-1)]
src=open('/tmp/swlscripts/export.py').read(); exec(src[src.index('FIX='):src.index('classes=m')])
W=[m[f'arr_{i}'] for i in range(3)]; B=[m[f'arr_{i+3}'] for i in range(3)]
def fwd(X):
    h=(X-m['mu'])/m['sd']
    for i,(w,b) in enumerate(zip(W,B)):
        h=h@w+b
        if i<2: h=np.maximum(h,0)
    e=np.exp(h-h.max(1,keepdims=True)); return e/e.sum(1,keepdims=True)
cls=m['classes']; nm=np.array([names.get(int(c)) or '?' for c in cls])
for split in ('val','test'):
    L=lab(A+split+'_labels.csv'); X=np.array([resample(data[k]).ravel() for k in L]); Y=np.array(list(L.values()))
    P=fwd(X); top=P.argmax(1); conf=P.max(1); yn=np.array([names.get(int(y)) or '?' for y in Y])
    okn=nm[top]==yn; print(split,'top1',(cls[top]==Y).mean().round(3),'nombre',okn.mean().round(3))
    for t in (.4,.5,.6,.7,.8,.9): s=conf>=t; print(' umbral',t,'cubre',s.mean().round(2),'acierta',okn[s].mean().round(3))
