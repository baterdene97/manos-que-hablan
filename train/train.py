import numpy as np,csv,json,sys,time
from sklearn.neural_network import MLPClassifier
T=16; D=143
rng=np.random.default_rng(0)
data=np.load('/tmp/swl/feats.npz')
def lab(f): return {r[0]:int(r[1]) for r in csv.reader(open(f))}
A='/tmp/swl/dl/ann/ANNOTATIONS/'
tr,va,te=lab(A+'train_labels.csv'),lab(A+'val_labels.csv'),lab(A+'test_labels.csv')
def resample(s,a=0.,b=1.):
    n=len(s); idx=np.clip(np.round(np.linspace(a*(n-1),b*(n-1),T)).astype(int),0,n-1); return s[idx]
def mirror(s):
    s=s.copy(); L,R=s[:,:61].copy(),s[:,61:122].copy(); s[:,:61],s[:,61:122]=R,L
    for k in (0,61): s[:,k:k+60:3]*=-1
    p=s[:,122:].reshape(len(s),7,3); p[:,[0,1,2,3,4,5]]=p[:,[1,0,3,2,5,4]]; p[:,:,0]*=-1; s[:,122:]=p.reshape(len(s),21)
    return s
def aug(s):
    a=rng.uniform(0,.15); b=1-rng.uniform(0,.15)
    x=resample(s,a,b)
    if rng.random()<.5: x=mirror(x)
    x=x+rng.normal(0,.03,x.shape).astype(np.float32)*(x!=0)
    x[:,122:]*=rng.uniform(.9,1.1)
    return x
def build(lbl,n_aug):
    X,Y=[],[]
    for k,y in lbl.items():
        if k not in data: continue
        s=data[k]
        X.append(resample(s).ravel()); Y.append(y)
        for _ in range(n_aug): X.append(aug(s).ravel()); Y.append(y)
    return np.array(X,np.float32),np.array(Y)
Xtr,Ytr=build(tr,int(sys.argv[1]) if len(sys.argv)>1 else 6); Xva,Yva=build(va,0); Xte,Yte=build(te,0)
print(Xtr.shape,Xva.shape,Xte.shape,flush=True)
mu=Xtr.mean(0); sd=Xtr.std(0)+1e-3
f=lambda X:(X-mu)/sd
clf=MLPClassifier(tuple(int(x) for x in sys.argv[3].split(',')) if len(sys.argv)>3 else (512,256),alpha=float(sys.argv[2]) if len(sys.argv)>2 else 1e-3,batch_size=256,learning_rate_init=1e-3,max_iter=60,early_stopping=True,validation_fraction=.1,n_iter_no_change=6,verbose=False,random_state=0)
t=time.time(); clf.fit(f(Xtr),Ytr); print('fit',time.time()-t,'iters',clf.n_iter_)
for nm,X,Y in (('val',Xva,Yva),('test',Xte,Yte)):
    P=clf.predict_proba(f(X)); top=clf.classes_[np.argsort(-P,1)[:,:5]]
    print(nm,'top1',(top[:,0]==Y).mean().round(3),'top5',(top==Y[:,None]).any(1).mean().round(3))
np.savez('/tmp/swl/model.npz',*clf.coefs_,*clf.intercepts_,mu=mu,sd=sd,classes=clf.classes_)
