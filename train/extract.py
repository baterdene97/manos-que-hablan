# Lee MEDIAPIPE.zip sin extraer a disco y guarda secuencias de rasgos por muestra.
import sys,zipfile,numpy as np,io
sys.path.insert(0,'/tmp/swlscripts'); import safe
POSE=[13,14,15,16,19,20,0]
def frame_feats(fr):
    v=np.zeros(143,np.float32)
    h=fr['hands']
    slots={}
    for lm,hd in zip(h.hand_world_landmarks or [],h.handedness or []):
        side=hd[0].category_name
        if side in slots: side='Left' if side=='Right' else 'Right'
        slots.setdefault(side,lm)
    for k,side in enumerate(('Left','Right')):
        lm=slots.get(side)
        if lm is None: continue
        a=np.array([[p.x,p.y,p.z] for p in lm],np.float32)
        a=a-a[0]; s=np.linalg.norm(a[9]) or 1e-6
        v[k*61:k*61+60]=(a[1:]/s).ravel(); v[k*61+60]=1
    p=fr['pose']
    if p.pose_world_landmarks:
        b=np.array([[q.x,q.y,q.z] for q in p.pose_world_landmarks[0]],np.float32)
        c=(b[11]+b[12])/2; s=np.linalg.norm(b[11]-b[12]) or 1e-6
        v[122:]=((b[POSE]-c)/s).ravel()
    return v
Z=None
def work(n):
    global Z
    if Z is None: Z=zipfile.ZipFile(sys.argv[1])
    try:
        d=safe.U(io.BytesIO(Z.read(n))).load()
        return n.split('/')[-1][:-4],np.stack([frame_feats(f) for f in d])
    except Exception as e: return n,None
if __name__=='__main__':
    import multiprocessing as mp
    names=[n for n in zipfile.ZipFile(sys.argv[1]).namelist() if n.endswith('.pkl')]
    out={};bad=0
    with mp.Pool() as p:
        for i,(k,v) in enumerate(p.imap_unordered(work,names,chunksize=20)):
            if v is None: bad+=1
            else: out[k]=v
            if i%1000==0: print(i,flush=True)
    np.savez_compressed(sys.argv[2],**out); print('ok',len(out),'bad',bad)
