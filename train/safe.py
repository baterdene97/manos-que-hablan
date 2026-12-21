import pickle,sys
ALLOWED={'NormalizedLandmarkList','LandmarkList','PoseLandmarkerResult','HandLandmarkerResult','FaceLandmarkerResult','NormalizedLandmark','Landmark','Category'}
class Obj:
    def __setstate__(self,s): self.__dict__.update(s if isinstance(s,dict) else {'_s':s})
    def __repr__(self): return f'Obj({list(self.__dict__)})'
class U(pickle.Unpickler):
    def find_class(self,mod,name):
        if mod.startswith('mediapipe.') and name in ALLOWED: return type(name,(Obj,),{})
        raise pickle.UnpicklingError(f'blocked {mod}.{name}')
def load(path):
    with open(path,'rb') as f: return U(f).load()
if __name__=='__main__':
    d=load(sys.argv[1]); print(type(d),len(d)); f=d[0]; print(f.keys())
    for k,v in f.items(): print(k,v, {a:(len(b) if isinstance(b,list) else b) for a,b in v.__dict__.items()})
    h=f.get('hands') or f.get('hand')
