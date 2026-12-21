import sys,csv,numpy as np,cv2,mediapipe as mp
from mediapipe.tasks.python import vision,BaseOptions
src=open('/tmp/swlscripts/extract.py').read(); exec(src[src.index('POSE='):src.index('Z=None')])
exec(open('/tmp/swlscripts/calib.py').read().split('cls=m')[0])
cls=m['classes']
ref=list(csv.reader(open('/tmp/swl/dl/ref.csv')))[1:]
rng=np.random.default_rng(1); pick=rng.choice(len(ref),int(sys.argv[1]),replace=False)
h1=h5=cnt=0
for i in pick:
    fn,cid,lbl=ref[i]
    H=vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path='/tmp/swl/models/hand.task'),running_mode=vision.RunningMode.VIDEO,num_hands=2))
    P=vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path='/tmp/swl/models/pose.task'),running_mode=vision.RunningMode.VIDEO))
    cap=cv2.VideoCapture(f'/tmp/swl/ref/{fn}.mp4'); fps=cap.get(cv2.CAP_PROP_FPS) or 30; t=0; F=[]
    while True:
        ok,img=cap.read()
        if not ok: break
        im=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)); ts=int(t*1000/fps); t+=1
        F.append(frame_feats({'hands':H.detect_for_video(im,ts),'pose':P.detect_for_video(im,ts)}))
    F=np.array(F); pr=fwd(resample(F).ravel()[None])[0]; o=cls[np.argsort(-pr)[:5]]
    cnt+=1; h1+=o[0]==int(cid); h5+=int(cid) in o
    print(lbl, len(F), round(fps), '->', [names.get(int(c)) for c in o[:3]], flush=True)
print('top1',h1/cnt,'top5',h5/cnt)
