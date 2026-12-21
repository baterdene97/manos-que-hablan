import numpy as np,json,csv,re,sys
m=np.load('/tmp/swl/model.npz'); n=len([k for k in m.files if k.startswith('arr_')])//2
W=[m[f'arr_{i}'] for i in range(n)]; B=[m[f'arr_{i+n}'] for i in range(n)]
FIX={'corazon':'corazón','analisis':'análisis','acne':'acné','acufeno':'acúfeno','algodon':'algodón','amigdalas':'amígdalas','amigdalitis':'amigdalitis','apendice':'apéndice','articulacion':'articulación','azucar':'azúcar','cancer':'cáncer','celula':'célula','cerebro':'cerebro','circulacion':'circulación','citologia':'citología','colonoscopia':'colonoscopia','convulsion':'convulsión','debil':'débil','depresion':'depresión','ecografia':'ecografía','enfermeria':'enfermería','estomago':'estómago','estres':'estrés','habitacion':'habitación','higado':'hígado','hipoacusico':'hipoacúsico','inyeccion':'inyección','lesion':'lesión','musculo':'músculo','nausea':'náusea','oir':'oír','paralisis':'parálisis','pulmon':'pulmón','radiografia':'radiografía','seccion':'sección','sintoma':'síntoma','tension':'tensión','vacuna':'vacuna','vomitar':'vomitar','sida':'sida','tac':'TAC','triaje':'triaje','h':''}
def clean(g):
    if '#' in g: return None
    g=re.sub(r'\([^)]*\)','',g).replace('^',' ').replace('-',' ').replace('.',' ')
    g=re.sub(r'\d','',g).strip().lower(); ws=[FIX.get(w,w) for w in g.split()]
    return ' '.join(w for w in ws if w) or None
names={int(r[1]):clean(r[2]) for r in list(csv.reader(open('/tmp/swl/dl/ref.csv')))[1:]}
classes=m['classes']; blob=bytearray(); layers=[]
for w,b in zip(W,B):
    sc=np.abs(w).max(0)/127+1e-12; q=np.clip(np.round(w/sc),-127,127).astype(np.int8)
    layers.append(dict(**{'in':w.shape[0],'out':w.shape[1]},offset=len(blob),scale=[float(x) for x in sc],b=[float(x) for x in b])); blob+=q.tobytes()
meta=dict(source='SWL-LSE (SignaMed), CC BY 4.0, https://zenodo.org/records/13691887',T=16,D=143,threshold=float(sys.argv[1]) if len(sys.argv)>1 else .6,
  names=[names.get(int(c)) for c in classes],mu=[round(float(x),4) for x in m['mu']],sd=[round(float(x),4) for x in m['sd']],layers=layers)
import os;os.makedirs('/mnt/project-files/app-signos/model',exist_ok=True)
json.dump(meta,open('/mnt/project-files/app-signos/model/lse.json','w'),ensure_ascii=False,separators=(',',':'))
open('/mnt/project-files/app-signos/model/lse.bin','wb').write(bytes(blob)); print('ok',len(blob))
