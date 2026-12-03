"""gt_smoothing.py -- how GSR smooths bbox_pitch from bbox_pitch_raw: centred mean of about +-8 to 10 frames (CPU). Run from the repo root."""
import json,numpy as np
from collections import defaultdict
for s in ['SNGS-021','SNGS-030','SNGS-050','SNGS-086']:
    d=json.load(open(f'data/gsr/valid/{s}/Labels-GameState.json'));T=defaultdict(list)
    for a in d['annotations']:
        if a['supercategory']!='object': continue
        r,p=a.get('bbox_pitch_raw'),a.get('bbox_pitch')
        if r and p: T[a['track_id']].append((int(str(a['image_id'])[-6:]),r['x_bottom_middle'],r['y_bottom_middle'],p['x_bottom_middle'],p['y_bottom_middle'],a['attributes']['role']))
    print(s)
    out=[]
    for w in [0,1,2,3,5,7,10,12,15,20,25,30,40,50]:
        E=defaultdict(list)
        for t,v in T.items():
            v.sort();f=np.array([x[0] for x in v]);raw=np.array([x[1:3] for x in v]);sm=np.array([x[3:5] for x in v])
            if len(v)<120: continue
            for i in range(0,len(v),7):
                for n,lo,hi in (('cen',-w,w),('past',-w,0),('fut',0,w)):
                    m=(f>=f[i]+lo)&(f<=f[i]+hi);x=f[m]-f[i]
                    E[n].append(np.linalg.norm(raw[m].mean(0)-sm[i]))
                    if n=='cen' and m.sum()>3:
                        c=np.polyfit(x,raw[m],min(2,m.sum()-1));E['quad'].append(np.linalg.norm(c[-1]-sm[i]))
        print(w,{k:round(float(np.mean(e)),4) for k,e in E.items()})
