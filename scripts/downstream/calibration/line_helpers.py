import json,numpy as np,cv2,sys
from collections import defaultdict
from scipy.optimize import least_squares
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import diagnose_position as A
# line -> (axis, value) in metres, y down as in GSR
L={'Big rect. left main':('x',-36),'Big rect. right main':('x',36),'Big rect. left top':('y',-20.16),'Big rect. left bottom':('y',20.16),'Big rect. right top':('y',-20.16),'Big rect. right bottom':('y',20.16),
'Middle line':('x',0),'Side line top':('y',-34),'Side line bottom':('y',34),'Side line left':('x',-52.5),'Side line right':('x',52.5),
'Small rect. left main':('x',-47),'Small rect. right main':('x',47),'Small rect. left top':('y',-9.16),'Small rect. left bottom':('y',9.16),'Small rect. right top':('y',-9.16),'Small rect. right bottom':('y',9.16),
'Circle central':('c',(0,0)),'Circle left':('c',(-41.5,0)),'Circle right':('c',(41.5,0))}
def res(H,nm,P):
    q=A.ap(H,P);k,v=L[nm]
    if k=='x':return q[:,0]-v
    if k=='y':return q[:,1]-v
    return np.hypot(q[:,0]-v[0],q[:,1]-v[1])-9.15
def fitlines(H0,ln):
    sc=np.diag([1/960,1/540,1]);iv=np.linalg.inv(sc)
    G0=H0@iv;G0/=G0[2,2]
    def f(h):
        H=np.append(h,1).reshape(3,3)@sc
        return np.concatenate([np.clip(res(H,n,P),-20,20) for n,P in ln.items()])
    r=least_squares(f,G0.ravel()[:8],loss='soft_l1',f_scale=.2,max_nfev=200)
    return np.append(r.x,1).reshape(3,3)@sc
for s in ['SNGS-021','SNGS-044','SNGS-027']:
    fn,R=A.methods(s,full=False)
    d=json.load(open(f'data/gsr/valid/{s}/Labels-GameState.json'));ln=defaultdict(dict);g=defaultdict(list)
    for a in d['annotations']:
        f=int(str(a['image_id'])[-6:])
        if a['supercategory']=='pitch':
            for n,p in a['lines'].items():
                n=n.strip()
                if n in L and len(p)>=2: ln[f][n]=np.array([(q['x']*1920,q['y']*1080) for q in p],float)
        elif a['supercategory']=='object' and a.get('bbox_pitch_raw') and a['attributes']['role']!='ball':
            b,q=a['bbox_image'],a['bbox_pitch_raw'];g[f].append((b['x']+b['w']/2,b['y']+b['h'],q['x_bottom_middle'],q['y_bottom_middle']))
    print('\n##',s,'frames with lines',len(ln))
    use=[i for i in range(0,len(fn),10) if ln[fn[i]] and g[fn[i]] and R['GT camera'][i] is not None]
    for n in list(R):
        e=np.concatenate([np.abs(res(R[n][i],k,P)) for i in use for k,P in ln[fn[i]].items()])
        print(f'line residual m {n:14s} mean {e.mean():.2f} p50 {np.median(e):.2f} p95 {np.percentile(e,95):.2f}')
    for start in ('k1','GT camera'):
        eg=[];el=[];ee=[]
        for i in use:
            f=fn[i];H=fitlines(R[start][i],ln[f]);q=np.array(g[f])
            eg.append(np.linalg.norm(A.ap(H,q[:,:2])-q[:,2:],axis=1))
            el.append(np.concatenate([np.abs(res(H,k,P)) for k,P in ln[f].items()]))
        eg=np.concatenate(eg);el=np.concatenate(el)
        print(f'H fitted to annotated lines (start {start}): line res {el.mean():.2f}, player err vs raw GT mean {eg.mean():.2f} p50 {np.median(eg):.2f} p95 {np.percentile(eg,95):.2f}')
    # player error of k1: by pitch y band & signed, by number of keypoints
    nb=A.pickle.loads((A.S/f'cal/nbjw/{s}.pkl').read_bytes())
    rows=[]
    for i in use:
        q=np.array(g[fn[i]]);z=A.ap(R['k1'][i],q[:,:2])-q[:,2:]
        for a,b in zip(q,z): rows.append((*a,*b,len(nb[i]['kps']),i))
    r=np.array(rows);e=np.hypot(r[:,4],r[:,5])
    for nm,c,ed in (('pitch y',3,[-40,-20,-7,7,20,40]),('img x',0,[0,480,960,1440,1920]),('n kps',6,[0,8,12,16,20,60]),('abs pitch x',None,[0,15,30,45,60])):
        v=np.abs(r[:,2]) if c is None else r[:,c]
        print(nm,[(f'{lo}..{hi}',int(m.sum()),round(e[m].mean(),2),'dx %.2f dy %.2f'%(r[m,4].mean(),r[m,5].mean())) for lo,hi in zip(ed,ed[1:]) for m in [(v>=lo)&(v<hi)] if m.sum()>20])
    # keypoint pixel error vs where the GT camera puts that pitch point
    K=defaultdict(list)
    for i in use:
        Hi=np.linalg.inv(R['GT camera'][i])
        for k,v in nb[i]['kps'].items():
            if k in(12,15,16,19):continue
            z=A.ap(Hi,np.array([A.WC[k]]))[0];K[k].append((v['x']*1920-z[0],v['y']*1080-z[1]))
    al=np.concatenate([np.array(v) for v in K.values()]);n=np.linalg.norm(al,axis=1)
    print('keypoint px error vs GT camera: p50 %.1f p90 %.1f, share >10px %.0f%% ; per-kp median bias:'%(np.median(n),np.percentile(n,90),100*(n>10).mean()))
    print({k:tuple(np.median(np.array(v),0).round(1))+(len(v),) for k,v in sorted(K.items()) if len(v)>15})
