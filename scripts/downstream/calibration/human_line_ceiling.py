"""human_line_ceiling.py -- GS-HOTA with a camera fitted to the human pitch-line labels (CPU, no models)."""
import json,sys,numpy as np,cv2,io,contextlib
from collections import defaultdict
from multiprocessing import Pool
from scipy.optimize import least_squares
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import diagnose_position as A, diagnose_losses as o
src=open(Path(__file__).resolve().parent/'line_helpers.py').read().split("for s in ['SNGS-021'")[0]
exec(src)
SC=np.diag([1/960,1/540,1]);IS=np.linalg.inv(SC)
def fit2(H0,ln,w):
    G0=H0@IS;G0/=G0[2,2];ref=A.ap(H0,A.GRID);ok=np.abs(ref).max(1)<70
    def f(h):
        H=np.append(h,1).reshape(3,3)@SC
        r=[np.clip(res(H,n,P),-20,20) for n,P in ln.items()]
        if w: r.append(w*np.clip((A.ap(H,A.GRID[ok])-ref[ok]).ravel(),-20,20))
        return np.concatenate(r)
    return np.append(least_squares(f,G0.ravel()[:8],loss='soft_l1',f_scale=.2,max_nfev=100).x,1).reshape(3,3)@SC
def center(H):
    # image->pitch H ; P=inv: K[r1 r2 t], square px, pp centre
    P=np.linalg.inv(H);T=np.array([[1,0,-960],[0,1,-540],[0,0,1.]]);P=T@P
    h1,h2=P[:,0],P[:,1]
    n1=-(h1[0]*h2[0]+h1[1]*h2[1]);d1=h1[2]*h2[2]
    n2=-(h1[0]**2+h1[1]**2-h2[0]**2-h2[1]**2);d2=h1[2]**2-h2[2]**2
    f2=(n1*d1+n2*d2)/(d1*d1+d2*d2)
    if not f2>0:return None
    f=np.sqrt(f2);B=np.diag([1/f,1/f,1])@P;l=(np.linalg.norm(B[:,0])+np.linalg.norm(B[:,1]))/2;B=B/l
    if B[2,2]<0:B=-B
    r1,r2,t=B.T;Rm=np.c_[r1,r2,np.cross(r1,r2)];u,_,v=np.linalg.svd(Rm);Rm=u@v
    return np.r_[-Rm.T@t,f]
def load5(s):
    fr=A.pickle.loads((A.ROOT/f'data/outputs/downstream/tracker/run_test/dets/{s}/dets.pkl').read_bytes())['frames']
    return [r['fno'] for r in fr],[r['H'] for r in fr]
def run(s):
    fn,H5=load5(s)
    d=json.load(open(A.ROOT/f'data/gsr/valid/{s}/Labels-GameState.json'));ln=defaultdict(dict);g0=defaultdict(list);gp=defaultdict(list)
    for a in d['annotations']:
        f=int(str(a['image_id'])[-6:])
        if a['supercategory']=='pitch':
            for n,p in a['lines'].items():
                if n.strip() in L and len(p)>=2: ln[f][n.strip()]=np.array([(q['x']*1920,q['y']*1080) for q in p],float)
        elif a['supercategory']=='object' and a.get('bbox_pitch_raw') and a['attributes']['role']!='ball':
            b,q=a['bbox_image'],a['bbox_pitch_raw'];gp[f].append((b['x']+b['w']/2,b['y']+b['h'],q['x_bottom_middle'],q['y_bottom_middle']))
            for k,x in (('left',b['x']),('middle',b['x']+b['w']/2),('right',b['x']+b['w'])): g0[f].append((x,b['y']+b['h'],q[f'x_bottom_{k}'],q[f'y_bottom_{k}']))
    G=[]
    for f in fn:
        q=np.array(g0[f],float)
        G.append(cv2.findHomography(q[:,:2],q[:,2:],cv2.RANSAC,.3)[0] if len(q)>=12 else None)
    last=None;base=[]
    for H in H5:
        last=H if H is not None else last;base.append(last)
    out={'today':H5,'human lines':[fit2(H,ln[f],.1) if H is not None and ln.get(f) else H for f,H in zip(fn,base)],'GT camera':G}
    o.P=A.ROOT/'data/outputs/downstream/tracker/preds/test/byte_hi_b30_m0.9'
    g,p=o.load('batch_merge',s);R={}
    for nm,Hs in out.items():
        H=dict(zip(fn,Hs));q={}
        for k,Lx in p.items():
            q[k]=[dict(x,p=tuple(A.ap(H[k],np.array([[x['b'][0]+x['b'][2]/2,x['b'][1]+x['b'][3]]]))[0]) if H.get(k) is not None else (x['p'] if nm!='today' else (np.nan,np.nan))) for x in Lx]
        use=[(f,h) for f,h in zip(fn,Hs) if h is not None and ln.get(f)][::10]
        lr=np.concatenate([np.abs(res(h,k,P)) for f,h in use for k,P in ln[f].items()])
        pe=np.concatenate([np.linalg.norm(A.ap(h,np.array(gp[f])[:,:2])-np.array(gp[f])[:,2:],axis=1) for f,h in use if gp[f]])
        c=np.array([x for x in (center(h) for h in Hs if h is not None) if x is not None])
        R[nm]=(o.score(g,q)[0]*100,o.score(g,A.possm(q,8,8,0))[0]*100,lr.mean(),np.median(lr),pe.mean(),(np.percentile(c,90,0)-np.percentile(c,10,0))[:2].max(),sum(h is None for h in Hs))
    return s,R
if __name__=='__main__':
    with Pool(8) as po:
        r=po.map(run,A.TEST,chunksize=1)
    print('seq | per method: hota, hota+-8, line res mean, p50, player err vs raw GT, centre wobble m, missing H')
    for s,R in r: print(s,' | '.join(f'{k}: '+' '.join(f'{x:.2f}' for x in v) for k,v in R.items()))
    for nm in r[0][1]: print('MEAN',nm,np.mean([x[1][nm] for x in r],0).round(2),'w/o050',np.mean([x[1][nm] for x in r if x[0]!='SNGS-050'],0)[:2].round(2))
