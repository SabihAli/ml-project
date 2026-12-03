"""cpu_collect.py THREADS SEQ...: NBJW (torch CPU, every 5th frame) keypoints + line endpoints; camera motion every frame."""
import os,sys
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import pickle,time,ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
from pathlib import Path
import cv2,numpy as np,torch,yaml
ROOT=Path(__file__).resolve().parents[3];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
nt=int(sys.argv[1]);torch.set_num_threads(nt);cv2.setNumThreads(1)
from gsr_pipeline.calibrate import NBJWKeypointDetector,NBJWHomography,KP_THRESHOLD,LINE_THRESHOLD
from gsr_pipeline.camera_motion import CameraMotionEstimator
from gsr_pipeline import nbjw_fast_decode as dec
c=yaml.safe_load(open('gsr_pipeline/configs/default.yaml'))['calibration']
kd=NBJWKeypointDetector(checkpoint_kp=c['checkpoint_kp'],checkpoint_l=c['checkpoint_l'],device='cpu',backend='torch',fast_decode=True)
OUT=ROOT/'data/outputs/downstream/calibration/nbjw_k5';OUT.mkdir(parents=True,exist_ok=True)
for s in sys.argv[2:]:
    if (OUT/f'{s}.pkl').exists(): continue
    sp='test' if (ROOT/f'data/outputs/downstream/tracker/run_test/dets/{s}').exists() else 'select'
    D=pickle.loads((ROOT/f'data/outputs/downstream/tracker/run_{sp}/dets/{s}/dets.pkl').read_bytes())['frames']
    mo=CameraMotionEstimator(**c['motion']);hom=NBJWHomography(1920,1080,use_prev_homography=False);out=[];t0=time.time()
    for k,d in enumerate(D):
        im=cv2.imread(str(ROOT/f'data/gsr/valid/{s}/img1/{d["fno"]:06d}.jpg'))
        m=mo.update(im,d['ltrb'][d['conf']>=.4]);r=dict(fno=d['fno'],M=m.M,inl=m.inlier_ratio,cut=m.scene_cut,H5=d['H'])
        if k%5==0:
            with torch.inference_mode():
                x=kd.preprocess(im);hk,hl=kd.forward(x)
                kr=dec.coords_to_dict(dec.peaks_kp(hk[:,:-1]),threshold=KP_THRESHOLD);lr=dec.coords_to_dict(dec.peaks_lines(hl[:,:-1]),threshold=LINE_THRESHOLD)
                r['kraw'],r['lraw']=pickle.loads(pickle.dumps((kr,lr)))
                def patch(hm,ch,x_,y_):
                    q=np.pad(hm[0,ch].numpy(),3);i,j=int(y_//2)+3,int(x_//2)+3;return q[i-3:i+4,j-3:j+4].copy()
                r['kp_patch']={i:patch(hk,i-1,v['x'],v['y']) for i,v in r['kraw'][0].items()}
                r['l_patch']={i:(patch(hl,i-1,v['x_1'],v['y_1']),patch(hl,i-1,v['x_2'],v['y_2'])) for i,v in r['lraw'][0].items()}
                f=dec.complete_keypoints(kr,lr,w=960,h=540,normalize=True);f=f[0] if f else {}
            r['kps']={i:dict(v) for i,v in f.items()};r['H']=hom.compute(f)[0]
        out.append(r)
        if os.environ.get('NMAX') and k>=int(os.environ['NMAX']): print(time.time()-t0,r.get('kraw'),r.get('lraw'));sys.exit()
    (OUT/f'{s}.tmp').write_bytes(pickle.dumps(out));(OUT/f'{s}.tmp').rename(OUT/f'{s}.pkl');print(s,len(out),f'{time.time()-t0:.0f}s',flush=True)
