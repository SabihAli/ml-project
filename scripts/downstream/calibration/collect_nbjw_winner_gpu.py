"""GPU STEP. Per-frame NBJW and winner (Broadcast2Pitch) homographies; needs the winner weights and opencv-contrib."""
"""collect.py nbjw|winner SEQ... : per-frame calibration outputs saved to scratch/cal/<mode>/<seq>.pkl"""
import pickle
import sys
import time
from pathlib import Path

S = Path(__file__).resolve().parents[3] / 'data/outputs/downstream/calibration'
ROOT = Path(__file__).resolve().parents[3]
mode, seqs = sys.argv[1], sys.argv[2:]
nmax = 10 ** 9
if seqs[0].startswith('n='):
    nmax, seqs = int(seqs[0][2:]), seqs[1:]
OUT = S / 'cal' / mode
OUT.mkdir(parents=True, exist_ok=True)
if mode == 'winner':
    sys.path.insert(0, str(S / 'contrib'))
    sys.path.insert(0, 'G:/Sabih/SoccernetGSR')
    sys.dont_write_bytecode = True
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
cv2.setNumThreads(1)
torch.set_num_threads(1)


def frames(s):
    return sorted((ROOT / 'data/gsr/valid' / s / 'img1').glob('*.jpg'))[:nmax]


if mode == 'nbjw':
    import os
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import yaml
    from gsr_pipeline.calibrate import NBJWKeypointDetector, NBJWHomography
    from gsr_pipeline.camera_motion import CameraMotionEstimator
    c = yaml.safe_load(open('gsr_pipeline/configs/default.yaml'))['calibration']
    kd = NBJWKeypointDetector(checkpoint_kp=c['checkpoint_kp'], checkpoint_l=c['checkpoint_l'], device='cuda:0',
                              backend='torch', fast_decode=True)
    for s in seqs:
        dets = pickle.loads((ROOT / f'data/outputs/downstream/tracker/run_{"test" if (ROOT / f"data/outputs/downstream/tracker/run_test/dets/{s}").exists() else "select"}/dets/{s}/dets.pkl').read_bytes())['frames']
        hom = NBJWHomography(1920, 1080, use_prev_homography=False)
        mo = CameraMotionEstimator(**c['motion'])
        out, t0 = [], time.time()
        for k, f in enumerate(frames(s)):
            im = cv2.imread(str(f))
            kps, _ = kd.detect(im)
            raw = {i: dict(v) for i, v in kps.items()}
            H, _ = hom.compute(kps)
            m = mo.update(im, dets[k]['ltrb'][dets[k]['conf'] >= .4])
            out.append(dict(fno=int(f.stem), kps=raw, H=H, M=m.M, inl=m.inlier_ratio, cut=m.scene_cut,
                            H5=dets[k]['H']))
        (OUT / f'{s}.pkl').write_bytes(pickle.dumps(out))
        print(s, len(out), f'{time.time() - t0:.0f}s', flush=True)
else:
    import functools
    import torchvision
    orig = torchvision.models.efficientnet_v2_s
    torchvision.models.efficientnet_v2_s = lambda weights=None: orig(weights=None)
    import kpts
    kpts.tqdm = lambda x, **k: x
    model = kpts.Unet(out_ch=98, num_lines=21)
    model.load_state_dict(torch.load(S / 'sfr_w/sfr.pth', map_location='cpu', weights_only=True), strict=True)
    model = model.cuda().eval()
    W = 'G:/Sabih/SoccernetGSR/template/'
    for s in seqs:
        t0, got = time.time(), {}
        np_save = np.save
        np.save = lambda p, a: got.__setitem__(int(Path(p).stem), np.asarray(a, float))

        class L(list):
            dataset = kpts.SoccernetDataset('.', aug_transforms=kpts._get_img_transforms(384, True))
        loader = L([(None, str(f), s) for f in frames(s)])
        np.random.seed(0)
        with torch.no_grad():
            kpts.predict_soccernet_inference(model, loader, 'cuda:0', str(S / 'none'), s, W + 'Radar_Dimen.png',
                                             W + 'soccernet_template_97.npy', 97, verbose=False, save_viz=False)
        np.save = np_save
        # template units are metres with a 10 m / 5 m border: pitch centre = (62.5, 39)
        T = np.array([[1, 0, -62.5], [0, 1, -39.0], [0, 0, 1]])
        (OUT / f'{s}.pkl').write_bytes(pickle.dumps({k: (None if np.allclose(h, np.eye(3)) else T @ h)
                                                    for k, h in got.items()}))
        print(s, len(got), f'{time.time() - t0:.0f}s', flush=True)
