"""FastSAM instead of DBSCAN on the camera side (--seg=fsam of run_arkit_seq_pg_P.py; LiDAR = DBSCAN clusters).  Only the clustering
step changes: the points are the ones DBSCAN gets (walls removed, below 2.0 m).
1. FastSAM-x (ultralytics, everything mode, conf 0.4, iou 0.9, 640 px) on the vga_wide image of every keyframe, rotated upright;
   label image = the masks painted largest first, so a pixel has the smallest mask that covers it.  Cached in out/fsam_masks/<video>.npz.
2. Per camera point cloud (full video + the 150-keyframe pieces, as seg_dump.py), keyframes in order: the points visible in the
   keyframe (0.15 m depth check, as arkit_sem.View) take the mask of their pixel.  A mask with >= MINOBS points joins the 3-D segment
   with which it has IoU > 0.5 over the points seen in this keyframe, else it starts a new segment (the tracking rule of ROMAN).
3. A point belongs to the segment it was assigned to most often; segments with < 40 points are dropped; numbered largest first.
Writes out/sonata_fsam/<venue>_<video>_<L>_<start>.npz (coord = the piece, label; -1 = no segment), the input of sonata_feat.py.
--big (seg = fsamL, object-level nodes): a pixel takes the LARGEST mask that covers it, masks covering more than a third of the image
(background: wall, floor, ceiling) are left out; after the tracking, two 3-D segments are merged if at least half of the points of the
smaller one were also assigned to the other in some keyframe.  Writes out/sonata_fsamL and out/fsam_masks_big.
--yolo (seg = yseg): the masks of YOLOv8x-seg (closed set, COCO classes, default thresholds) instead of FastSAM; out/sonata_yseg, out/yseg_masks.
--yolo=CONF (seg = ysegcNNN, CONF in thousandths): the same with another confidence threshold (default 0.25).
--sam (seg = samb): the masks of the original Segment Anything (ViT-B, everything mode, ultralytics defaults) instead of FastSAM;
   out/sonata_samb, out/samb_masks.  Weights ~/fgw/ext/dl_sam/sam_b.pt.
--m2f (seg = m2f): the panoptic segments of Mask2Former (Swin-L, ADE20K panoptic, default thresholds), precomputed by m2f_masks.py
   (env sonata_yz) into out/m2f_masks/<video>.npz; nothing is computed here.  out/sonata_m2f.
Usage: python3 -I fsam_dump.py ROOT VENUE VIDEO [VIDEO ...] [--len=50,100] [--big] [--yolo[=CONF]] [--sam] [--m2f]"""
import glob, os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np
from arkit_data import floor_z, voxel
from data_api import Traj, keyframes, frames, load_views          # ARKitScenes, or ScanNet++ with FGW_DATASET=spp
from fgw_tile_registration import segment

argv = [x for x in sys.argv[1:] if not x.startswith('--')]; root, venue, videos = argv[0], argv[1], sorted(argv[2:]); H = (0.05, 2.4); MINOBS, MINP = 15, 40
LENS = next(([int(x) for x in a.split('=')[1].split(',')] for a in sys.argv if a.startswith('--len=')), [150, 'all'])        # --len=50,100: other piece lengths
_b = next((x for x in sys.argv if x.startswith('--big')), None); BIG = _b is not None       # --big[=CAP,MERGE] (seg = fsamL...): object-level nodes, see the docstring
CAP, MERGE = [float(v) for v in _b.split('=')[1].split(',')] if BIG and '=' in _b else (1.0 / 3.0, 0.5); TAG = f'fsamL{round(CAP * 100)}m{round(MERGE * 100)}' if BIG and '=' in _b else 'fsamL'
_y = next((x for x in sys.argv if x.startswith('--yolo')), None); YOLO = _y is not None; YC = float(_y.split('=')[1]) if YOLO and '=' in _y else None; YT = 'yseg' + (f'c{round(YC * 1000):03d}' if YC else ''); SAM = '--sam' in sys.argv; M2F = '--m2f' in sys.argv      # --yolo=CONF: seg = ysegcNNN (CONF in thousandths)
#                            # --yolo (seg = yseg): closed-set instance masks of YOLOv8x-seg (COCO, 80 classes, default thresholds) instead of FastSAM
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'); SD = os.path.join(OUT, 'sonata_m2f' if M2F else 'sonata_samb' if SAM else 'sonata_' + YT if YOLO else 'sonata_' + TAG if BIG else 'sonata_fsam'); MD = os.path.join(OUT, 'm2f_masks' if M2F else 'samb_masks' if SAM else YT + '_masks' if YOLO else f'fsam_masks_big{round(CAP * 100)}' if BIG else 'fsam_masks')
os.makedirs(SD, exist_ok=True); os.makedirs(MD, exist_ok=True); _m = {}


def fastsam(img):
    """label image (uint16, 0 = no mask) of one RGB image."""
    assert not M2F, 'm2f: masks missing in out/m2f_masks (run m2f_masks.py first)'
    if not _m:
        from ultralytics import FastSAM, SAM as _S, YOLO as _Y
        _m['m'] = _S(os.path.expanduser('~/fgw/ext/dl_sam/sam_b.pt')) if SAM else _Y(os.path.expanduser('~/fgw/ext/yolov8x-seg.pt')) if YOLO else FastSAM(os.path.expanduser('~/fgw/ext/FastSAM-x.pt'))
    r = _m['m'](np.ascontiguousarray(img[:, :, ::-1]), device=0, verbose=False)[0] if SAM else _m['m'](np.ascontiguousarray(img[:, :, ::-1]), device=0, retina_masks=True, imgsz=640, verbose=False, **((dict(conf=YC) if YC else {}) if YOLO else dict(conf=0.4, iou=0.9)))[0]
    lab = np.zeros(img.shape[:2], np.uint16)
    if r.masks is not None:
        M = r.masks.data.bool().cpu().numpy(); area = M.sum((1, 2))
        for i, k in enumerate(np.argsort(area if BIG else -area)):          # --big: smallest first, so a pixel ends with the largest mask
            if not BIG or area[k] <= CAP * M[k].size:
                lab[M[k]] = i + 1
    return lab


def seen(vw, lab, P):
    """indices of the points of P (traj frame) visible in keyframe vw, and the mask label of their pixel in its vga image."""
    X = (P - vw.T[:3, 3]) @ vw.T[:3, :3]; fx, fy, cx, cy = vw.K; z = X[:, 2]; i = np.flatnonzero((z > 0.2) & (z < 4.5))
    u, v = fx * X[i, 0] / z[i] + cx, fy * X[i, 1] / z[i] + cy; h, w = vw.depth.shape; ins = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    i, u, v = i[ins], u[ins], v[ins]; i = i[np.abs(vw.depth[v.astype(int), u.astype(int)] - z[i]) < 0.15]
    X = (P[i] - vw.Tv[:3, 3]) @ vw.Tv[:3, :3]; fx, fy, cx, cy = vw.Kv; z = X[:, 2]; ok = z > 0.05; i, X, z = i[ok], X[ok], z[ok]
    u, v = fx * X[:, 0] / z + cx, fy * X[:, 1] / z + cy; h, w = lab.shape; ins = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return i[ins], lab[v[ins].astype(int), u[ins].astype(int)].astype(int)


def track(P, views, labs):
    """label of every point of P: 3-D segments from the masks of the keyframes (steps 2 and 3)."""
    cur = np.full(len(P), -1); pairs = []; n = 0
    for vw, lab in zip(views, labs):
        i, m = seen(vw, lab, P); i, m = i[m > 0], m[m > 0]
        if not len(i):
            continue
        um, mi = np.unique(m, return_inverse=True); na = np.bincount(mi); to = np.full(len(um), -1); l = cur[i]; t = l >= 0
        if t.any():
            nb = np.bincount(l[t], minlength=n); key, c = np.unique(mi[t] * n + l[t], return_counts=True); a, b = key // n, key % n
            good = (c / (na[a] + nb[b] - c) > 0.5) & (na[a] >= MINOBS); to[a[good]] = b[good]          # IoU > 0.5 is one-to-one
        new = (to < 0) & (na >= MINOBS); to[new] = n + np.arange(new.sum()); n += int(new.sum())
        s = to[mi]; cur[i[s >= 0]] = s[s >= 0]; pairs.append(np.c_[i[s >= 0], s[s >= 0]])
    if BIG and MERGE > 0 and pairs:                     # 3-D merge: two segments are one if >= MERGE of the points of the smaller were also given to the other
        from scipy.sparse import csr_matrix
        ps = np.unique(np.concatenate(pairs), axis=0); sz = np.bincount(ps[:, 1], minlength=n); B = csr_matrix((np.ones(len(ps), np.float32), (ps[:, 0], ps[:, 1])), shape=(len(P), n)); C = (B.T @ B).tocoo()
        par = list(range(n))

        def find(a):
            while par[a] != a:
                par[a] = par[par[a]]; a = par[a]
            return a
        for a, b, c in zip(C.row, C.col, C.data):
            if a < b and c >= MERGE * min(sz[a], sz[b]):
                par[find(int(a))] = find(int(b))
        root = np.array([find(k) for k in range(n)]); pairs = [np.c_[q[:, 0], root[q[:, 1]]] for q in pairs]
    out = np.full(len(P), -1)
    if pairs:
        key, c = np.unique(np.concatenate(pairs) @ [n, 1], return_counts=True); p, s = key // n, key % n; o = np.lexsort((-c, p))
        first = np.r_[True, p[o][1:] != p[o][:-1]]; out[p[o][first]] = s[o][first]
    cnt = np.bincount(out[out >= 0], minlength=1); keep = [k for k in np.argsort(-cnt, kind='stable') if cnt[k] >= MINP]
    rel = np.full(len(cnt) + 1, -1); rel[keep] = np.arange(len(keep)); return rel[out], n


for vid in videos:
    vdir = glob.glob(os.path.join(root, 'raw', '*', vid))[0]; traj = Traj(vdir); kfs = keyframes(vdir, traj); n = len(kfs)
    fc = floor_z(np.concatenate([p for _, _, p in kfs])); views = load_views(vdir, traj, kfs)
    vg = frames(vdir, 'vga_wide'); tv = np.array([t for t, _ in vg]); names = [os.path.basename(vg[int(np.argmin(np.abs(tv - ts)))][1]) for ts, _, _ in kfs]
    mf = os.path.join(MD, vid + '.npz'); LAB = dict(np.load(mf)) if os.path.exists(mf) else {}
    for nm, vw in zip(names, views):
        if nm not in LAB:
            LAB[nm] = np.rot90(fastsam(np.rot90(vw.img, vw.k)), -vw.k)
    if not os.path.exists(mf):
        np.savez_compressed(mf, **LAB)
    labs = [LAB[nm] for nm in names]
    for L in LENS:
        spans = [(0, n)] if L == 'all' else [(int(s), int(s) + L) for s in np.unique(np.round(np.linspace(0, n - L, min(8, n - L + 1))))] if L < n else []
        for a, b in spans:
            Q = voxel(np.concatenate([p for _, _, p in kfs[a:b]])) - [0, 0, fc]; Q = Q[(Q[:, 2] > H[0]) & (Q[:, 2] < H[1])]
            wall = segment(Q, min_wall_len=1.5, min_points=40, return_wall=True)[1]; use = np.flatnonzero(~wall & (Q[:, 2] < 2.0))
            lab = np.full(len(Q), -1); lab[use], nseg = track(Q[use] + [0, 0, fc], views[a:b], labs[a:b])
            np.savez(os.path.join(SD, f'{venue}_{vid}_{L}_{a}.npz'), coord=Q, label=lab)
            print(f'{venue}_{vid}_{L}_{a}: {len(use)} points, {nseg} tracked segments -> {lab.max() + 1} kept, {np.mean(lab[use] >= 0):.2f} of the points in them', flush=True)
