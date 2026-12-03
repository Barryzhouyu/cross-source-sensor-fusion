"""Evaluate extra pose sets (out/<TAG>_<venue>_poses.pkl, any method keys) on the same pieces as eval_bichamfer.py: every pose
+ the same GPU ICP, translation / rotation error, Bi-Chamfer, J.  G + ICP and S (ideal labels) + ICP are read from
out/metrics_<venue>.csv and printed next to them.
Usage: python3 -I eval_poses.py ROOT TAG VENUE [VENUE ...]  -> out/<TAG>_metrics_<venue>.csv and tables"""
import csv, glob, math, os, pickle, site, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
sys.path.append(os.path.expanduser('~/Desktop/fgw_methods')); sys.path.append(site.getusersitepackages())
import numpy as np
import open3d as o3d
import open3d.core as o3c
from scipy.spatial import cKDTree
import common as FM
from arkit_data import Traj, keyframes, load_laser, voxel
from fgw_tile_registration import pose_error, rot2

root, tag, venues = sys.argv[1], sys.argv[2], sys.argv[3:]; here = os.path.dirname(os.path.abspath(__file__)); H = (0.05, 2.4)
cdev = o3c.Device('CUDA:0'); treg = o3d.t.pipelines.registration


def icp(Q, pose, TG):
    P = Q[(Q[:, 2] > 0.1) & (Q[:, 2] < 2.0)]; src = o3d.t.geometry.PointCloud(o3c.Tensor(voxel(P, 0.08), o3c.float32, cdev))
    T = np.eye(4); T[:2, :2] = rot2(pose[0]); T[:2, 3] = pose[1]
    for d in (0.5, 0.25, 0.15):
        T = treg.icp(src, TG, d, o3c.Tensor(T), treg.TransformationEstimationPointToPoint(), treg.ICPConvergenceCriteria(max_iteration=15)).transformation.cpu().numpy()
        y = math.atan2(T[1, 0], T[0, 0]); t = T[:2, 3].copy(); T = np.eye(4); T[:2, :2] = rot2(y); T[:2, 3] = t
    return math.atan2(T[1, 0], T[0, 0]), T[:2, 3].copy()


rows, new = [], []
for v in venues:
    old = {(r['video'], r['L'], r['start']): r for r in csv.DictReader(open(os.path.join(here, 'out', f'metrics_{v}.csv')))}
    s = pickle.load(open(os.path.join(here, 'out', f's_{v}.pkl'), 'rb')); fl = s['fl']
    D = pickle.load(open(os.path.join(here, 'out', f'{tag}_{v}_poses.pkl'), 'rb'))['pieces']
    L_ = load_laser(os.path.join(root, 'laser', v)) - [0, 0, fl]; QL = L_[(L_[:, 2] > H[0]) & (L_[:, 2] < H[1])]; tree = cKDTree(QL)
    TG = o3d.t.geometry.PointCloud.from_legacy(FM.icp_target(L_)).to(cdev); K = {}
    for p in D:
        vid = p['video']; key = (vid, str(p['L']), str(p['a']))
        if key not in old:
            continue
        if vid not in K:
            vd = glob.glob(os.path.join(root, 'raw', '*', vid))[0]; K[vid] = keyframes(vd, Traj(vd))
        y0, t0, fc = s['gt'][vid]
        Q = voxel(np.concatenate([q for _, _, q in K[vid][p['a']:p['b']]])) - [0, 0, fc]; Q = Q[(Q[:, 2] > H[0]) & (Q[:, 2] < H[1])]
        place = lambda pose: np.c_[Q[:, :2] @ rot2(pose[0]).T + pose[1], Q[:, 2]]
        X0 = place((y0, t0)); lo, hi = X0.min(0) - 0.3, X0.max(0) + 0.3; Lb = QL[np.all((QL >= lo) & (QL <= hi), 1)]
        Lv = Lb[cKDTree(X0).query(Lb, distance_upper_bound=0.3)[0] < 0.3]
        poses = dict(p['poses'])
        for m in list(poses):
            poses[f'{m}_ICP'] = icp(Q, poses[m], TG) if poses[m] is not None else None
        new = [m for k in p['poses'] for m in (k, f'{k}_ICP')]; row = dict(old[key])
        for m in new:
            if poses[m] is None:
                row |= {f'err_{m}': '', f'rot_{m}': '', f'chamfer_{m}': '', f'J_{m}': ''}; continue
            X = place(poses[m]); d1 = tree.query(X)[0]; d2 = cKDTree(X).query(Lv)[0] if len(Lv) else np.zeros(1)
            e, ye = pose_error(poses[m], Q[:, :2], y0, t0)
            row |= {f'err_{m}': round(e, 4), f'rot_{m}': round(ye, 3), f'chamfer_{m}': round(0.5 * (d1.mean() + d2.mean()), 4), f'J_{m}': round(float(np.mean(d1 > 0.2)), 4)}
        rows.append(row)
    with open(os.path.join(here, 'out', f'{tag}_metrics_{v}.csv'), 'w', newline='') as f:
        R = [r for r in rows if r['venue'] == v]; w = csv.DictWriter(f, list(R[0])); w.writeheader(); w.writerows(R)
    print('done', v, flush=True)

M = ['G_ICP'] + new + ['S_ICP']
for title, sel in (('150 keyframes', lambda r: r['L'] == '150'), ('full video', lambda r: r['L'] == 'all')):
    R = [r for r in rows if sel(r)]
    print(f'\n## {title}: {len(R)} pieces\n\n| Method | Translation error (m) | Rotation error (deg) | Bi-Chamfer (m) | J | median trans. err. (m) | > 0.5 m |\n|---|---|---|---|---|---|---|')
    for m in M:
        ok = [r for r in R if r[f'err_{m}'] != '']; val = lambda k: [float(r[f'{k}_{m}']) for r in ok]
        print(f"| {m}{f' ({len(R) - len(ok)} no output)' if len(ok) < len(R) else ''} | {np.mean(val('err')):.3f} | {np.mean(val('rot')):.2f} | "
              f"{np.mean(val('chamfer')):.3f} | {np.mean(val('J')):.3f} | {np.median(val('err')):.3f} | {sum(e > 0.5 for e in val('err'))} |")
    print(f"| GT pose (lower bound) | — | — | {np.mean([float(r['chamfer_GT']) for r in R]):.3f} | {np.mean([float(r['J_GT']) for r in R]):.3f} | | |")
