"""Bidirectional Chamfer of every method's estimate on the ARKitScenes pieces, from the saved poses (no re-registration).
Bi-Chamfer = 0.5 (mean NN RGB-D -> LiDAR + mean NN LiDAR -> RGB-D), as compare_full_cloud_coupling_scene0103.py; the LiDAR side is
the part of the map the piece sees: LiDAR points (0.05-2.4 m) within 0.3 m of the RGB-D points at the GT pose.  Also translation /
rotation error and J (delta_o 0.2 m).  Ours (G, S + ICP) = refine_icp from the run_arkit_s.py matcher poses, on the GPU as the baselines.
Usage: python3 -I eval_bichamfer.py ROOT VENUE [VENUE ...]  -> out/metrics_<venue>.csv, tables for 150-keyframe pieces and full videos"""
import csv, glob, math, os, pickle, site, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
sys.path.append(os.path.expanduser('~/Desktop/fgw_methods'))          # the user's ICP target, read-only
sys.path.append(site.getusersitepackages())
import numpy as np
import open3d as o3d
import open3d.core as o3c
from scipy.spatial import cKDTree
import common as FM
from arkit_data import Traj, keyframes, load_laser, voxel
from fgw_tile_registration import pose_error, rot2

root, venues = sys.argv[1], sys.argv[2:]; here = os.path.dirname(os.path.abspath(__file__)); H = (0.05, 2.4); cdev = o3c.Device('CUDA:0')
treg = o3d.t.pipelines.registration
M = ['GW', 'PCA_ICP', 'FPFH_RANSAC_ICP', 'TEASER_ICP', 'CLIPPER_ICP', 'SemNN_ICP', 'G_ICP', 'S_ICP']
NAME = dict(GW='Whole-cloud GW', PCA_ICP='PCA ICP', FPFH_RANSAC_ICP='FPFH + RANSAC + ICP', TEASER_ICP='FPFH + TEASER++ + ICP',
            CLIPPER_ICP='CLIPPER (ROMAN) + ICP', SemNN_ICP='Semantic NN + ICP', G_ICP='Ours G + ICP', S_ICP='Ours S + ICP')


def icp(Q, pose, TG):
    P = Q[(Q[:, 2] > 0.1) & (Q[:, 2] < 2.0)]; src = o3d.t.geometry.PointCloud(o3c.Tensor(voxel(P, 0.08), o3c.float32, cdev))
    T = np.eye(4); T[:2, :2] = rot2(pose[0]); T[:2, 3] = pose[1]
    for d in (0.5, 0.25, 0.15):
        T = treg.icp(src, TG, d, o3c.Tensor(T), treg.TransformationEstimationPointToPoint(), treg.ICPConvergenceCriteria(max_iteration=15)).transformation.cpu().numpy()
        y = math.atan2(T[1, 0], T[0, 0]); t = T[:2, 3].copy(); T = np.eye(4); T[:2, :2] = rot2(y); T[:2, 3] = t
    return math.atan2(T[1, 0], T[0, 0]), T[:2, 3].copy()


rows = []
for v in venues:
    mf = os.path.join(here, 'out', f'metrics_{v}.csv')
    if os.path.exists(mf):                                            # already evaluated
        rows += list(csv.DictReader(open(mf))); print('loaded', v, flush=True); continue
    s = pickle.load(open(os.path.join(here, 'out', f's_{v}.pkl'), 'rb')); fl = s['fl']
    B2 = {}
    for f in ('base', 'base2'):
        for p in pickle.load(open(os.path.join(here, 'out', f'{f}_{v}_poses.pkl'), 'rb'))['pieces']:
            B2.setdefault((p['video'], p['a'], p['b']), {}).update(p['poses'])
    L = load_laser(os.path.join(root, 'laser', v)) - [0, 0, fl]; QL = L[(L[:, 2] > H[0]) & (L[:, 2] < H[1])]; tree = cKDTree(QL)
    TG = o3d.t.geometry.PointCloud.from_legacy(FM.icp_target(L)).to(cdev); K = {}
    for p in s['pieces']:
        vid = p['video']
        if vid not in K:
            vd = glob.glob(os.path.join(root, 'raw', '*', vid))[0]; K[vid] = keyframes(vd, Traj(vd))
        y0, t0, fc = s['gt'][vid]
        Q = voxel(np.concatenate([q for _, _, q in K[vid][p['a']:p['b']]])) - [0, 0, fc]; Q = Q[(Q[:, 2] > H[0]) & (Q[:, 2] < H[1])]
        place = lambda pose: np.c_[Q[:, :2] @ rot2(pose[0]).T + pose[1], Q[:, 2]]
        X0 = place((y0, t0)); lo, hi = X0.min(0) - 0.3, X0.max(0) + 0.3; Lb = QL[np.all((QL >= lo) & (QL <= hi), 1)]
        Lv = Lb[cKDTree(X0).query(Lb, distance_upper_bound=0.3)[0] < 0.3]                     # LiDAR the piece sees (GT)

        def metrics(pose):
            X = place(pose); d1 = tree.query(X)[0]; d2 = cKDTree(X).query(Lv)[0] if len(Lv) else np.zeros(1)
            return 0.5 * (d1.mean() + d2.mean()), float(np.mean(d1 > 0.2))
        poses = dict(B2[(vid, p['a'], p['b'])]); poses['G_ICP'] = icp(Q, p['poses']['G'], TG) if p['poses']['G'] is not None else None
        poses['S_ICP'] = icp(Q, p['poses']['S'], TG) if p['poses']['S'] is not None else None
        bc, jg = metrics((y0, t0)); row = dict(venue=v, video=vid, L=p['L'], start=p['a'], n_kf=p['b'] - p['a'], chamfer_GT=round(bc, 4), J_GT=round(jg, 3))
        for m in M:
            if poses.get(m) is None:
                row |= {f'err_{m}': '', f'rot_{m}': '', f'chamfer_{m}': '', f'J_{m}': ''}; continue
            e, ye = pose_error(poses[m], Q[:, :2], y0, t0); bc, j = metrics(poses[m])
            row |= {f'err_{m}': round(e, 4), f'rot_{m}': round(ye, 3), f'chamfer_{m}': round(bc, 4), f'J_{m}': round(j, 4)}
        rows.append(row)
    with open(os.path.join(here, 'out', f'metrics_{v}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[-1])); w.writeheader(); w.writerows([r for r in rows if r['venue'] == v])
    print('done', v, flush=True)

for title, sel in (('150 keyframes', lambda r: str(r['L']) == '150'), ('full video', lambda r: str(r['L']) == 'all')):
    R = [r for r in rows if sel(r)]
    print(f'\n## {title}: {len(R)} pieces\n\n| Method | Translation error (m) | Rotation error (deg) | Bi-Chamfer (m) | J |\n|---|---|---|---|---|')
    for m in M:
        ok = [r for r in R if r[f'err_{m}'] != '']; mean = lambda k: np.mean([float(r[f'{k}_{m}']) for r in ok])
        print(f"| {NAME[m]}{f' ({len(R) - len(ok)} no output)' if len(ok) < len(R) else ''} | {mean('err'):.3f} | {mean('rot'):.2f} | {mean('chamfer'):.3f} | {mean('J'):.3f} |")
    print(f"| GT pose (lower bound) | — | — | {np.mean([float(r['chamfer_GT']) for r in R]):.3f} | {np.mean([float(r['J_GT']) for r in R]):.3f} |")
