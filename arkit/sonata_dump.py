"""Step 1 of the Sonata test (system python).  For every venue: the LiDAR map points (floor-normalized, 0.05-2.4 m, walls kept as
context) with their cluster label (-1 = not in a cluster), and for every piece of the closed-loop CSV (out/seqP_pg_prog_icp_<venue>.csv:
150-keyframe pieces + full videos) the camera points with their cluster label.  Clusters, true LiDAR cluster j* (GT pose, 0.2 m, >= 30 %)
and the geometric rank are exactly as clip_accuracy.py.  Writes out/sonata/<venue>_lidar.npz, out/sonata/<venue>_<video>_<L>_<start>.npz
and out/sonata/truth.csv.  Usage: python3 -I sonata_dump.py ROOT"""
import glob, os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np
import pandas as pd
import pickle
from scipy.spatial import cKDTree
from arkit_data import Traj, keyframes, floor_z, load_laser, voxel
from fgw_tile_registration import segment, make_nodes, geometric_cost, rot2

root = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(here, 'out'); SD = os.path.join(OUT, 'sonata'); H = (0.05, 2.4)
os.makedirs(SD, exist_ok=True); rows = []


def labels(P, clusters):
    lab = np.full(len(P), -1); tree = cKDTree(P)
    for k, c in enumerate(clusters):
        d, i = tree.query(c); lab[i[d < 1e-6]] = k
    return lab


for ven in ['421372', '422386', '460417', '468711', '470661']:
    s = pickle.load(open(os.path.join(OUT, f's_{ven}.pkl'), 'rb'))
    lid_all = load_laser(os.path.join(root, 'laser', ven)); fl = floor_z(lid_all); L_ = lid_all - [0, 0, fl]; QL = L_[(L_[:, 2] > H[0]) & (L_[:, 2] < H[1])]
    LC = segment(QL, min_wall_len=2.0, min_points=60); lid0 = make_nodes(LC, tiles=False)
    np.savez(os.path.join(SD, f'{ven}_lidar.npz'), coord=QL, label=labels(QL, LC))
    LP = np.concatenate(LC); LB = np.concatenate([np.full(len(p), j) for j, p in enumerate(LC)]); tree = cKDTree(LP)
    d = pd.read_csv(os.path.join(OUT, f'seqP_pg_prog_icp_{ven}.csv'), dtype={'L': str, 'video': str})
    for vid in sorted(d.video.unique()):
        vd = glob.glob(os.path.join(root, 'raw', '*', vid))[0]; tr = Traj(vd); kfs = keyframes(vd, tr)
        fc = floor_z(np.concatenate([p for _, _, p in kfs])); y0, t0, _ = s['gt'][vid]
        for _, r in d[d.video == vid].iterrows():
            a = int(r['start']); b = len(kfs) if r['L'] == 'all' else a + int(r['L'])
            Q = voxel(np.concatenate([p for _, _, p in kfs[a:b]])) - [0, 0, fc]; Q = Q[(Q[:, 2] > H[0]) & (Q[:, 2] < H[1])]
            cl = segment(Q, min_wall_len=1.5, min_points=40)
            if not cl:
                continue
            np.savez(os.path.join(SD, f'{ven}_{vid}_{r["L"]}_{a}.npz'), coord=Q, label=labels(Q, cl))
            Mg = geometric_cost(make_nodes(cl, tiles=False), lid0)
            for i, c in enumerate(cl):
                dd, k = tree.query(np.c_[c[:, :2] @ rot2(y0).T + t0, c[:, 2]], distance_upper_bound=0.2); ok = np.isfinite(dd)
                if ok.mean() < 0.3:
                    continue
                js = int(np.bincount(LB[k[ok]]).argmax())
                rows.append(dict(venue=ven, video=vid, L=r['L'], start=a, i=i, js=js, K=len(LC), rank_geo=int((Mg[i] < Mg[i, js]).sum())))
        print(ven, vid, 'rows', len(rows), flush=True)
pd.DataFrame(rows).to_csv(os.path.join(SD, 'truth.csv'), index=False)
