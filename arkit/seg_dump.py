"""Clustering variant SEG (seg_variants.py) for one venue: the camera point clouds the closed loop registers (full video + the
150-keyframe pieces, 8 starts) with their cluster labels -> out/sonata_<SEG>/<venue>_<video>_<L>_<start>.npz (input of sonata_feat.py;
not written for dbscan, already in out/sonata, nor for sfeatNN, written by sonata_split.py), and the cross-source consistency of the clusters at the GT pose ->
out/seg_<SEG>_<venue>.csv: per piece the number of camera / LiDAR clusters and the share of camera-cluster points in clusters that
  clean    = lie in one LiDAR cluster (>= 30 % of the points within 0.2 m of a LiDAR cluster, >= 90 % of those in the same one),
  straddle = lie in several LiDAR clusters (< 90 % in the same one),
  none     = have no LiDAR cluster (< 30 % within 0.2 m);
big = share of the camera-cluster points in the largest camera cluster, n_in_big = LiDAR clusters holding >= 40 of its points.
Direction of the mismatch, over the camera-cluster points that have a LiDAR cluster (table C[i, j]):
  eps_s2l  = 1 - sum_i max_j C / sum C: points misassigned at best when every camera cluster goes to ONE LiDAR cluster,
  eps_l2s  = 1 - sum_j max_i C / sum C: the same when every LiDAR cluster goes to ONE camera cluster,
  span_s2l = share in camera clusters with < 90 % of their points in one LiDAR cluster, span_l2s = share in LiDAR clusters with < 90 % in one camera cluster.
Usage: python3 -I seg_dump.py ROOT VENUE SEG VIDEO [VIDEO ...]"""
import glob, os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from arkit_data import floor_z, gt_pose2d, voxel
from data_api import Traj, keyframes, load_laser, gt_transform          # ARKitScenes, or ScanNet++ with FGW_DATASET=spp
from seg_variants import lidar_clusters, lidar_index, lidar_walls, camera_clusters, consistency, true_cluster

root, venue, SEG, videos = sys.argv[1], sys.argv[2], sys.argv[3], sorted(sys.argv[4:]); H = (0.05, 2.4)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'); SD = os.path.join(OUT, f'sonata_{SEG}'); rows = []
lid_all = load_laser(os.path.join(root, 'laser', venue)); fl = floor_z(lid_all); QL = lid_all - [0, 0, fl]; QL = QL[(QL[:, 2] > H[0]) & (QL[:, 2] < H[1])]
LC = lidar_clusters(QL, SEG); tree, LB = lidar_index(LC); WT = lidar_walls(QL) if SEG == 'wallgt' else None
for vid in videos:
    vdir = glob.glob(os.path.join(root, 'raw', '*', vid))[0]; traj = Traj(vdir); kfs = keyframes(vdir, traj); n = len(kfs)
    allP = np.concatenate([p for _, _, p in kfs]); fc = floor_z(allP); T, _ = gt_transform(vdir, traj, lid_all)
    y0, t0, _ = gt_pose2d(T, voxel(allP) - [0, 0, fc], fc, fl); gt = (tree, LB, y0, t0)
    for L in (150, 'all'):
        spans = [(0, n)] if L == 'all' else [(int(s), int(s) + L) for s in np.unique(np.round(np.linspace(0, n - L, min(8, n - L + 1))))] if L < n else []
        for a, b in spans:
            Q = voxel(np.concatenate([p for _, _, p in kfs[a:b]])) - [0, 0, fc]; Q = Q[(Q[:, 2] > H[0]) & (Q[:, 2] < H[1])]
            cl = camera_clusters(Q, SEG, gt, walls=WT, cache=os.path.join(SD, f'{venue}_{vid}_{L}_{a}.npz'))
            if not cl:
                continue
            if SEG != 'dbscan' and not SEG.startswith('sfeat') and not os.path.exists(os.path.join(SD, f'{venue}_{vid}_{L}_{a}.npz')):
                os.makedirs(SD, exist_ok=True); lab = np.full(len(Q), -1); tq = cKDTree(Q)
                for k, c in enumerate(cl):
                    lab[tq.query(c)[1]] = k
                np.savez(os.path.join(SD, f'{venue}_{vid}_{L}_{a}.npz'), coord=Q, label=lab)
            c = np.array(consistency(cl, *gt)); N = c[:, 0].sum(); none = c[:, 1] < 0.3; clean = ~none & (c[:, 2] >= 0.9)
            jb = true_cluster(cl[0], *gt); jb = jb[jb >= 0]
            C = np.zeros((len(cl), len(LC)), int)                    # C[i, j] = points of camera cluster i in LiDAR cluster j at the GT pose
            for i, q in enumerate(cl):
                j = true_cluster(q, *gt); np.add.at(C[i], j[j >= 0], 1)
            m = max(C.sum(), 1); ri, cj = C.sum(1), C.sum(0)
            rows.append(dict(venue=venue, video=vid, L=L, start=a, n_cam=len(cl), n_lid=len(LC), clean=c[clean, 0].sum() / N,
                             straddle=c[~none & ~clean, 0].sum() / N, none=c[none, 0].sum() / N, big=c[0, 0] / N,
                             n_in_big=int((np.bincount(jb) >= 40).sum()) if len(jb) else 0,
                             eps_s2l=1 - C.max(1).sum() / m, eps_l2s=1 - C.max(0).sum() / m,
                             span_s2l=ri[C.max(1) < 0.9 * ri].sum() / m, span_l2s=cj[C.max(0) < 0.9 * cj].sum() / m))
pd.DataFrame(rows).round(3).to_csv(os.path.join(OUT, f'seg_{SEG}_{venue}.csv'), index=False); print('seg', SEG, venue, 'pieces', len(rows), flush=True)
