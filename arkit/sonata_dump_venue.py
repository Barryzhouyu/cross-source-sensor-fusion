"""Sonata inputs for one venue, exactly the point clouds the closed loop registers (run_arkit_seq_pg_P.py): the LiDAR map
(floor-normalized, 0.05-2.4 m) with its cluster labels, and per video the full video + the 150-keyframe pieces (8 starts) with their
cluster labels (-1 = not in a cluster).  No GT needed.  -> out/sonata/<venue>_lidar.npz, out/sonata/<venue>_<video>_<L>_<start>.npz
Usage: python3 -I sonata_dump_venue.py ROOT VENUE VIDEO [VIDEO ...]"""
import glob, os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np
from scipy.spatial import cKDTree
from arkit_data import floor_z, voxel
from data_api import Traj, keyframes, load_laser          # ARKitScenes, or ScanNet++ with FGW_DATASET=spp
from fgw_tile_registration import segment

root, venue, videos = sys.argv[1], sys.argv[2], sorted(sys.argv[3:]); H = (0.05, 2.4)
SD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'sonata'); os.makedirs(SD, exist_ok=True)


def save(name, P, clusters):
    lab = np.full(len(P), -1); tree = cKDTree(P)
    for k, c in enumerate(clusters):
        d, i = tree.query(c); lab[i[d < 1e-6]] = k
    np.savez(os.path.join(SD, name + '.npz'), coord=P, label=lab)


lid_all = load_laser(os.path.join(root, 'laser', venue)); fl = floor_z(lid_all); QL = lid_all - [0, 0, fl]; QL = QL[(QL[:, 2] > H[0]) & (QL[:, 2] < H[1])]
save(f'{venue}_lidar', QL, segment(QL, min_wall_len=2.0, min_points=60)); n_p = 0
for vid in videos:
    vdir = glob.glob(os.path.join(root, 'raw', '*', vid))[0]; kfs = keyframes(vdir, Traj(vdir)); n = len(kfs)
    fc = floor_z(np.concatenate([p for _, _, p in kfs]))
    for L in (150, 'all'):
        spans = [(0, n)] if L == 'all' else [(int(s), int(s) + L) for s in np.unique(np.round(np.linspace(0, n - L, min(8, n - L + 1))))] if L < n else []
        for a, b in spans:
            Q = voxel(np.concatenate([p for _, _, p in kfs[a:b]])) - [0, 0, fc]; Q = Q[(Q[:, 2] > H[0]) & (Q[:, 2] < H[1])]
            cl = segment(Q, min_wall_len=1.5, min_points=40)
            if cl:
                save(f'{venue}_{vid}_{L}_{a}', Q, cl); n_p += 1
print('dumped', venue, 'pieces', n_p, flush=True)
