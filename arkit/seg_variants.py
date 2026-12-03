"""Clustering variants for the closed loop (run_arkit_seq_pg_P.py --seg=...) and their cross-source consistency at the GT pose.
dbscan | hdbscan | smooth: the method of fgw_tile_registration.segment on both sides.
oracle (diagnostic, uses the GT pose): LiDAR = DBSCAN clusters; camera = the DBSCAN clusters cut so that no camera cluster lies in two
LiDAR clusters: a camera point takes the LiDAR cluster of its nearest LiDAR-cluster point within 0.2 m at the GT pose; points without
one stay in their DBSCAN cluster.  Pieces of < 40 points are dropped.
wallgt (diagnostic, uses the GT pose): DBSCAN on both sides, but the camera points within 0.1 m of a LiDAR point that the LiDAR wall
removal deleted (at the GT pose) are deleted first = the camera side gets the wall removal of the LiDAR side.
sfeatNN: LiDAR = DBSCAN clusters; camera = the DBSCAN clusters cut where the Sonata features change (sonata_split.py, threshold NN / 100),
read from its cache out/sonata_sfeatNN/<piece>.npz.
tomatoNN: both sides, ctomatoNN: LiDAR = DBSCAN clusters, camera = ToMATo (segment(method='tomatoNN'): the DBSCAN clusters cut at density
saddles, prominence threshold NN / 100).
cepsNN: LiDAR = DBSCAN clusters (eps 0.12), camera = DBSCAN with eps = NN / 100 m.
ctileNNN: LiDAR = DBSCAN clusters, camera = the DBSCAN clusters cut on a fixed xy grid of NNN / 100 m (no density, no features).
fsam: LiDAR = DBSCAN clusters; camera = FastSAM masks tracked over the keyframes (fsam_dump.py), read from out/sonata_fsam/<piece>.npz.
roman: LiDAR = DBSCAN clusters; camera = the segments of ROMAN's front end (roman_dump.py), read from out/sonata_roman/<piece>.npz.
ltileNNN: the switched case: camera = DBSCAN clusters, LiDAR = the DBSCAN clusters cut on a fixed xy grid of NNN / 100 m (used with
--dir=rev of run_arkit_seq_pg_P.py: many LiDAR cells -> one camera cluster).  btileNNN: both sides cut on the grid."""
import os
import numpy as np
from scipy.spatial import cKDTree
from fgw_tile_registration import segment, rot2


def grid_cut(clusters, sz, min_points):
    """every cluster cut on a fixed xy grid of sz metres; cells with fewer than min_points points are dropped."""
    out = []
    for c in clusters:
        key = np.floor(c[:, :2] / sz).astype(int); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
        out += [c[inv == k] for k in range(inv.max() + 1) if (inv == k).sum() >= min_points]
    return sorted(out, key=lambda q: -len(q))


def lidar_clusters(QL, seg):
    if seg.startswith(('ltile', 'btile')):
        return grid_cut(segment(QL, min_wall_len=2.0, min_points=60), float(seg[5:]) / 100, 60)
    return segment(QL, min_wall_len=2.0, min_points=60, method='dbscan' if seg in ('oracle', 'wallgt') or seg.startswith(('sfeat', 'fsam', 'yseg', 'samb', 'm2f', 'roman', 'ctomato', 'ceps', 'ctile')) else seg)


def lccp_clusters(venue, QL):
    """LiDAR clusters of LCCP (supervoxels merged by convexity, PCL), labels cached by lidar_clustering_ablation.py on the Sonata LiDAR
    points (out/sonata/<venue>_lidar.npz), which must equal QL point by point."""
    O = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'); Qc = np.load(os.path.join(O, 'sonata', f'{venue}_lidar.npz'))['coord']
    lab = np.load(os.path.join(O, 'lidar_ablation_20261119', f'lccp_{venue}.npz'))['label']; assert len(lab) == len(Qc) and np.array_equal(Qc, QL), venue
    return [QL[lab == k] for k in range(lab.max() + 1)]


def lidar_walls(QL):
    """KD-tree over the LiDAR points removed as walls."""
    return cKDTree(QL[segment(QL, min_wall_len=2.0, min_points=60, return_wall=True)[1]])


def lidar_index(LC):
    """KD-tree over the LiDAR cluster points and the cluster index of each."""
    return cKDTree(np.concatenate(LC)), np.concatenate([np.full(len(p), j) for j, p in enumerate(LC)])


def true_cluster(c, tree, LB, y0, t0, r=0.2):
    """LiDAR cluster index of every point of camera cluster c at the GT pose (-1 = no LiDAR-cluster point within r)."""
    d, k = tree.query(np.c_[c[:, :2] @ rot2(y0).T + t0, c[:, 2]], distance_upper_bound=r); ok = np.isfinite(d)
    j = np.full(len(c), -1); j[ok] = LB[k[ok]]; return j


def camera_clusters(Q, seg, gt=None, min_points=40, walls=None, cache=None):
    """gt = (tree, LB, y0, t0), needed for seg = oracle / wallgt; walls = lidar_walls(QL), needed for wallgt; cache = npz of this piece
    (coord = Q, label), needed for sfeatNN."""
    if seg.startswith(('sfeat', 'fsam', 'yseg', 'samb', 'm2f', 'roman')):             # clusters read from a cache (sonata_split.py, fsam_dump.py)
        if not os.path.exists(cache):
            return []
        z = np.load(cache); assert len(z['coord']) == len(Q) and np.allclose(z['coord'], Q), cache
        return [Q[z['label'] == k] for k in range(z['label'].max() + 1)]
    if seg == 'wallgt':
        Q = Q[~np.isfinite(walls.query(np.c_[Q[:, :2] @ rot2(gt[2]).T + gt[3], Q[:, 2]], distance_upper_bound=0.1)[0])]
    if seg.startswith(('ctile', 'btile')):              # camera DBSCAN clusters cut on a fixed xy grid of NNN / 100 m
        return grid_cut(segment(Q, min_wall_len=1.5, min_points=min_points), float(seg[5:]) / 100, min_points)
    if seg.startswith('ltile'):                         # switched case: camera = DBSCAN, LiDAR cut on the grid
        return segment(Q, min_wall_len=1.5, min_points=min_points)
    if seg.startswith('ceps'):                          # camera DBSCAN with eps = NN / 100 m, LiDAR unchanged
        return segment(Q, min_wall_len=1.5, min_points=min_points, eps=float(seg[4:]) / 100)
    cl = segment(Q, min_wall_len=1.5, min_points=min_points, method='dbscan' if seg in ('oracle', 'wallgt') else seg[1:] if seg.startswith('ctomato') else seg)
    if seg != 'oracle' or not cl:
        return cl
    out = []
    for c in cl:
        j = true_cluster(c, *gt); out += [c[j == u] for u in np.unique(j) if (j == u).sum() >= min_points]
    return sorted(out, key=lambda p: -len(p))


def consistency(cl, tree, LB, y0, t0):
    """per camera cluster: points, share with a LiDAR cluster within 0.2 m, share of those in the most frequent LiDAR cluster, that cluster."""
    rows = []
    for c in cl:
        j = true_cluster(c, tree, LB, y0, t0); m = j >= 0; n = np.bincount(j[m]) if m.any() else np.zeros(1)
        rows.append((len(c), float(m.mean()), float(n.max() / max(m.sum(), 1)), int(n.argmax()) if m.any() else -1))
    return rows
