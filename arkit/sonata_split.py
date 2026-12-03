"""Feature-aware clustering of the camera point clouds (env sonata_yz, GPU).  For every camera npz of out/sonata (coord + DBSCAN cluster
label, from sonata_dump_venue.py): frozen Sonata per-point features (sonata_feat.features), then every DBSCAN cluster is cut where the
features change: its points are binned into 0.15 m cells, cell feature = mean of the L2-normalised point features, and adjacent cells
(26-neighbourhood) are merged by average-linkage agglomerative clustering (cosine distance) until the distance exceeds TAU.  Parts with
< 40 points are dropped; clusters are numbered largest first.  Writes out/sonata_sfeat<100*TAU>/<name>.npz (coord, label) and
<name>_feat.npy (L2-normalised cluster means), the inputs of run_arkit_seq_pg_P.py --seg=sfeat<100*TAU>.
Usage: ~/miniconda3/envs/sonata_yz/bin/python sonata_split.py OUT_SONATA_DIR TAU [TAU ...] [--only=VENUE]"""
import glob, os, sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from sklearn.cluster import AgglomerativeClustering
from sonata_feat import features

SD = sys.argv[1]; TAUS = [float(a) for a in sys.argv[2:] if not a.startswith('--')]; only = next((a.split('=')[1] for a in sys.argv if a.startswith('--only=')), '')
CELL, MINP = 0.15, 40


def split(P, Fn, taus):
    """labels of the points of one DBSCAN cluster for every tau (cells of CELL m merged by feature similarity)."""
    ijk, inv = np.unique(np.floor(P / CELL).astype(int), axis=0, return_inverse=True); inv = inv.ravel(); n = len(ijk)
    if n < 2:
        return [np.zeros(len(P), int) for _ in taus]
    X = np.zeros((n, Fn.shape[1]), np.float32); np.add.at(X, inv, Fn); X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    pairs = cKDTree(ijk).query_pairs(1.8, output_type='ndarray')                 # 26-neighbourhood of the cell grid
    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)); A = A + A.T
    return [AgglomerativeClustering(n_clusters=None, distance_threshold=t, linkage='average', metric='cosine', connectivity=A).fit(X).labels_[inv] for t in taus]


for f in sorted(glob.glob(os.path.join(SD, f'{only}*.npz'))):
    name = os.path.basename(f)[:-4]; outs = [os.path.join(SD + f'_sfeat{round(100 * t):02d}', name) for t in TAUS]
    if name.endswith('_lidar') or all(os.path.exists(o + '_feat.npy') for o in outs):
        continue
    d = np.load(f); P, lab = d['coord'], d['label']; F = features(P); Fn = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)
    new = [np.full(len(P), -1) for _ in TAUS]; nxt = [0] * len(TAUS)
    for k in range(lab.max() + 1):
        m = np.where(lab == k)[0]
        for x, s in enumerate(split(P[m], Fn[m], TAUS)):
            new[x][m] = s + nxt[x]; nxt[x] += s.max() + 1
    for x, o in enumerate(outs):
        os.makedirs(os.path.dirname(o), exist_ok=True); cnt = np.bincount(new[x][new[x] >= 0]); keep = [k for k in np.argsort(-cnt, kind='stable') if cnt[k] >= MINP]
        rel = np.full(len(cnt) + 1, -1); rel[keep] = np.arange(len(keep)); L = rel[new[x]]            # index -1 -> last entry = -1
        E = np.stack([F[L == k].mean(0) for k in range(len(keep))]); np.savez(o + '.npz', coord=P, label=L)
        np.save(o + '_feat.npy', E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9))
    print(name, 'dbscan', lab.max() + 1, '->', ' '.join(f'{t}: {np.load(o + ".npz")["label"].max() + 1}' for t, o in zip(TAUS, outs)), flush=True)
