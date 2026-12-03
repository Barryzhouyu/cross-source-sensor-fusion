"""Step 2 of the Sonata test (env sonata_yz, GPU).  For every npz of out/sonata (from sonata_dump.py): frozen Sonata (PTv3, facebook/sonata,
no FlashAttention) on the whole point cloud, inputs = coordinates + normals (PCA of 16 neighbours, oriented towards the cloud centroid)
+ colour 0 (the LiDAR map has no images; the camera side gets the same zero colour), per-point features mapped back to full resolution
as in the Sonata README, then averaged over each cluster label and L2-normalised.  Writes <name>_feat.npy (n_clusters, C).
Usage: ~/miniconda3/envs/sonata_yz/bin/python sonata_feat.py OUT_SONATA_DIR"""
import glob, os, sys
sys.path.insert(0, os.path.expanduser('~/fgw/ext/sonata'))
import numpy as np
import torch
from scipy.spatial import cKDTree
import sonata

torch.manual_seed(0); np.random.seed(0)
model = sonata.load('sonata', repo_id='facebook/sonata', custom_config=dict(enc_patch_size=[1024] * 5, enable_flash=False)).cuda().eval()
transform = sonata.transform.default()


def normals(P, k=16):
    _, idx = cKDTree(P).query(P, k=k); X = P[idx] - P[idx].mean(1, keepdims=True)
    n = np.linalg.eigh(np.einsum('nki,nkj->nij', X, X))[1][:, :, 0]
    n[np.einsum('ni,ni->n', n, P.mean(0) - P) < 0] *= -1
    return n.astype(np.float32)


@torch.no_grad()
def features(P):
    point = transform(dict(coord=P.astype(np.float32), color=np.zeros_like(P, dtype=np.float32), normal=normals(P)))
    point = {k: v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in point.items()}
    point = model(point)
    for _ in range(2):
        parent = point.pop('pooling_parent'); inverse = point.pop('pooling_inverse')
        parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1); point = parent
    while 'pooling_parent' in point.keys():
        parent = point.pop('pooling_parent'); inverse = point.pop('pooling_inverse'); parent.feat = point.feat[inverse]; point = parent
    return point.feat[point.inverse].float().cpu().numpy()          # back to the input points


if __name__ == '__main__':
    for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.npz'))):
        out = f[:-4] + '_feat.npy'; pout = f[:-4] + '_pfeat.npy'; lidar = f.endswith('_lidar.npz')     # LiDAR: also per-point (fp16), so
        if os.path.exists(out) and (not lidar or os.path.exists(pout)):                                # refined clusters can be pooled later
            continue
        d = np.load(f); F = features(d['coord']); lab = d['label']; n = lab.max() + 1
        if lidar:
            np.save(pout, F.astype(np.float16))
        E = np.stack([F[lab == k].mean(0) if (lab == k).any() else np.zeros(F.shape[1]) for k in range(n)]) if n > 0 else np.zeros((0, F.shape[1]))     # piece without segments (short pieces)
        np.save(out, E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9))
        print(os.path.basename(f), len(lab), 'points', n, 'clusters', F.shape[1], 'dims', flush=True)
