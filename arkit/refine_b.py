"""Map refinement B inside the closed loop (run_arkit_seq_pg_P.py --refine=b): the same computation as the offline map_refine_b.py
(Mask2Former panoptic segments of the accepted visits, class votes and same/different cell evidence accumulated over visits, region
merging inside every initial DBSCAN cluster, tiny groups joined to the nearest larger group, name = most voted class), but driven by the
loop itself: after every accepted visit, update() with that visit's keyframes and ESTIMATED pose, then clusters / tags are the new map.
The code below is copied from map_refine_b.py (ADE2OURS, merge_groups, the per-keyframe projection) so that the offline results stay
reproducible; keep the two in step.  Needs out/m2f_masks/<video>.npz (m2f_masks.py)."""
import glob, heapq, json, os
import numpy as np
from scipy.spatial import cKDTree
from data_api import frames          # ARKitScenes, or ScanNet++ with FGW_DATASET=spp (frame index -> NNNNNN.jpg)
from arkit_sem import CLASSES
from fgw_tile_registration import rot2

O = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
VOCAB = CLASSES + ['door', 'window', 'wall', 'floor', 'plant', 'lamp', 'curtain', 'picture']; CELL, MINP = 0.2, 30
ADE2OURS = {'cabinet': 'cabinet', 'wardrobe': 'cabinet', 'chest of drawers': 'cabinet', 'counter': 'cabinet', 'countertop': 'cabinet', 'kitchen island': 'cabinet', 'buffet': 'cabinet',
            'refrigerator': 'refrigerator', 'shelf': 'shelf', 'bookcase': 'shelf', 'stove': 'stove', 'bed': 'bed', 'sink': 'sink', 'washer': 'washer', 'toilet': 'toilet',
            'bathtub': 'bathtub', 'oven': 'oven', 'dishwasher': 'dishwasher', 'fireplace': 'fireplace', 'stool': 'stool', 'ottoman': 'stool',
            'chair': 'chair', 'armchair': 'chair', 'swivel chair': 'chair', 'seat': 'chair', 'table': 'table', 'desk': 'table', 'coffee table': 'table', 'pool table': 'table',
            'television receiver': 'tv_monitor', 'monitor': 'tv_monitor', 'crt screen': 'tv_monitor', 'screen': 'tv_monitor', 'sofa': 'sofa',
            'door': 'door', 'screen door': 'door', 'windowpane': 'window', 'wall': 'wall', 'floor': 'floor', 'rug': 'floor', 'plant': 'plant', 'flower': 'plant',
            'lamp': 'lamp', 'light': 'lamp', 'chandelier': 'lamp', 'sconce': 'lamp', 'curtain': 'curtain', 'blind': 'curtain', 'painting': 'picture', 'poster': 'picture'}
CFG = glob.glob(os.path.expanduser('~/fgw/ext/hf_yz/hub/models--facebook--mask2former-swin-large-ade-panoptic/snapshots/*/config.json'))[0]
ID = {int(k): v.strip() for k, v in json.load(open(CFG))['id2label'].items()}; CMAP = np.array([VOCAB.index(ADE2OURS[ID[i]]) if ID[i] in ADE2OURS else -1 for i in range(len(ID))])


def merge_groups(nc, pa, same, diff):
    """region merging of the cells: two adjacent groups merge if over all links of their boundary sum(same) / (sum(same) + sum(diff))
    > 0.5, the pair with the highest ratio first (links never seen together carry no evidence).  Returns the group of every cell."""
    par = list(range(nc)); B = {}
    for (a, b), s_, d_ in zip(pa, same, diff):
        if s_ + d_ > 0:
            k = (min(a, b), max(a, b)); B.setdefault(k, [0.0, 0.0]); B[k][0] += s_; B[k][1] += d_
    nb = {}
    for g, h in B:
        nb.setdefault(g, set()).add(h); nb.setdefault(h, set()).add(g)
    H = [(-s_ / (s_ + d_), g, h) for (g, h), (s_, d_) in B.items()]; heapq.heapify(H)
    while H:
        q, g, h = heapq.heappop(H)
        if par[g] != g or par[h] != h or (g, h) not in B or abs(-q - B[(g, h)][0] / sum(B[(g, h)])) > 1e-9:
            continue
        if -q <= 0.5:
            break
        par[h] = g; del B[(g, h)]; nb[g].discard(h)
        for x in nb.pop(h, set()) - {g}:
            k_old = (min(h, x), max(h, x)); sd = B.pop(k_old); nb[x].discard(h); k = (min(g, x), max(g, x))
            B.setdefault(k, [0.0, 0.0]); B[k][0] += sd[0]; B[k][1] += sd[1]; nb[g].add(x); nb[x].add(g)
            heapq.heappush(H, (-B[k][0] / sum(B[k]), k[0], k[1]))
    root = np.arange(nc)
    for i in range(nc):
        j = i
        while par[j] != j:
            j = par[j]
        root[i] = j
    return root


class RefineB:
    def __init__(self, LC):
        self.P = P = np.concatenate(LC); self.cl = cl = np.concatenate([[j] * len(c) for j, c in enumerate(LC)])
        _, cell = np.unique(np.c_[cl, np.floor(P / CELL).astype(int)], axis=0, return_inverse=True); self.cell = cell = cell.ravel(); self.nc = nc = cell.max() + 1
        cc = np.zeros((nc, 3)); np.add.at(cc, cell, P); cc /= np.bincount(cell, minlength=nc)[:, None]; ccl = np.zeros(nc, int); ccl[cell] = cl
        pa = cKDTree(cc).query_pairs(CELL * np.sqrt(3) + 1e-3, output_type='ndarray'); self.pa = pa[ccl[pa[:, 0]] == ccl[pa[:, 1]]]
        self.votes = np.zeros((len(P), len(VOCAB))); self.same = np.zeros(len(self.pa)); self.diff = np.zeros(len(self.pa))
        self.clusters, self.tags = list(LC), [None] * len(LC)

    def update(self, vdir, vid, kfs, views, pose, fc):
        """one accepted visit: its keyframes (kfs, views as run_arkit_seq_pg_P.py loads them), its estimated pose (yaw, t) and floor fc."""
        P, cell, pa, votes, same, diff, nc = self.P, self.cell, self.pa, self.votes, self.same, self.diff, self.nc; y, (tx, ty) = pose[0], pose[1]
        vg = frames(vdir, 'vga_wide'); tv = np.array([t for t, _ in vg]); names = [os.path.basename(vg[int(np.argmin(np.abs(tv - ts)))][1]) for ts, _, _ in kfs]
        Z = np.load(os.path.join(O, 'm2f_masks', vid + '.npz')); X = np.c_[(P[:, :2] - [tx, ty]) @ rot2(y), P[:, 2] + fc]
        for nm, vw in zip(names, views):
            Y = (X - vw.T[:3, 3]) @ vw.T[:3, :3]; fx, fy, cx, cy = vw.K; z = Y[:, 2]; i = np.flatnonzero((z > 0.2) & (z < 4.5)); u, v = fx * Y[i, 0] / z[i] + cx, fy * Y[i, 1] / z[i] + cy
            h, w = vw.depth.shape; ins = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1); i, u, v = i[ins], u[ins], v[ins]; i = i[np.abs(vw.depth[v.astype(int), u.astype(int)] - z[i]) < 0.15]
            Y = (X[i] - vw.Tv[:3, 3]) @ vw.Tv[:3, :3]; fx, fy, cx, cy = vw.Kv; z = Y[:, 2]; ok = z > 0.05; i, Y, z = i[ok], Y[ok], z[ok]; u, v = fx * Y[:, 0] / z + cx, fy * Y[:, 1] / z + cy
            lab = Z[nm]; h, w = lab.shape; ins = (u >= 0) & (u < w) & (v >= 0) & (v < h); i, seg = i[ins], lab[v[ins].astype(int), u[ins].astype(int)].astype(int); i, seg = i[seg > 0], seg[seg > 0]
            if not len(i):
                continue
            cls = Z['cls__' + nm][seg - 1]; c = CMAP[cls]; g = c >= 0; np.add.at(votes, (i[g], c[g]), 1)
            key, cnt = np.unique(np.c_[cell[i], seg], axis=0, return_counts=True); o = np.lexsort((-cnt, key[:, 0])); key, cnt = key[o], cnt[o]
            first = np.r_[True, key[1:, 0] != key[:-1, 0]] & (cnt >= 3); cs = np.zeros(nc, int); cs[key[first, 0]] = key[first, 1]
            a_, b_ = cs[pa[:, 0]], cs[pa[:, 1]]; both = (a_ > 0) & (b_ > 0); same[both & (a_ == b_)] += 1; diff[both & (a_ != b_)] += 1
        comp = merge_groups(nc, pa, same, diff)[cell]; sz = np.bincount(comp)
        for j in np.unique(self.cl):
            mj = self.cl == j; small = mj & (sz[comp] < MINP); big = mj & ~small
            if small.any() and big.any():
                comp[small] = comp[big][cKDTree(P[big]).query(P[small])[1]]
        ids = np.unique(comp); self.clusters = [P[comp == q] for q in ids]
        self.tags = [VOCAB[int(np.argmax(t))] if t.sum() > 0 else None for t in (votes[comp == q].sum(0) for q in ids)]
        return self.clusters, self.tags
