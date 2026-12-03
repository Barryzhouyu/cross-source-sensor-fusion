"""
Shared library of the cross-source registration pipeline (arkit/run_arkit_seq_pg_P.py): clustering (segment), node
construction (make_nodes), node costs (semantic_cost, geometric_cost), semi-relaxed FGW (srfgw), rasters (Raster) and
2-D pose helpers.  Clouds are gravity-aligned (z up, z = height above the floor) and metric; a pose is (yaw, 2-D translation).
register() is an earlier tile-based matcher, kept for the synthetic check below; it is not the pipeline.
Needs numpy, scipy, scikit-learn, open3d and torch; open_clip only for embed_crops().
`python fgw_tile_registration.py --selftest` runs a synthetic sanity check.
"""
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.signal import find_peaks
from sklearn.cluster import DBSCAN

try:
    import torch
except ImportError:                                 # FGW then runs in numpy (slow)
    torch = None

rot2 = lambda y: np.array([[math.cos(y), -math.sin(y)], [math.sin(y), math.cos(y)]])
wrap = lambda x: math.atan2(math.sin(x), math.cos(x))
lohi = lambda h: (np.percentile(h, 2), np.percentile(h, 98))


# ===================================================================================================== segmentation
def voxel(P, s):
    import open3d as o3d
    return np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(s).points)


def segment(Q, min_wall_len=2.0, min_points=60, h_top=2.0, eps=0.12, method='dbscan', return_wall=False):
    """Q: (N, 3) voxelised points, z = height above floor.  Manhattan walls removed, DBSCAN on the rest below h_top.
    Returns a list of clusters (point arrays), largest first (as seg.py; width < 0.10 m dropped).
    method (clustering of the points left after wall removal): 'dbscan' (default) | 'euclid' (connected components within eps) | 'hdbscan' (density-adaptive, no eps) |
    'smooth' (region growing: 8 nearest neighbours within eps whose normals differ by < 30 deg, connected components) |
    'tomatoNN' (persistence-based split of the DBSCAN clusters at density saddles, prominence threshold NN / 100).
    return_wall: also return the boolean mask (over Q) of the points removed as walls."""
    import open3d as o3d
    hq = Q[:, 2]; rest = np.ones(len(Q), bool)
    pcn = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Q)); pcn.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(20))
    N = np.asarray(pcn.normals); vert = (np.abs(N[:, 2]) < 0.2) & (hq > 1.3); theta = None
    if vert.sum() > 50:
        ang = np.arctan2(N[vert, 1], N[vert, 0]); theta = float(np.angle(np.mean(np.exp(4j * ang))) / 4)
        for phi in (theta, theta + np.pi / 2):
            e = np.array([np.cos(phi), np.sin(phi)]); t = np.array([-e[1], e[0]]); u = Q[:, :2] @ e; w = Q[:, :2] @ t
            sel = vert & (np.abs(N[:, :2] @ e) > 0.9)
            if sel.sum() < 30:
                continue
            hist, edges = np.histogram(u[sel], np.arange(u.min() - 0.1, u.max() + 0.15, 0.05))
            peaks, _ = find_peaks(hist, height=max(30, 0.15 * hist.max()), distance=6)
            for p in peaks:
                u0 = 0.5 * (edges[p] + edges[p + 1]); on = sel & (np.abs(u - u0) < 0.08)
                if np.ptp(w[on]) < min_wall_len or np.ptp(hq[on]) < 0.6:
                    continue
                lo, hi = np.percentile(w[on], [1, 99]); rest &= ~((np.abs(u - u0) < 0.12) & (w > lo - 0.2) & (w < hi + 0.2))
    R = Q[rest & (hq < h_top)]; out = []
    if not len(R):
        lab = np.zeros(0, int)
    elif method == 'dbscan':
        lab = DBSCAN(eps=eps, min_samples=8).fit_predict(R)
    elif method == 'euclid':                            # Euclidean cluster extraction: connected components of the points closer than eps (no density condition)
        lab = DBSCAN(eps=eps, min_samples=1).fit_predict(R)
    elif method == 'hdbscan':
        from sklearn.cluster import HDBSCAN
        lab = HDBSCAN(min_cluster_size=min_points, min_samples=8).fit_predict(R)
    elif method == 'smooth':
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree
        Nr = N[rest & (hq < h_top)]; d, j = cKDTree(R).query(R, k=9, distance_upper_bound=eps)
        i = np.repeat(np.arange(len(R)), 8); j = j[:, 1:].ravel(); ok = np.isfinite(d[:, 1:].ravel())
        ok[ok] &= np.abs(np.einsum('ij,ij->i', Nr[i[ok]], Nr[j[ok]])) > np.cos(np.radians(30))
        lab = connected_components(coo_matrix((np.ones(ok.sum()), (i[ok], j[ok])), shape=(len(R), len(R))), directed=False)[1]
    elif method.startswith('tomato'):                   # ToMATo (Chazal et al. 2013) inside every DBSCAN cluster: density = -log(distance to
        tau, kd = (float(method[6:].split('k')[0]) / 100, int((method[6:].split('k') + ['16'])[1]))   # 'tomatoNN' or 'tomatoNNkKK' (KK neighbours, default 16)
        from scipy.spatial import cKDTree
        lab0 = DBSCAN(eps=eps, min_samples=8).fit_predict(R); tr = cKDTree(R)        # cluster when its prominence (peak - saddle) is >= tau
        f = -0.5 * np.log(np.mean(tr.query(R, k=kd + 1)[0][:, 1:] ** 2, 1)); nb = tr.query_ball_point(R, eps); par = np.full(len(R), -1)

        def find(i):
            r = i
            while par[r] != r:
                r = par[r]
            while par[i] != r:
                par[i], i = r, par[i]
            return r
        for i in np.argsort(-f):
            if lab0[i] < 0:
                continue
            up = [j for j in nb[i] if par[j] >= 0]
            if not up:
                par[i] = i; continue
            ri = find(max(up, key=lambda j: f[j])); par[i] = ri
            for rj in {find(j) for j in up}:
                ri = find(i)
                if rj != ri:
                    lo, hi = (rj, ri) if f[rj] < f[ri] else (ri, rj)
                    if f[lo] - f[i] < tau:
                        par[lo] = hi
        lab = np.full(len(R), -1); ok = lab0 >= 0
        if ok.any():
            lab[ok] = np.unique([find(i) for i in np.flatnonzero(ok)], return_inverse=True)[1]
    else:
        raise ValueError(method)
    for k in sorted(set(lab) - {-1}):
        pts = R[lab == k]
        if len(pts) < min_points:
            continue
        xy = pts[:, :2] - pts[:, :2].mean(0); pr = xy @ np.linalg.eigh(np.cov(xy.T))[1]
        if np.ptp(pr[:, 0]) >= 0.10:
            out.append(pts)
    out = sorted(out, key=lambda p: -len(p))
    return (out, ~rest) if return_wall else out


# ===================================================================================================== nodes
def tile_labels(p, size=1.0, min_pts=80, cube=False):
    """~1 m tiles in the principal-axis frame of the cluster footprint; -1 = point of a dropped (< min_pts) tile.
    cube=True: 3-D cells, z (height above the floor) also cut every `size` m from the floor."""
    xy = p[:, :2] - p[:, :2].mean(0); u = np.linalg.svd(xy, full_matrices=False)[2]; s = xy @ u.T
    k = np.floor((s - s.min(0)) / size).astype(int); key = k[:, 0] * 1000 + k[:, 1]; lab = np.full(len(p), -1); n = 0
    if cube:
        key = key * 100 + np.floor(p[:, 2] / size).astype(int)
    for kk in np.unique(key):
        m = key == kk
        if m.sum() >= min_pts:
            lab[m] = n; n += 1
    if n == 0:
        lab[:] = 0; n = 1
    return lab, n


def extents(pts):
    """(n, 2): length >= width along the principal axes of each footprint."""
    out = []
    for p in pts:
        xy = p[:, :2] - p[:, :2].mean(0); pr = xy @ np.linalg.eigh(np.cov(xy.T) + 1e-12 * np.eye(2))[1]
        out.append(sorted([np.ptp(pr[:, 0]), np.ptp(pr[:, 1])], reverse=True))
    return np.array(out)


def make_nodes(clusters, emb=None, tiles=True, dim=512, cube=False):
    """clusters: list of (n, 3) point arrays (z = height above floor).
    emb: None | (K, dim) array, one embedding per cluster (tiles inherit it; zero rows = no embedding)
         | callable f(cluster_index, tile_points) -> vector or None (per-tile embeddings, e.g. LiDAR tiles).
    Returns dict: X (3-D centroids), w (weights), H (lo, hi), E (parent extents), F (unit embeddings), has, pts (tile points)."""
    ext = extents(clusters); X, n, H, E, F, has, pts = [], [], [], [], [], [], []
    for c, p in enumerate(clusters):
        if tiles:
            lab, k = tile_labels(p, cube=cube); parts = [p[lab == t] for t in range(k)]
        else:
            parts = [p]
        for q in parts:
            if not len(q):
                continue
            if callable(emb):
                f = emb(c, q)
            elif emb is not None:
                f = np.asarray(emb[c], float)
            else:
                f = None
            ok = f is not None and np.linalg.norm(f) > 1e-9
            X.append(q.mean(0)); n.append(len(q)); H.append(lohi(q[:, 2])); E.append(ext[c]); pts.append(q)
            F.append(np.asarray(f, float) / np.linalg.norm(f) if ok else np.zeros(dim)); has.append(ok)
    w = np.sqrt(np.array(n, float)); w /= w.sum()
    return {'X': np.array(X), 'w': w, 'H': np.array(H), 'E': np.array(E), 'F': np.array(F), 'has': np.array(has), 'pts': pts}


# ===================================================================================================== costs
def semantic_cost(cam, lid):
    S = 1 - cam['F'] @ lid['F'].T
    return np.where(cam['has'][:, None] & lid['has'][None], S, 0.5)


def geometric_cost(cam, lid):
    hc = (np.abs(cam['H'][:, None, 1] - lid['H'][None, :, 1]) + np.abs(cam['H'][:, None, 0] - lid['H'][None, :, 0])) / 0.4
    sz = (np.maximum(cam['E'][:, None] - lid['E'][None] - 0.2, 0) / np.array([1.0, 0.5])).sum(-1)
    return 1 - np.exp(-(hc + 0.5 * sz))


# ===================================================================================================== semi-relaxed FGW
def srfgw(M, CS, CL, w, alpha=0.8, n_init=12, seed=0, max_iter=500, tol=1e-9):
    """Batched conditional-gradient semi-relaxed FGW (square loss).  Returns [(objective, G)] for every init."""
    L = (CS[:, :, None, None] - CL[None, None]) ** 2               # L[i, i', j, j']
    rng = np.random.default_rng(seed); G0 = [w[:, None] * np.ones((1, M.shape[1])) / M.shape[1]]
    for _ in range(1, n_init):
        g = rng.random(M.shape); G0.append(g / g.sum(1, keepdims=True) * w[:, None])
    if torch is not None:
        dv = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); dt = torch.float64
        T_ = lambda a: torch.tensor(a, dtype=dt, device=dv); einsum, zeros = torch.einsum, None
        Mt, Lt, wt, G = T_(M), T_(L), T_(w), T_(np.stack(G0))
    else:
        Mt, Lt, wt, G = M, L, w, np.stack(G0); einsum = np.einsum
    TG = lambda X: einsum('abjk,nbk->naj', Lt, X)
    f = lambda X, TX: (1 - alpha) * (Mt * X).sum((1, 2)) + alpha * (X * TX).sum((1, 2))
    T = TG(G); fo = f(G, T)
    for _ in range(max_iter):
        grad = (1 - alpha) * Mt + 2 * alpha * T
        if torch is not None:
            D = torch.zeros_like(G).scatter_(2, grad.argmin(2, keepdim=True), wt[None, :, None].expand(len(G), -1, 1)) - G
        else:
            D = np.zeros_like(G); np.put_along_axis(D, grad.argmin(2)[..., None], np.broadcast_to(wt[None, :, None], (len(G), len(wt), 1)), 2); D -= G
        TD = TG(D); qa = alpha * (D * TD).sum((1, 2)); qb = (1 - alpha) * (Mt * D).sum((1, 2)) + 2 * alpha * (D * T).sum((1, 2))
        if torch is not None:
            gam = torch.where(qa > 0, (-qb / (2 * qa)).clamp(0, 1), torch.where(qa + qb < 0, torch.ones_like(qa), torch.zeros_like(qa)))
        else:
            gam = np.where(qa > 0, np.clip(-qb / (2 * np.where(qa > 0, qa, 1)), 0, 1), np.where(qa + qb < 0, 1.0, 0.0))
        G = G + gam[:, None, None] * D; T = T + gam[:, None, None] * TD; fn = f(G, T)
        done = (abs(fo - fn) <= tol * np.maximum(abs(fo), 1e-12)) if torch is None else \
            ((fo - fn).abs() <= tol * fo.abs().clamp_min(1e-12))
        fo = fn
        if done.all():
            break
    if torch is not None:
        fo, G = fo.cpu().numpy(), G.cpu().numpy()
    return [(float(c), g) for c, g in zip(fo, G)]


def procrustes(A, B, w):
    w = w / w.sum(); a0 = w @ A; b0 = w @ B; Hm = ((A - a0) * w[:, None]).T @ (B - b0)
    y = math.atan2(Hm[0, 1] - Hm[1, 0], Hm[0, 0] + Hm[1, 1]); return y, b0 - rot2(y) @ a0


# ===================================================================================================== robust pose
class Raster:
    """0.1 m distance-transform raster of every LiDAR tile's xy points (built once per map).
    bounds: optional (N, 2) xy points that define the raster extent (the lab runs used the whole map, walls included);
    the grid origin shifts the 0.1 m quantisation, which flips a few borderline inliers."""
    def __init__(self, lid, cell=0.1, pad=3.0, bounds=None):
        allp = np.concatenate(lid['pts'])[:, :2] if bounds is None else np.asarray(bounds)[:, :2]; self.cell = cell
        self.r0 = allp.min(0) - pad; self.rn = np.ceil((allp.max(0) + pad - self.r0) / cell).astype(int) + 1
        self.D = np.empty((len(lid['pts']), *self.rn), np.float32)
        for j, p in enumerate(lid['pts']):
            occ = np.zeros(self.rn, bool); ij = np.floor((p[:, :2] - self.r0) / cell).astype(int); occ[ij[:, 0], ij[:, 1]] = True
            self.D[j] = distance_transform_edt(~occ) * cell


def robust_pose(A, w, XL, M, sols, raster, fgw_cand=True, m_cand=True, tau=0.4, nmax=6, m_k=3):
    """A: camera tile xy (N, 2); w: weights; XL: LiDAR tile centroids (K, >=2); M: node cost; sols: [(obj, G)] or [].
    Returns up to nmax (psi, t), best first (NMS 15 deg / 0.5 m), and the best score."""
    N = len(A); cand = [set() for _ in range(N)]; best6 = sorted(sols, key=lambda s: s[0])[:6]; ys, ts = [], []
    if fgw_cand:
        for _, G in best6:
            for i in range(N):
                cand[i].update(int(j) for j in np.argsort(-G[i])[:2] if G[i, j] > 0.1 * G[i].sum())
            ii, jj = np.nonzero(G > 1e-6)
            if len(ii) >= 2:
                y, t = procrustes(A[ii], XL[jj, :2], G[ii, jj]); ys.append(y); ts.append(t)
    if m_cand:
        for i in range(N):
            if np.ptp(M[i]) > 0:
                cand[i].update(int(j) for j in np.argsort(M[i])[:m_k])
    if max(len(c) for c in cand) == 0:
        return [], 0.0
    K = max(len(c) for c in cand); CJ = np.full((N, K), -1)
    for i, c in enumerate(cand):
        CJ[i, :len(c)] = sorted(c)
    CI = [(i, j) for i in range(N) for j in sorted(cand[i])]
    for p in range(len(CI)):
        i1, j1 = CI[p]
        for q in range(p + 1, len(CI)):
            i2, j2 = CI[q]
            if i1 == i2 or j1 == j2:
                continue
            u = A[i2] - A[i1]; v = XL[j2, :2] - XL[j1, :2]; nu, nv = np.linalg.norm(u), np.linalg.norm(v)
            if nu < 0.5 or abs(nu - nv) > 3.0:
                continue
            y = math.atan2(v[1], v[0]) - math.atan2(u[1], u[0])
            ys.append(y); ts.append((XL[j1, :2] + XL[j2, :2]) / 2 - rot2(y) @ (A[i1] + A[i2]) / 2)
    if not ys:
        return [], 0.0
    ys = np.array(ys); ts = np.array(ts); c_, s_ = np.cos(ys), np.sin(ys)
    Xh = np.stack([c_[:, None] * A[None, :, 0] - s_[:, None] * A[None, :, 1], s_[:, None] * A[None, :, 0] + c_[:, None] * A[None, :, 1]], -1) + ts[:, None]
    ix = np.floor((Xh - raster.r0) / raster.cell).astype(int); RN = raster.rn
    inside = (ix[..., 0] >= 0) & (ix[..., 0] < RN[0]) & (ix[..., 1] >= 0) & (ix[..., 1] < RN[1])
    ix[..., 0] = np.clip(ix[..., 0], 0, RN[0] - 1); ix[..., 1] = np.clip(ix[..., 1], 0, RN[1] - 1)
    Dk = raster.D[np.maximum(CJ, 0)[None], ix[..., 0][..., None], ix[..., 1][..., None]]
    Dk = np.where((CJ[None] >= 0) & inside[..., None], Dk, np.inf); sc = ((Dk.min(-1) < tau) * w[None]).sum(1); out = []
    for h in np.argsort(-sc, kind='stable'):
        if all(abs(wrap(ys[h] - o[0])) > math.radians(15) or np.linalg.norm(ts[h] - o[1]) > 0.5 for o in out):
            out.append((float(ys[h]), ts[h].copy()))
        if len(out) == nmax:
            break
    return out, float(sc.max())


# ===================================================================================================== full pipeline
def register(cam, lid, semantic=True, use_fgw=True, alpha=0.8, raster=None, seed=0, tau=0.4):
    """cam, lid: outputs of make_nodes.  semantic=True: method S (M = 1 - cos); False: method G (M = geometry).
    Returns (psi, t) (camera xy -> LiDAR xy) or None, the ranked pose list, and the best score."""
    M = semantic_cost(cam, lid) if semantic else geometric_cost(cam, lid)
    sols = []
    if use_fgw:
        CS = np.linalg.norm(cam['X'][:, None] - cam['X'][None], axis=-1) / 10.0
        CL = np.linalg.norm(lid['X'][:, None] - lid['X'][None], axis=-1) / 10.0
        sols = [(c, G) for c, G in srfgw(M, CS, CL, cam['w'], alpha, seed=seed) if (G > 1e-6).sum() >= 2]
    raster = raster or Raster(lid)
    poses, score = robust_pose(cam['X'][:, :2], cam['w'], lid['X'], M, sols, raster, fgw_cand=use_fgw, tau=tau)
    return (poses[0] if poses else None), poses, score


def pose_error(pose, cam_xy, yaw_true, t_true):
    """centre error (m) and yaw error (deg) of pose vs the true pose, centre = mean xy of the camera piece."""
    if pose is None:
        return np.inf, np.inf
    c = cam_xy.mean(0); e = np.linalg.norm(rot2(pose[0]) @ c + pose[1] - (rot2(yaw_true) @ c + t_true))
    return float(e), abs(math.degrees(wrap(pose[0] - yaw_true)))


# ===================================================================================================== ICP, J, acceptance (paper eq. 20-21)
def cost_J(Pc, tree, pose, d=0.15):
    """J(T) (eq. 7): fraction of camera points (3-D, z = height) farther than d from the LiDAR map (cKDTree of its points)."""
    X = np.c_[Pc[:, :2] @ rot2(pose[0]).T + pose[1], Pc[:, 2]]
    return 1.0 - float(np.mean(tree.query(X, distance_upper_bound=d)[0] <= d))


def icp_refine(Pc, PL, poses, radii=(0.5, 0.25, 0.15), iters=15, offsets=(0, 30, -30, 90, -90, 180), d=0.15, max_pts=20000, seed=0):
    """Eq. (20): every ranked pose x yaw offsets about the camera centroid -> point-to-point ICP at radii 0.5/0.25/0.15 m
    (15 iterations each), projected onto (psi, t) after each radius.  Pc, PL: (n, 3) points, z = height above floor.
    Returns [(J, psi, t)] sorted by J (best first)."""
    import open3d as o3d
    from scipy.spatial import cKDTree
    reg = o3d.pipelines.registration; tree = cKDTree(PL)
    if len(Pc) > max_pts:
        Pc = Pc[np.random.default_rng(seed).choice(len(Pc), max_pts, replace=False)]
    S = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Pc)); D = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(PL))
    c = Pc[:, :2].mean(0); out = []
    for psi, t in poses:
        for off in offsets:
            o = math.radians(off); y = psi + o; tt = t + rot2(psi) @ (c - rot2(o) @ c)
            for r in radii:
                T = np.eye(4); T[:2, :2] = rot2(y); T[:2, 3] = tt
                T = reg.registration_icp(S, D, r, T, reg.TransformationEstimationPointToPoint(), reg.ICPConvergenceCriteria(max_iteration=iters)).transformation
                y = math.atan2(T[1, 0], T[0, 0]); tt = T[:2, 3].copy()
            out.append((cost_J(Pc, tree, (y, tt), d), y, tt))
    return sorted(out, key=lambda r: r[0])


def acceptance(refined, cam_xy, F0=0.4, F1=0.45, F2=0.15, dyaw=15.0, dt=0.5):
    """Eq. (21): conf = clip((1 - J - F0) / F1) * clip((J(T_riv) - J) / F2); T_riv = lowest-J refined pose whose yaw differs
    by > 15 deg or whose camera centroid moves by > 0.5 m.  Returns (conf, J, J_riv)."""
    J, y, t = refined[0]; c = cam_xy.mean(0)
    riv = [r for r in refined[1:] if abs(math.degrees(wrap(r[1] - y))) > dyaw
           or np.linalg.norm(rot2(r[1]) @ c + r[2] - rot2(y) @ c - t) > dt]
    Jr = riv[0][0] if riv else 1.0
    return float(np.clip((1 - J - F0) / F1, 0, 1) * np.clip((Jr - J) / F2, 0, 1)), J, Jr


# ===================================================================================================== CLIP (optional)
_CLIP = {}


def embed_crops(crops, device=None):
    """crops: list of RGB uint8 images -> unit mean CLIP ViT-B-16 (laion2b_s34b_b88k) image embedding (512,), or None."""
    if not crops:
        return None
    import open_clip
    from PIL import Image
    dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if 'm' not in _CLIP:
        m, _, pre = open_clip.create_model_and_transforms('ViT-B-16', pretrained='laion2b_s34b_b88k', device=dev); m.eval()
        _CLIP.update(m=m, pre=pre)
    with torch.no_grad():
        x = torch.stack([_CLIP['pre'](Image.fromarray(c)) for c in crops]).to(dev)
        f = _CLIP['m'].encode_image(x).float(); f = f / f.norm(dim=-1, keepdim=True); e = f.mean(0)
    return (e / e.norm()).cpu().numpy()


def box_crop(img, us, vs, pad=0.1):
    """axis-aligned crop around projected pixels (us, vs) with relative padding (as the lab pipeline)."""
    H, W = img.shape[:2]; x0, x1, y0, y1 = us.min(), us.max(), vs.min(), vs.max(); mx, my = pad * (x1 - x0) + 2, pad * (y1 - y0) + 2
    return img[int(max(0, y0 - my)):int(min(H, y1 + my)), int(max(0, x0 - mx)):int(min(W, x1 + mx))]


# ===================================================================================================== self-test
def _selftest():
    """Synthetic room: 6 box objects with distinct random embeddings.  The camera sees 4 of them in a rotated, shifted frame,
    with different clustering (one LiDAR object is two camera clusters).  Both methods should recover the pose."""
    rng = np.random.default_rng(1)
    def box(c, L, W, h):
        n = int(L * W * 400) + 200; p = np.c_[rng.uniform(-L / 2, L / 2, n), rng.uniform(-W / 2, W / 2, n), rng.uniform(0.05, h, n)]
        return p + np.r_[c, 0]
    objs = [box((1, 1), 2.5, 0.8, 0.9), box((4, 1.5), 0.6, 0.6, 1.0), box((1, 4), 1.2, 1.2, 0.75), box((5, 5), 3.0, 0.7, 1.8),
            box((2.5, 6.5), 0.8, 0.8, 0.5), box((6.5, 2.5), 1.5, 0.5, 1.2)]
    embs = rng.normal(size=(6, 512))
    lid = make_nodes(objs, emb=lambda c, q: embs[c] + 0.3 * rng.normal(size=512))
    y0, t0 = 0.7, np.array([3.0, -2.0])                            # true camera -> LiDAR pose
    to_cam = lambda p: np.c_[(p[:, :2] - t0) @ rot2(y0), p[:, 2]]
    seen = [0, 2, 3, 5]; cl, ce = [], []
    for k in seen:
        p = to_cam(objs[k]) + rng.normal(scale=0.02, size=objs[k].shape)
        if k == 3:                                                 # LiDAR: one cluster; camera: two clusters
            m = p[:, 0] < np.median(p[:, 0]); cl += [p[m], p[~m]]; ce += [embs[k], embs[k]]
        else:
            cl.append(p); ce.append(embs[k])
    cam = make_nodes(cl, emb=np.array(ce)); R = Raster(lid); cxy = np.concatenate(cl)[:, :2]
    for sem in (True, False):
        pose, _, s = register(cam, lid, semantic=sem, raster=R)
        e, ye = pose_error(pose, cxy, y0, t0)
        print(f"method {'S' if sem else 'G'}: error {e:.2f} m / {ye:.1f} deg, score {s:.2f} -> {'OK' if e < 0.5 and ye < 10 else 'FAIL'}")


if __name__ == '__main__':
    import sys
    if '--selftest' in sys.argv:
        _selftest()
    else:
        print(__doc__.split('0. HOW TO USE')[0] + 'Run with --selftest; see the module docstring.')
