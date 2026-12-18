"""GPU back end (2026-12-16): the same grouped / plain 4-DoF point-to-point ICP, J and grouped
score as progressive_grouping.py (register_hyps_anchor, grouped_icp, plain_icp, J_of, grouped_score), on CUDA.
  nearest neighbour : Open3D fixed-radius hash grid (open3d.core.nns hybrid_search, 1 neighbour) = the nearest point within the gate,
                      as cKDTree.query(distance_upper_bound).  Grouped ICP: one index over all LiDAR clusters, cluster j shifted by
                      OFF * j in z, so that a point of a group assigned to j can only find points of cluster j (exact).
  batching          : every candidate (hypothesis x top-3 anchor poses) runs in one batch; each candidate keeps its own iterations,
                      stops and early exit exactly as the per-candidate loop (frozen when it converges or has < 3 matches).
  Procrustes, transforms, raster lookups (grouped score), voxel filters and J in torch (float64).
Host side: the selection logic on <= 29 anchor poses (sort, NMS 15 deg / 0.5 m) and the min over the candidates' J."""
import math, time
import numpy as np
import torch
import open3d.core as o3c
from torch.utils.dlpack import from_dlpack, to_dlpack

ST = None; _LAST = [0.0]            # --stages (2026-12-18): seconds per back-end stage of one registration, CUDA synchronised at every boundary


def tick_start():
    global ST
    ST = {}; torch.cuda.synchronize(); _LAST[0] = time.perf_counter()


def tick(k):
    if ST is None:
        return
    torch.cuda.synchronize(); n = time.perf_counter(); ST[k] = ST.get(k, 0.0) + n - _LAST[0]; _LAST[0] = n


DEV = torch.device('cuda'); OD = o3c.Device('CUDA:0'); F = torch.float64; OFF = 100.0; STAGES = (0.5, 0.25, 0.15); ITERS = 15


def o3(t):
    return o3c.Tensor.from_dlpack(to_dlpack(t.contiguous()))


def T(a):
    return torch.as_tensor(np.asarray(a), dtype=F, device=DEV)


def voxel(P, s):
    """torch version of fgw_tile_registration.voxel (Open3D legacy voxel_down_sample): grid origin = min bound - s / 2, mean per voxel."""
    k = torch.floor((P - (P.min(0).values - 0.5 * s)) / s).long(); k = k - k.min(0).values; m = k.max(0).values + 1
    _, inv = torch.unique((k[:, 0] * m[1] + k[:, 1]) * m[2] + k[:, 2], return_inverse=True); n = int(inv.max()) + 1
    return torch.zeros(n, 3, dtype=P.dtype, device=DEV).index_add_(0, inv, P) / torch.bincount(inv, minlength=n)[:, None].to(P.dtype)


class Radius:
    """GPU points P (m, 3) + one hash index per radius; query(X, r) -> (index, found) of the nearest point within r."""
    def __init__(self, P, radii):
        self.P = P; self.nn = {}
        for r in radii:
            n = o3c.nns.NearestNeighborSearch(o3(P)); n.hybrid_index(r); self.nn[r] = n

    def query(self, X, r):
        i, _, c = self.nn[r].hybrid_search(o3(X), r, 1)
        return from_dlpack(i.to_dlpack())[:, 0], from_dlpack(c.to_dlpack()) > 0


class Map:
    """Per LiDAR node set (built once per map state): cluster points, the shifted index (grouped ICP) and the plain index (whole map)."""
    def __init__(self, lid_pts):
        P = [T(p) for p in lid_pts]; lab = torch.cat([torch.full((len(p),), j, device=DEV) for j, p in enumerate(P)]); self.P = torch.cat(P)
        S = self.P.clone(); S[:, 2] += OFF * lab; self.grouped = Radius(S, STAGES); self.plain = Radius(self.P, STAGES)


_maps, _rasters = {}, {}
JIDX = None


def set_map(QL, d=0.2):
    """J index over the whole LiDAR map (QL), once per venue."""
    global JIDX
    JIDX = Radius(T(QL), (d,)); JIDX.d = d


def get_map(lid_pts):
    k = id(lid_pts)
    if k not in _maps or _maps[k][0] is not lid_pts:
        _maps[k] = (lid_pts, Map(lid_pts))
    return _maps[k][1]


def get_raster(raster):
    k = id(raster)
    if k not in _rasters or _rasters[k][0] is not raster:
        _rasters[k] = (raster, torch.as_tensor(raster.D, device=DEV), T(raster.r0), torch.as_tensor(raster.rn, device=DEV))
    return _rasters[k][1:]


def rot(y):
    """(C,) -> (C, 2, 2), as rot2."""
    c, s = torch.cos(y), torch.sin(y); return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def batch_icp(S, lab, cid, y, t, idx, shift):
    """Candidates c = 0..C-1 with points S[cid == c] (target cluster lab, shifted by OFF * lab in z when shift), start (y[c], t[c]).
    Every candidate: for d in STAGES, up to ITERS iterations of nearest neighbour within d -> Procrustes (yaw + xy); a stage ends for a
    candidate when its update is below 1e-5 rad / 1e-4 m; a candidate with < 3 matches stops for good (as grouped_icp / plain_icp)."""
    C = len(y); alive = torch.ones(C, dtype=torch.bool, device=DEV); z = S[:, 2] + (OFF * lab if shift else 0)
    for d in STAGES:
        act = alive.clone()
        for _ in range(ITERS):
            sel = act[cid]
            if not bool(sel.any()):
                break
            Ss, cs = S[sel], cid[sel]; R = rot(y)
            X = torch.cat([torch.einsum('nij,nj->ni', R[cs], Ss[:, :2]) + t[cs], z[sel][:, None]], 1)
            k, ok = idx.query(X, d); A, B, cc = Ss[ok, :2], idx.P[k[ok], :2], cs[ok]
            n = torch.bincount(cc, minlength=C).to(F); few = act & (n < 3)
            alive &= ~few; act &= ~few
            nz = n.clamp(min=1)[:, None]
            a0 = torch.zeros(C, 2, dtype=F, device=DEV).index_add_(0, cc, A) / nz; b0 = torch.zeros(C, 2, dtype=F, device=DEV).index_add_(0, cc, B) / nz
            Ac, Bc = A - a0[cc], B - b0[cc]; H = torch.zeros(C, 2, 2, dtype=F, device=DEV).index_add_(0, cc, Ac[:, :, None] * Bc[:, None, :])
            y2 = torch.atan2(H[:, 0, 1] - H[:, 1, 0], H[:, 0, 0] + H[:, 1, 1]); t2 = b0 - torch.einsum('cij,cj->ci', rot(y2), a0)
            done = (wrap(y2 - y).abs() < 1e-5) & ((t2 - t).norm(dim=1) < 1e-4)
            y = torch.where(act, y2, y); t = torch.where(act[:, None], t2, t); act &= ~done
    return y, t


def J_batch(Qs, y, t):
    """J of every pose (C,) on the voxelised RGB-D cloud Qs: share of points with no LiDAR map point within JIDX.d."""
    C, n = len(y), len(Qs); R = rot(y)
    X = torch.cat([torch.einsum('cij,nj->cni', R, Qs[:, :2]) + t[:, None], Qs[None, :, 2:].expand(C, n, 1)], 2).reshape(-1, 3)
    _, ok = JIDX.query(X, JIDX.d); return 1.0 - ok.view(C, n).to(F).mean(1)


def scores(P, wi, lj, poses_y, poses_t, raster, tau=0.3):
    """grouped_score of every pose: sum over the assigned camera clusters of the share of their points within tau of their LiDAR cluster."""
    D, r0, rn = get_raster(raster); cell = raster.cell; R = rot(poses_y)
    X = torch.einsum('pij,nj->pni', R, P) + poses_t[:, None]; ix = torch.floor((X - r0) / cell).long()
    ok = (ix[..., 0] >= 0) & (ix[..., 0] < rn[0]) & (ix[..., 1] >= 0) & (ix[..., 1] < rn[1]); ixc = torch.minimum(ix.clamp(min=0), rn - 1)
    hit = ok & (D[lj[None].expand_as(ok), ixc[..., 0], ixc[..., 1]] < tau)
    return (hit.to(F) * wi[None]).sum(1)


def register_hyps_anchor(hyps, inits, cam_pts, raster, lid_pts, Q, top=3, icp='grouped'):
    """GPU version of progressive_grouping.register_hyps_anchor (same inputs, inits = anchor_poses(...); cam_pts / Q = raw RGB-D points,
    voxelised here at 0.08 m / 0.1 m as the caller did).  Returns best (psi, t) numpy, its J, [(g, pose, J)] per hypothesis."""
    tick('anchors'); mp = get_map(lid_pts); cp = [voxel(T(p), 0.08) for p in cam_pts]; Qs = voxel(T(Q), 0.1); rec = []; tick('voxel')
    if not inits:
        return None, 1.0, rec
    iy = T([p[0] for p in inits]); it = T(np.array([p[1] for p in inits]))
    if icp == 'noguide':
        cam_all = torch.cat(cp); C = len(inits)
        S = cam_all.repeat(C, 1); cid = torch.arange(C, device=DEV).repeat_interleave(len(cam_all)); lab = torch.zeros(len(S), dtype=F, device=DEV)
        y, t = batch_icp(S, lab, cid, iy.clone(), it.clone(), mp.plain, False); J = J_batch(Qs, y, t); c = int(torch.argmin(J))
        p = (float(y[c]), t[c].cpu().numpy()); return p, float(J[c]), [({}, p, float(J[c]))]
    cxy = [torch.unique(torch.round(p[:, :2] / 0.1), dim=0) * 0.1 for p in cp]
    starts, owner = [], []                              # per hypothesis: grouped score of every anchor pose -> rank -> NMS -> top 3
    for h, g in enumerate(hyps):
        I = list(g); P = torch.cat([cxy[i] for i in I]); wi = torch.cat([torch.full((len(cxy[i]),), 1.0 / len(cxy[i]), dtype=F, device=DEV) for i in I])
        lj = torch.cat([torch.full((len(cxy[i]),), g[i], device=DEV) for i in I])
        sc = scores(P, wi, lj, iy, it, raster).cpu().numpy(); sel = []
        for k in sorted(range(len(inits)), key=lambda k: -sc[k]):
            p = inits[k]
            if all(abs(wrap(p[0] - o[0])) > math.radians(15) or np.linalg.norm(p[1] - o[1]) > 0.5 for o in sel):
                sel.append(p)
            if len(sel) == top:
                break
        starts += sel; owner += [h] * len(sel)
    tick('score')
    if not starts:
        return None, 1.0, rec
    C = len(starts); y0 = T([p[0] for p in starts]); t0 = T(np.array([p[1] for p in starts]))
    if icp == 'grouped':
        src = []
        for g in hyps:
            src.append((torch.cat([cp[i] for i in g]), torch.cat([torch.full((len(cp[i]),), g[i], dtype=F, device=DEV) for i in g])))
        S = torch.cat([src[h][0] for h in owner]); lab = torch.cat([src[h][1] for h in owner])
        cid = torch.cat([torch.full((len(src[h][0]),), c, device=DEV) for c, h in enumerate(owner)]); idx, shift = mp.grouped, True
    else:                                               # 'plain': the same starts, every RGB-D point searches the whole LiDAR map
        cam_all = torch.cat(cp); S = cam_all.repeat(C, 1); lab = torch.zeros(len(S), dtype=F, device=DEV)
        cid = torch.arange(C, device=DEV).repeat_interleave(len(cam_all)); idx, shift = mp.plain, False
    y, t = batch_icp(S, lab, cid, y0, t0, idx, shift); tick('icp'); J = J_batch(Qs, y, t).cpu().numpy(); yn, tn = y.cpu().numpy(), t.cpu().numpy(); tick('J')
    for h, g in enumerate(hyps):
        cs = [c for c in range(C) if owner[c] == h]
        if cs:
            c = min(cs, key=lambda c: J[c]); rec.append((g, (float(yn[c]), tn[c].copy()), float(J[c])))
    if not rec:
        return None, 1.0, rec
    g, p, jv = min(rec, key=lambda r: r[2]); return p, jv, rec


def icponly(Q, icp_ref_t, yaws_deg=range(0, 360, 45)):
    """Ablation icponly on the GPU: centroids aligned (whole map QL in JIDX), 8 yaw starts -> the final GPU ICP -> min J."""
    QL = JIDX.P; cQ, cL = T(Q)[:, :2].mean(0), QL[:, :2].mean(0); Qv = voxel(T(Q), 0.1); best = None
    for yd in yaws_deg:
        y = math.radians(yd); p0 = (y, (cL - torch.as_tensor(np.array([[math.cos(y), -math.sin(y)], [math.sin(y), math.cos(y)]]), dtype=F, device=DEV) @ cQ).cpu().numpy())
        p = icp_ref_t(p0); j = float(J_batch(Qv, T([p[0]]), T(p[1][None]))[0])
        if best is None or j < best[0]:
            best = (j, p)
    return best[1]
