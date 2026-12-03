"""Cluster-level registration by grouping hypotheses + grouped ICP (equations in the method note):
  coupling      balanced FGW (POT) or semi-relaxed FGW (srfgw)
  hypotheses    balanced: progressive grouping on the sorted coupling (greedy pass with LiDAR capacity k = 1, 2, 3, 4, inf:
                one-to-one, up to one-to-two, ...); semi-relaxed: argmax grouping of each
                of the lowest-objective solutions
  init          grouped correlative search over yaw (2 deg) x translation (0.1 m) by FFT: fraction of each camera cluster's
                points within tau of its assigned LiDAR cluster, summed over clusters (no centroids, no weights)
  refine        grouped ICP: nearest points only inside the assigned LiDAR cluster, yaw + xy Procrustes, truncated 0.5/0.25/0.15
  select        full-map J (fraction of camera points > 0.2 m from any LiDAR point), minimum over all hypotheses / peaks"""
import math, os, site, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
sys.path.append(site.getusersitepackages())
import numpy as np
import torch
import ot
from scipy.spatial import cKDTree
from fgw_tile_registration import srfgw, procrustes, rot2, wrap

DEV = torch.device('cpu')                                       # cuFFT of torch 1.13/cu116 fails on this GPU (Ada); FFT on CPU


def balanced_fgw(M, CS, CL, alpha=0.8):
    p = np.full(M.shape[0], 1.0 / M.shape[0]); q = np.full(M.shape[1], 1.0 / M.shape[1])
    return ot.gromov.fused_gromov_wasserstein(M, CS, CL, p, q, loss_fun='square_loss', alpha=alpha)


def progressive_hyps(G, kmax=4):
    """[{camera i: LiDAR j}]: H_k = greedy pass over the entries sorted by decreasing coupling, accepting (i, j) when camera
    cluster i is still free and LiDAR cluster j holds fewer than k camera clusters.  k = 1: one-to-one, k = 2: up to one-to-two,
    k = 3: up to one-to-three, ...; k = inf (row argmax) added last.  Duplicates removed."""
    order = [divmod(int(k), G.shape[1]) for k in np.argsort(-G.ravel(), kind='stable') if G.ravel()[k] > 1e-12]
    hyps, seen = [], set()
    for k in list(range(1, kmax + 1)) + [G.shape[0]]:
        g, cnt = {}, {}
        for i, j in order:
            if i not in g and cnt.get(j, 0) < k:
                g[i] = j; cnt[j] = cnt.get(j, 0) + 1
        key = tuple(sorted(g.items()))
        if key not in seen:
            seen.add(key); hyps.append(g)
    return hyps


def semi_hyps(sols, k=6):
    out, seen = [], set()
    for _, G in sorted(sols, key=lambda s: s[0])[:k]:
        key = tuple(int(j) for j in G.argmax(1))
        if key not in seen:
            seen.add(key); out.append({i: j for i, j in enumerate(key)})
    return out


class Searcher:
    """Grouped correlative search on the LiDAR raster (Raster from fgw_tile_registration: 0.1 m distance transforms per node)."""
    def __init__(self, raster, tau=0.3, yaw_step=2.0, chunk=12):
        self.c, self.r0 = raster.cell, raster.r0; self.K = torch.tensor(raster.D < tau, dtype=torch.float32, device=DEV)
        self.H, self.W = self.K.shape[1:]; self.yaws = np.radians(np.arange(0, 360, yaw_step)); self.chunk = chunk

    def search(self, cam_xy, g, top=3):
        """cam_xy: list of (n_i, 2) camera cluster points; g: {i: j}.  Returns up to `top` (psi, t), best first (NMS 15 deg / 0.5 m)."""
        js = sorted(set(g.values())); gi = {j: k for k, j in enumerate(js)}; c = self.c
        P, grp, wt = [], [], []
        for i, j in g.items():
            u, cnt = np.unique(np.floor(cam_xy[i] / 0.05).astype(int), axis=0, return_counts=True)
            P.append((u + 0.5) * 0.05); grp.append(np.full(len(u), gi[j])); wt.append(cnt / cnt.sum())
        P, grp, wt = np.concatenate(P), np.concatenate(grp), np.concatenate(wt)
        m = P.mean(0); half = np.linalg.norm(P - m, axis=1).max() + 2 * c; h = int(math.ceil(2 * half / c)) + 1
        Hf, Wf = self.H + h, self.W + h
        FK = torch.fft.rfft2(self.K[js], s=(Hf, Wf))                                  # (G, Hf, Wf/2+1)
        Pt = torch.tensor(P - m, dtype=torch.float32, device=DEV); gt = torch.tensor(grp, device=DEV); wtt = torch.tensor(wt, dtype=torch.float32, device=DEV)
        best = []
        for s0 in range(0, len(self.yaws), self.chunk):
            ys = torch.tensor(self.yaws[s0:s0 + self.chunk], dtype=torch.float32, device=DEV); Y = len(ys)
            cs, sn = torch.cos(ys)[:, None], torch.sin(ys)[:, None]
            ux = cs * Pt[None, :, 0] - sn * Pt[None, :, 1] + half; uy = sn * Pt[None, :, 0] + cs * Pt[None, :, 1] + half
            kx = (ux / c).floor().long().clamp(0, h - 1); ky = (uy / c).floor().long().clamp(0, h - 1)
            idx = ((torch.arange(Y, device=DEV)[:, None] * len(js) + gt[None]) * h + kx) * h + ky
            O = torch.zeros(Y * len(js) * h * h, device=DEV).scatter_add_(0, idx.ravel(), wtt.repeat(Y)).view(Y, len(js), h, h)
            corr = torch.fft.irfft2((FK[None] * torch.conj(torch.fft.rfft2(O, s=(Hf, Wf)))).sum(1), s=(Hf, Wf))   # (Y, Hf, Wf)
            v, k = corr.view(Y, -1).max(1)
            for y, vv, kk in zip(self.yaws[s0:s0 + Y], v.tolist(), k.tolist()):
                sx, sy = divmod(kk, Wf); sx = sx if sx < self.H else sx - Hf; sy = sy if sy < self.W else sy - Wf
                t = self.r0 + np.array([sx, sy]) * c + half - rot2(y) @ m
                best.append((vv, y, t))
        out = []
        for v, y, t in sorted(best, key=lambda b: -b[0]):
            if all(abs(wrap(y - o[0])) > math.radians(15) or np.linalg.norm(t - o[1]) > 0.5 for o in out):
                out.append((float(y), t))
            if len(out) == top:
                break
        return out


def grouped_icp(cam_pts, g, lid_trees, lid_pts, pose, stages=(0.5, 0.25, 0.15), iters=15):
    """cam_pts: list of (n_i, 3) camera cluster points; lid_trees / lid_pts: per LiDAR cluster.  Returns (psi, t)."""
    y, t = pose; groups = {}
    for i, j in g.items():
        groups.setdefault(j, []).append(cam_pts[i])
    groups = {j: np.concatenate(v) for j, v in groups.items()}
    for d in stages:
        for _ in range(iters):
            A, B = [], []
            for j, S in groups.items():
                X = np.c_[S[:, :2] @ rot2(y).T + t, S[:, 2]]; dist, k = lid_trees[j].query(X, distance_upper_bound=d); ok = np.isfinite(dist)
                A.append(S[ok, :2]); B.append(lid_pts[j][k[ok], :2])
            A, B = np.concatenate(A), np.concatenate(B)
            if len(A) < 3:
                return y, t
            y2, t2 = procrustes(A, B, np.ones(len(A)))
            done = abs(wrap(y2 - y)) < 1e-5 and np.linalg.norm(t2 - t) < 1e-4; y, t = y2, t2
            if done:
                break
    return y, t


def plain_icp(cam_all, lid_tree, lid_all, pose, stages=(0.5, 0.25, 0.15), iters=15):
    """control of grouped_icp (2026-11-30): the same 4-DoF point-to-point ICP (gates, iterations, Procrustes), but every RGB-D point
    searches its nearest neighbour in the whole LiDAR map (all clusters), not only in its assigned cluster."""
    y, t = pose
    for d in stages:
        for _ in range(iters):
            X = np.c_[cam_all[:, :2] @ rot2(y).T + t, cam_all[:, 2]]; dist, k = lid_tree.query(X, distance_upper_bound=d); ok = np.isfinite(dist)
            if ok.sum() < 3:
                return y, t
            y2, t2 = procrustes(cam_all[ok, :2], lid_all[k[ok], :2], np.ones(int(ok.sum())))
            done = abs(wrap(y2 - y)) < 1e-5 and np.linalg.norm(t2 - t) < 1e-4; y, t = y2, t2
            if done:
                break
    return y, t


def J_of(pose, Qs, tree_all, d=0.2):
    X = np.c_[Qs[:, :2] @ rot2(pose[0]).T + pose[1], Qs[:, 2]]
    return float(np.mean(tree_all.query(X, distance_upper_bound=d)[0] > d))


def register_hyps(hyps, cam_pts, searcher, lid_trees, lid_pts, Qs, tree_all, top=3):
    """Every hypothesis -> correlative peaks -> grouped ICP -> J.  Returns best (psi, t), its J, and [(g, pose, J)] per hypothesis."""
    cam_xy = [p[:, :2] for p in cam_pts]; rec = []
    for g in hyps:
        cands = []
        for p0 in searcher.search(cam_xy, g, top=top):
            p1 = grouped_icp(cam_pts, g, lid_trees, lid_pts, p0); cands.append((J_of(p1, Qs, tree_all), p1))
        if cands:
            jv, p = min(cands, key=lambda c: c[0]); rec.append((g, p, jv))
    if not rec:
        return None, 1.0, rec
    g, p, jv = min(rec, key=lambda r: r[2]); return p, jv, rec


def anchors_of(G):
    """H1 of the coupling: greedy one-to-one over the entries by decreasing value (distinct rows and columns), strongest first."""
    order = [divmod(int(k), G.shape[1]) for k in np.argsort(-G.ravel(), kind='stable') if G.ravel()[k] > 1e-12]; out, r, c = [], set(), set()
    for i, j in order:
        if i not in r and j not in c:
            out.append((i, j)); r.add(i); c.add(j)
    return out


def anchor_poses(anchors, cX, lX, kmax=8):
    """Initial guesses from anchors: two-anchor poses (psi = angle(v) - angle(u), t from the midpoints) over all pairs of the kmax
    strongest anchors (|u| >= 0.5 m, | |u| - |v| | <= 3 m, as the sorting step), plus one Procrustes over all of them."""
    A = anchors[:kmax]; out = []
    for a in range(len(A)):
        for b in range(a + 1, len(A)):
            (i1, j1), (i2, j2) = A[a], A[b]; u = cX[i2] - cX[i1]; v = lX[j2] - lX[j1]
            if np.linalg.norm(u) < 0.5 or abs(np.linalg.norm(u) - np.linalg.norm(v)) > 3.0:
                continue
            y = math.atan2(v[1], v[0]) - math.atan2(u[1], u[0]); out.append((y, (lX[j1] + lX[j2]) / 2 - rot2(y) @ (cX[i1] + cX[i2]) / 2))
    if len(A) >= 2:
        I, J = zip(*A); out.append(procrustes(cX[list(I)], lX[list(J)], np.ones(len(A))))
    return out


def grouped_score(pose, cam_xy, g, raster, tau=0.3):
    """sum over assigned camera clusters of the fraction of their points within tau of their assigned LiDAR cluster (raster)."""
    s = 0.0
    for i, j in g.items():
        X = cam_xy[i] @ rot2(pose[0]).T + pose[1]; ix = np.floor((X - raster.r0) / raster.cell).astype(int)
        ok = (ix[:, 0] >= 0) & (ix[:, 0] < raster.rn[0]) & (ix[:, 1] >= 0) & (ix[:, 1] < raster.rn[1])
        s += np.mean(raster.D[j][ix[ok, 0], ix[ok, 1]] < tau) * ok.mean() if ok.any() else 0.0
    return s


def register_hyps_anchor(hyps, anchors, cX, lX, cam_pts, raster, lid_trees, lid_pts, Qs, tree_all, top=3, icp='grouped'):
    """As register_hyps, but the initial guesses come from the anchors (not from the correlative search): every hypothesis ->
    anchor poses ranked by its grouped score (NMS 15 deg / 0.5 m) -> top 3 -> grouped ICP -> J.
    icp (2026-11-30 controls): 'plain' = the same starts, plain_icp instead of grouped_icp; 'noguide' = no grouping at all: every anchor
    pose -> plain_icp -> J."""
    cam_xy = [np.unique(np.round(p[:, :2] / 0.1), axis=0) * 0.1 for p in cam_pts]; inits = anchor_poses(anchors, cX, lX); rec = []
    if icp != 'grouped':
        cam_all, lid_all = np.concatenate(cam_pts), np.concatenate(lid_pts); lt = cKDTree(lid_all); picp = lambda p0: plain_icp(cam_all, lt, lid_all, p0)
    if icp == 'noguide':
        cands = [(J_of(p1, Qs, tree_all), p1) for p1 in (picp(p0) for p0 in inits)]
        if not cands:
            return None, 1.0, rec
        jv, p = min(cands, key=lambda c: c[0]); return p, jv, [({}, p, jv)]
    for g in hyps:
        ranked, sel = sorted(((grouped_score(p, cam_xy, g, raster), p) for p in inits), key=lambda x: -x[0]), []
        for _, p in ranked:
            if all(abs(wrap(p[0] - o[0])) > math.radians(15) or np.linalg.norm(p[1] - o[1]) > 0.5 for o in sel):
                sel.append(p)
            if len(sel) == top:
                break
        cands = [(J_of(p1, Qs, tree_all), p1) for p1 in ((grouped_icp(cam_pts, g, lid_trees, lid_pts, p0) if icp == 'grouped' else picp(p0)) for p0 in sel)]
        if cands:
            jv, p = min(cands, key=lambda c: c[0]); rec.append((g, p, jv))
    if not rec:
        return None, 1.0, rec
    g, p, jv = min(rec, key=lambda r: r[2]); return p, jv, rec


def progressive_variants(hyps, M, ks=(1, 2, 3)):
    """The supervisor's progressive scheme on top of a grouping: for every LiDAR cluster j keep at most k of the camera clusters
    assigned to it (the k with the lowest M[i, j]); the rest become unmatched.  k = 1 (one-to-one), 2 (up to one-to-two), 3, and
    None = the full grouping.  Returns [(k, grouping)] without duplicates."""
    out, seen = [], set()
    for g in hyps:
        for k in tuple(ks) + (None,):
            if k is None:
                h = dict(g)
            else:
                h = {}
                for j in set(g.values()):
                    mem = sorted((i for i in g if g[i] == j), key=lambda i: M[i, j])[:k]; h.update({i: j for i in mem})
            key = tuple(sorted(h.items()))
            if key not in seen and len(h) >= 2:
                seen.add(key); out.append((k, h))
    return out


if __name__ == '__main__':                                          # synthetic check: one LiDAR cluster seen as 3 camera clusters
    from fgw_tile_registration import Raster
    rng = np.random.default_rng(0)
    box = lambda x0, x1, y0, y1, n: np.c_[rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), rng.uniform(0.1, 0.8, n)]
    lid_pts = [box(0, 3, 0, .9, 3000), box(1, 2, 3, 4, 800), box(4, 4.6, 1, 1.6, 400), box(-2, -1.5, -2, 1, 600)]
    lid = dict(pts=lid_pts); R = Raster(lid); yt, tt = 0.7, np.array([1.3, -0.8])
    inv = lambda P: np.c_[(P[:, :2] - tt) @ rot2(yt), P[:, 2]]      # LiDAR -> camera frame
    s = lid_pts[0]; cam = [inv(s[s[:, 0] < .9]), inv(s[(s[:, 0] > 1.1) & (s[:, 0] < 1.9)]), inv(s[s[:, 0] > 2.1]), inv(lid_pts[1]), inv(lid_pts[3])]
    g = {0: 0, 1: 0, 2: 0, 3: 1, 4: 3}; S = Searcher(R)
    p0 = S.search([c[:, :2] for c in cam], g)[0]; p1 = grouped_icp(cam, g, [cKDTree(p) for p in lid_pts], lid_pts, p0)
    print('true', yt, tt, '| search', round(p0[0], 3), p0[1].round(2), '| icp', round(p1[0], 4), p1[1].round(3))
