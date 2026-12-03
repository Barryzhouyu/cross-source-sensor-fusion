"""SlideMatch (SLIDE-SLAM, Liu et al., T-RO 2025; official C++ backend/sloam/src/core/place_recognition.cpp, MatchMaps) in numpy, 2026-12-01.
Exhaustive search over (x, y, yaw): a detection (RGB-D) object is an inlier if some map (LiDAR) object of the SAME class lies within
match_threshold_position of it after the transform; the pose with the most inliers wins.  Indoor parameters of the repository
(params/sloam.yaml comments): xy step 0.1 m, yaw step 5 deg over [-180, 180), position threshold 0.75 m, ignore_dimension true,
min_num_inliers 5.  The search is done by voting on a 0.1 m translation grid (equivalent to the C++ loops, which test every grid
translation); ties: the C++ code keeps the first strictly better pose of its ring-wise scan from (0, 0), here the smallest ring
(1 m rings of max(|x|, |y|)), then x, y, yaw.  The C++ code returns the grid pose; here it is followed by a 4-DoF least-squares fit
on its inlier pairs (as the old Husky comparison, room2_slidematch.py) and the caller applies the same final ICP as to every method.
slidematch(Xc, Cc, Xl, Cl) -> (yaw, t, inliers) or None; X* = (n, 2) centroids, C* = class names (None = no class)."""
import math
import numpy as np

STEP, YAW_STEP, THR, MIN_INL = 0.1, 5.0, 0.75, 5


def rot2(y):
    return np.array([[math.cos(y), -math.sin(y)], [math.sin(y), math.cos(y)]])


def procrustes2(A, B):
    """yaw, t minimising |R A + t - B|."""
    ca, cb = A.mean(0), B.mean(0); H = (A - ca).T @ (B - cb); y = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    return y, cb - rot2(y) @ ca


def slidematch(Xc, Cc, Xl, Cl):
    ic = [i for i, c in enumerate(Cc) if c is not None]; jl = [j for j, c in enumerate(Cl) if c is not None]
    if len(ic) < MIN_INL or not jl:
        return None
    Xc, Cc, Xl, Cl = np.asarray(Xc)[ic], [Cc[i] for i in ic], np.asarray(Xl)[jl], [Cl[j] for j in jl]
    same = [np.flatnonzero(np.array([c == ci for c in Cl])) for ci in Cc]
    r = int(math.ceil(THR / STEP)); dy_, dx_ = np.mgrid[-r:r + 1, -r:r + 1]; disk = (np.hypot(dx_, dy_) * STEP < THR - 1e-9)
    ox, oy = dx_[disk], dy_[disk]
    span = np.abs(Xl).max() + np.abs(Xc).max() + THR + STEP                        # every candidate translation lies inside +-span
    lo = math.floor(-span / STEP); n = 2 * int(math.ceil(span / STEP)) + 1
    gx = (lo + np.arange(n)) * STEP; ring = np.floor(np.maximum(np.abs(gx)[:, None], np.abs(gx)[None]) / 1.0)
    best = None
    for k, deg in enumerate(np.arange(-180.0, 180.0, YAW_STEP)):
        Y = Xc @ rot2(math.radians(deg)).T; S = np.zeros((n, n), np.int32)
        for i, js in enumerate(same):
            if not len(js):
                continue
            c = np.round((Xl[js] - Y[i]) / STEP).astype(int) - lo                   # candidate translations of object i, grid index
            M = np.zeros((n, n), bool); ix = (c[:, 0:1] + ox[None]).ravel(); iy = (c[:, 1:2] + oy[None]).ravel()
            ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n); M[ix[ok], iy[ok]] = True
            # exact distance test for the stamped cells (the disk is on grid units around the rounded centre)
            S += M & _within(M, gx, Xl[js] - Y[i])
        s = int(S.max())
        if s <= 0:
            continue
        cand = np.argwhere(S == s); key = np.lexsort((np.full(len(cand), k), cand[:, 1], cand[:, 0], ring[cand[:, 0], cand[:, 1]]))[0]
        a, b = cand[key]; tup = (s, -ring[a, b], -a, -b, -k)
        if best is None or tup > best[0]:
            best = (tup, math.radians(deg), np.array([gx[a], gx[b]]))
    if best is None or best[0][0] < MIN_INL:
        return None
    y, t = best[1], best[2]; Y = Xc @ rot2(y).T + t; A, B = [], []
    for i, js in enumerate(same):                                                 # inlier pairs of the winning pose (first same-class map object within THR, as the C++ break)
        for j in js:
            if np.linalg.norm(Xl[j] - Y[i]) < THR:
                A.append(Xc[i]); B.append(Xl[j]); break
    if len(A) >= 2:
        y, t = procrustes2(np.array(A), np.array(B))
    return y, t, best[0][0]


def inliers(Xc, Cc, Xl, Cl, y, t):
    """SlideMatch's score of the pose (y, t): detection objects with a same-class map object within THR (failure diagnosis: score at the
    ground-truth pose vs at the selected one)."""
    Y = np.asarray(Xc) @ rot2(y).T + t; Xl = np.asarray(Xl); n = 0
    for i, c in enumerate(Cc):
        if c is None:
            continue
        js = [j for j, cl in enumerate(Cl) if cl == c]
        n += bool(js) and bool((np.linalg.norm(Xl[js] - Y[i], axis=1) < THR).any())
    return n


def _within(M, gx, C):
    """True where the grid translation is within THR of one of the candidate translations C (exact Euclidean test)."""
    ii, jj = np.nonzero(M); P = np.c_[gx[ii], gx[jj]]; d = np.full(len(P), np.inf)
    for c in C:
        d = np.minimum(d, np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]))
    out = np.zeros_like(M); out[ii[d < THR], jj[d < THR]] = True; return out
