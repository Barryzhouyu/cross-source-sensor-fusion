"""Semi-relaxed FGW with an arbitrary 4-D structure tensor L[i, k, j, l] (same conditional-gradient solver as
fgw_tile_registration.srfgw, which builds L = (C^S_ik - C^L_jl)^2 itself), plus the radius-tolerant tensor:
    L_ikjl = max(|C^S_ik - C^L_jl| - (r_j + r_l) / 10, 0)^2
r_j = radius of LiDAR node j (max distance of its points to its centroid).  From |d_ik - D_jl| <= e_i + e_k <= r_j + r_l at the
true grouping: deviations within the radii are not penalised (j = l: tolerance = node diameter, so many-to-one is free)."""
import numpy as np
import torch

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ITERS = []


def tolerant_tensor(CS, CL, r, scale=10.0):
    tol = (r[:, None] + r[None]) / scale
    return np.maximum(np.abs(CS[:, :, None, None] - CL[None, None]) - tol[None, None], 0) ** 2


def standard_tensor(CS, CL):
    return (CS[:, :, None, None] - CL[None, None]) ** 2


def srfgw_tensor(M, L, w, alpha=0.8, n_init=12, seed=0, max_iter=500, tol=1e-9):
    """[(objective, G)] for every init; G >= 0, G 1 = w.  L = None is allowed when alpha == 0 (structure term unused): the tensor, which
    grows as (#rows x #cols)^2, is then not needed; the iterates are the same, since every L term is multiplied by alpha.
    L = (CS, CL) (2026-12-12, complexity analysis): the standard squared-loss tensor L_ikjl = (CS_ik - CL_jl)^2 on the first K = len(CL)
    columns (further columns of M, e.g. the 'unmatched' one, have no structure term) is applied in factorised form,
        (L x X)_ij = (CS^2 r)_i + (CL^2 c)_j - 2 (CS X CL^T)_ij,   r = row sums, c = column sums of X over the K columns,
    i.e. O(N^2 K + N K^2) time and O(N^2 + K^2) memory per iteration instead of O(N^2 K^2) for the dense tensor; same iterates up to rounding.
    ITERS[-1] = number of conditional-gradient iterations of the last call."""
    assert L is not None or alpha == 0
    rng = np.random.default_rng(seed); G0 = [w[:, None] * np.ones((1, M.shape[1])) / M.shape[1]]
    for _ in range(1, n_init):
        g = rng.random(M.shape); G0.append(g / g.sum(1, keepdims=True) * w[:, None])
    T_ = lambda a: torch.tensor(a, dtype=torch.float64, device=DEV)
    Mt, wt, G = T_(M), T_(w), T_(np.stack(G0))
    if L is None:
        TG = lambda X: torch.zeros_like(X)
    elif isinstance(L, tuple):
        CSt, CLt = T_(L[0]), T_(L[1]); CS2, CL2 = CSt ** 2, CLt ** 2; K_ = CLt.shape[0]

        def TG(X):
            Xk = X[:, :, :K_]; out = torch.zeros_like(X)
            out[:, :, :K_] = (Xk.sum(2) @ CS2.T)[:, :, None] + (Xk.sum(1) @ CL2.T)[:, None, :] - 2 * (CSt @ Xk @ CLt.T)
            return out
    else:
        Lt = T_(L); TG = lambda X: torch.einsum('abjk,nbk->naj', Lt, X)
    f = lambda X, TX: (1 - alpha) * (Mt * X).sum((1, 2)) + alpha * (X * TX).sum((1, 2))
    T = TG(G); fo = f(G, T)
    for it in range(max_iter):
        grad = (1 - alpha) * Mt + 2 * alpha * T
        D = torch.zeros_like(G).scatter_(2, grad.argmin(2, keepdim=True), wt[None, :, None].expand(len(G), -1, 1)) - G
        TD = TG(D); qa = alpha * (D * TD).sum((1, 2)); qb = (1 - alpha) * (Mt * D).sum((1, 2)) + 2 * alpha * (D * T).sum((1, 2))
        gam = torch.where(qa > 0, (-qb / (2 * qa)).clamp(0, 1), torch.where(qa + qb < 0, torch.ones_like(qa), torch.zeros_like(qa)))
        G = G + gam[:, None, None] * D; T = T + gam[:, None, None] * TD; fn = f(G, T)
        done = ((fo - fn).abs() <= tol * fo.abs().clamp_min(1e-12)).all(); fo = fn
        if done:
            break
    ITERS.append(it + 1)
    return [(float(c), g) for c, g in zip(fo.cpu().numpy(), G.cpu().numpy())]


def intervals(pts, q=0.02, nmax=300, scale=10.0, seed=0):
    """[d-, d+] of every pair of point sets: the q and 1 - q quantiles of the pairwise 3-D distances (each set subsampled to nmax
    points), divided by scale.  Same set: d- = 0, d+ = its trimmed diameter."""
    from scipy.spatial.distance import cdist
    rng = np.random.default_rng(seed); S = [p[rng.choice(len(p), nmax, replace=False)] if len(p) > nmax else p for p in pts]
    n = len(S); lo, hi = np.zeros((n, n)), np.zeros((n, n))
    for a in range(n):
        for b in range(a, n):
            D = cdist(S[a], S[b]).ravel(); hi[a, b] = hi[b, a] = np.quantile(D, 1 - q) / scale
            if a != b:
                lo[a, b] = lo[b, a] = np.quantile(D, q) / scale
    return lo, hi


def containment_tensor(cam_iv, lid_iv, sigma=0.2, scale=10.0):
    """L_ikjl = (d-_L(j,l) - d-_S(i,k) - tau)_+^2 + (d+_S(i,k) - d+_L(j,l) - tau)_+^2, tau = 2 sigma / scale: how far the camera
    distance interval of the pair (i, k) sticks out of the LiDAR interval of the pair (j, l).  Zero at a partial-to-whole truth."""
    (ls, hs), (ll, hl) = cam_iv, lid_iv; tau = 2 * sigma / scale
    return np.maximum(ll[None, None] - ls[:, :, None, None] - tau, 0) ** 2 + np.maximum(hs[:, :, None, None] - hl[None, None] - tau, 0) ** 2
