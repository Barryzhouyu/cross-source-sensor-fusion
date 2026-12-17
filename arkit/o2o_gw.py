"""One-to-one control of the many-to-one matching (run_arkit_seq_pg_P.py --var=o2o).  Same FGW objective and the same
conditional-gradient solver as tolerant_gw.srfgw_tensor, with one more constraint: a LiDAR node takes at most one RGB-D node (the
'unmatched' column, the last one, takes any number).  The rows have equal mass, so the linear step is an assignment problem."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from tolerant_gw import DEV


def vertex(C, w):
    """cheapest assignment of the rows of C (N x K+1, last column = unmatched) that uses every real column at most once."""
    N, K = C.shape[0], C.shape[1] - 1; r, c = linear_sum_assignment(np.c_[C[:, :K], np.repeat(C[:, K:], N, 1)])
    V = np.zeros_like(C); V[r, np.minimum(c, K)] = w[r]; return V


def fgw_one2one(M, L, w, alpha=0.8, n_init=12, seed=0, max_iter=500, tol=1e-9):
    """[(objective, G)] for every init; G >= 0, G 1 = w, column sums of the real columns <= the mass of one row.
    L = (CS, CL) (2026-12-13): factorised squared-loss structure term on the first K = len(CL) columns, as tolerant_gw.srfgw_tensor; same iterates."""
    assert np.allclose(w, w[0]), 'one-to-one needs equal row masses'
    rng = np.random.default_rng(seed); G0 = [vertex(M, w)] + [vertex(rng.random(M.shape), w) for _ in range(1, n_init)]
    T_ = lambda a: torch.tensor(a, dtype=torch.float64, device=DEV)
    Mt, G = T_(M), T_(np.stack(G0))
    if isinstance(L, tuple):
        CSt, CLt = T_(L[0]), T_(L[1]); CS2, CL2 = CSt ** 2, CLt ** 2; K_ = CLt.shape[0]

        def TG(X):
            Xk = X[:, :, :K_]; out = torch.zeros_like(X)
            out[:, :, :K_] = (Xk.sum(2) @ CS2.T)[:, :, None] + (Xk.sum(1) @ CL2.T)[:, None, :] - 2 * (CSt @ Xk @ CLt.T)
            return out
    else:
        Lt = T_(L); TG = lambda X: torch.einsum('abjk,nbk->naj', Lt, X)
    f = lambda X, TX: (1 - alpha) * (Mt * X).sum((1, 2)) + alpha * (X * TX).sum((1, 2))
    T = TG(G); fo = f(G, T)
    for _ in range(max_iter):
        grad = ((1 - alpha) * Mt + 2 * alpha * T).cpu().numpy()
        D = T_(np.stack([vertex(g, w) for g in grad])) - G
        TD = TG(D); qa = alpha * (D * TD).sum((1, 2)); qb = (1 - alpha) * (Mt * D).sum((1, 2)) + 2 * alpha * (D * T).sum((1, 2))
        gam = torch.where(qa > 0, (-qb / (2 * qa)).clamp(0, 1), torch.where(qa + qb < 0, torch.ones_like(qa), torch.zeros_like(qa)))
        G = G + gam[:, None, None] * D; T = T + gam[:, None, None] * TD; fn = f(G, T)
        done = ((fo - fn).abs() <= tol * fo.abs().clamp_min(1e-12)).all(); fo = fn
        if done:
            break
    return [(float(c), g) for c, g in zip(fo.cpu().numpy(), G.cpu().numpy())]


def groups(G):
    """{RGB-D node: LiDAR node} of a solution: the one-to-one assignment that keeps the most mass (unmatched rows left out)."""
    N, K = G.shape[0], G.shape[1] - 1; r, c = linear_sum_assignment(-np.c_[G[:, :K], np.repeat(G[:, K:], N, 1)])
    return {int(i): int(j) for i, j in zip(r, c) if j < K and G[i, j] > 1e-12}
