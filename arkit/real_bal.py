"""Balanced FGW on the REAL partition (2026-12-16).
Same registrations, nodes, node cost M and structure (CS, CL, /10) as real_noicp.py (502 ARKitScenes, 145 ScanNet++, 92 Husky), one more
matcher:
  bal  balanced FGW: G 1 = 1/n over the n RGB-D clusters, G^T 1 = 1/K over the K LiDAR clusters of the map, no unmatched column;
       alpha 0.8, factorised standard structure term, 12 inits, lowest objective, row argmax.  Conditional gradient with exact line
       search as tolerant_gw.srfgw_tensor (iterations on CUDA); linear step = exact OT (POT ot.emd, host).
Stores the assignment (RGB-D cluster -> LiDAR cluster) -> out/real_bal_assign<sfx>.pkl (for the measure of real_match_acc.py) and the
pose from the matches alone + one final ICP (real_noicp.fit / icp, same rule as every matcher there) -> out/real_bal<sfx>.csv
(err0 / yaw0 / ok0 without ICP, err / yaw / ok with it).
Usage: python3 -I real_bal.py [--spp | --husky [--tag=_len50-100]]"""
import math, os, pickle, site, sys
SPP = '--spp' in sys.argv
HUSKY = '--husky' in sys.argv; TAG = next((a.split('=')[1] for a in sys.argv if a.startswith('--tag=')), '')
if SPP:
    os.environ.update(FGW_DATASET='spp', SPP_ZMAX='2', SPP_EDGE='0.05')
if HUSKY:
    os.environ['FGW_DATASET'] = 'husky'
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
sys.path.append(site.getusersitepackages())
import numpy as np, pandas as pd, torch, ot
import open3d as o3d
import open3d.core as o3c
from arkit_data import floor_z, voxel
from data_api import load_laser
from fgw_tile_registration import pose_error, rot2
from tolerant_gw import DEV

A = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(A, 'out'); ROOT = os.path.join(os.path.dirname(A), 'datasets', 'husky_ak' if HUSKY else 'scannetpp_ak' if SPP else 'arkitscenes'); H = (0.05, 2.4)
CDEV, TREG = o3c.Device('CUDA:0'), o3d.t.pipelines.registration


def balanced_fgw(M, CS, CL, alpha=0.8, n_init=12, seed=0, max_iter=500, tol=1e-9):
    """[(objective, G)]; G 1 = 1/n, G^T 1 = 1/K.  Objective, factorised structure term and line search as tolerant_gw.srfgw_tensor."""
    n, K = M.shape; w, b = np.full(n, 1.0 / n), np.full(K, 1.0 / K)
    rng = np.random.default_rng(seed); G0 = [np.outer(w, b)] + [ot.emd(w, b, rng.random(M.shape)) for _ in range(1, n_init)]
    T_ = lambda a: torch.tensor(a, dtype=torch.float64, device=DEV)
    Mt, G, CSt, CLt = T_(M), T_(np.stack(G0)), T_(CS), T_(CL); CS2, CL2 = CSt ** 2, CLt ** 2
    TG = lambda X: (X.sum(2) @ CS2.T)[:, :, None] + (X.sum(1) @ CL2.T)[:, None, :] - 2 * (CSt @ X @ CLt.T)
    f = lambda X, TX: (1 - alpha) * (Mt * X).sum((1, 2)) + alpha * (X * TX).sum((1, 2))
    T = TG(G); fo = f(G, T)
    for _ in range(max_iter):
        grad = ((1 - alpha) * Mt + 2 * alpha * T).cpu().numpy()
        D = T_(np.stack([ot.emd(w, b, np.ascontiguousarray(g_)) for g_ in grad])) - G
        TD = TG(D); qa = alpha * (D * TD).sum((1, 2)); qb = (1 - alpha) * (Mt * D).sum((1, 2)) + 2 * alpha * (D * T).sum((1, 2))
        gam = torch.where(qa > 0, (-qb / (2 * qa)).clamp(0, 1), torch.where(qa + qb < 0, torch.ones_like(qa), torch.zeros_like(qa)))
        G = G + gam[:, None, None] * D; T = T + gam[:, None, None] * TD; fn = f(G, T)
        done = ((fo - fn).abs() <= tol * fo.abs().clamp_min(1e-12)).all(); fo = fn
        if done:
            break
    return [(float(c), g) for c, g in zip(fo.cpu().numpy(), G.cpu().numpy())]


def icp(P, pose, TGT):                                   # = real_noicp.icp
    P = P[(P[:, 2] > 0.1) & (P[:, 2] < 2.0)]; src = o3d.t.geometry.PointCloud(o3c.Tensor(voxel(P, 0.08), o3c.float32, CDEV))
    T = np.eye(4); T[:2, :2] = rot2(pose[0]); T[:2, 3] = pose[1]
    for dmax in (0.5, 0.25, 0.15):
        T = TREG.icp(src, TGT, dmax, o3c.Tensor(T), TREG.TransformationEstimationPointToPoint(), TREG.ICPConvergenceCriteria(max_iteration=15)).transformation.cpu().numpy()
        y = math.atan2(T[1, 0], T[0, 0]); t = T[:2, 3].copy(); T = np.eye(4); T[:2, :2] = rot2(y); T[:2, 3] = t
    return math.atan2(T[1, 0], T[0, 0]), T[:2, 3].copy()


def fit(am, CX, CN, LX):                                 # = real_noicp.fit
    js = [j for j in np.unique(am) if j < len(LX)]
    if len(js) < 2:
        return None
    p1 = LX[js, :2]; p2 = np.array([np.average(CX[am == j, :2], axis=0, weights=CN[am == j]) for j in js])
    Hm = (p1 - p1.mean(0)).T @ (p2 - p2.mean(0)); y = math.atan2(Hm[1, 0] - Hm[0, 1], Hm[0, 0] + Hm[1, 1])
    return y, p1.mean(0) - rot2(y) @ p2.mean(0)


SFX = '_husky' + TAG if HUSKY else '_spp' if SPP else ''
V = [l.split()[0] for l in open(os.path.join(A, 'husky_venue_videos.txt' if HUSKY else 'spp_scenes.txt' if SPP else 'venue_videos.txt')) if l.strip()]
AS0 = pickle.load(open(os.path.join(O, f'real_noicp_assign{SFX}.pkl'), 'rb')); AS = {}; rows = []
for v in V:
    R0 = pd.read_csv(os.path.join(O, f'seqP_pg_prog_icp_sboot_fsam{TAG}_{v}.csv'), dtype={'video': str, 'L': str}); r = pickle.load(open(os.path.join(O, f'seqP_pg_prog_icp_sboot_fsam_log{TAG}_{v}.pkl'), 'rb')); LC, LOG = r['LC'], r['log']
    GT = pickle.load(open(os.path.join(O, f'seggt_{v}.pkl'), 'rb')); lid_all = load_laser(os.path.join(ROOT, 'laser', v)); fl = floor_z(lid_all); L_ = lid_all - [0, 0, fl]
    TGT = o3d.t.geometry.PointCloud(o3c.Tensor(voxel(L_[(L_[:, 2] > 0.1) & (L_[:, 2] < 2.0)], 0.08), o3c.float32, CDEV)); del lid_all, L_
    LX = np.array([q.mean(0) for q in LC]); K = len(LC); CL = np.linalg.norm(LX[:, None] - LX[None], axis=-1) / 10.0
    for rw in R0.itertuples():
        key = f'{rw.video}_{rw.L}_{rw.start}'; lg = LOG[key]; z = np.load(os.path.join(O, 'sonata_fsam', f'{v}_{key}.npz'))
        M = lg['M'].astype(float); n = len(M); cam = [z['coord'][z['label'] == i] for i in range(n)]; assert lg['K'] == K and (v, key) in AS0, (v, key)
        CX = np.array([p.mean(0) for p in cam]); CN = np.array([len(p) for p in cam], float); CS = np.linalg.norm(CX[:, None] - CX[None], axis=-1) / 10.0
        a = min(balanced_fgw(M, CS, CL), key=lambda s: s[0])[1].argmax(1).astype(np.int32); AS[(v, key)] = {'bal': a}
        Q = z['coord'].astype(float); y0, t0 = GT[rw.video]; p = fit(a, CX, CN, LX); e0, ye0 = pose_error(p, Q[:, :2], y0, t0)
        q = icp(Q, p, TGT) if p is not None else None; e, ye = pose_error(q, Q[:, :2], y0, t0)
        rows.append(dict(venue=v, video=rw.video, L=rw.L, start=rw.start, nodes=n, K=K, used_bal=len(set(a.tolist())),
                         err0_bal=e0, yaw0_bal=ye0, ok0_bal=int(e0 < 0.5 and ye0 < 10), err_bal=e, yaw_bal=ye, ok_bal=int(e < 0.5 and ye < 10)))
    d = pd.DataFrame([x for x in rows if x['venue'] == v]); print(v, len(d), 'no ICP', int(d.ok0_bal.sum()), '+ ICP', int(d.ok_bal.sum()), flush=True)
assert len(AS) == len(AS0), (len(AS), len(AS0))
pickle.dump(AS, open(os.path.join(O, f'real_bal_assign{SFX}.pkl'), 'wb')); d = pd.DataFrame(rows).round(4); d.to_csv(os.path.join(O, f'real_bal{SFX}.csv'), index=False)
print('Husky' + TAG if HUSKY else 'ScanNet++' if SPP else 'ARKitScenes', len(d), '| no ICP', int(d.ok0_bal.sum()), '| + ICP', int(d.ok_bal.sum()))
