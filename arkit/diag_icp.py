"""Failure diagnosis of the back end (2026-12-02, run_arkit_seq_pg_P.py --cands --log --gonly --diag): is a failure with a good start
(an anchor pose within 1 m / 30 deg before ICP) lost because (A) no candidate starts from it (grouped-score ranking), (B) a candidate starts
from it but the grouped ICP drifts away, or (C) a candidate succeeds but J picks another one?  For every candidate with a good start, the same
start is also refined by plain ICP (whole map) and by grouped ICP with the correct assignment of the same RGB-D nodes (GT LiDAR cluster),
and the stacking of the RGB-D nodes that share a LiDAR cluster is measured: share of that cluster's matched LiDAR points (within 0.15 m)
claimed by >= 2 RGB-D nodes, at the final pose and at the GT pose.  Summary: python3 -I diag_icp.py"""
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np
from scipy.spatial import cKDTree
from fgw_tile_registration import rot2
from progressive_grouping import grouped_icp, plain_icp, grouped_score, anchor_poses, anchors_of, J_of
from cand_select import variants

good = lambda e: e[0] < 1 and e[1] < 30
ok = lambda e: e[0] < 0.5 and e[1] < 10


def stacking(cam_pts, g, lid_trees, pose, d=0.15):
    """(number of LiDAR clusters shared by >= 2 RGB-D nodes, mean share of their matched LiDAR points claimed by >= 2 nodes)."""
    by, r = {}, []
    for i, j in g.items():
        by.setdefault(j, []).append(i)
    for j, I in by.items():
        if len(I) < 2:
            continue
        cnt = {}
        for i in I:
            S = cam_pts[i]; dist, k = lid_trees[j].query(np.c_[S[:, :2] @ rot2(pose[0]).T + pose[1], S[:, 2]], distance_upper_bound=d)
            for q in set(k[np.isfinite(dist)].tolist()):
                cnt[q] = cnt.get(q, 0) + 1
        if cnt:
            r.append(np.mean([c >= 2 for c in cnt.values()]))
    return sum(len(I) >= 2 for I in by.values()), (float(np.mean(r)) if r else float('nan'))


def diag(C, fulls, M, anchors, cX, lX, cam_pts, raster, lid_trees, lid_pts, Qs, tree_all, perr, gt, gtp, jsel):
    inits = anchor_poses(anchors, cX, lX); EA = [perr(p) for p in inits]; E0 = [perr(c['p0']) for c in C]; E1 = [perr(c['pose']) for c in C]
    out = dict(n_init_good=sum(map(good, EA)), n_cand=len(C), n_cand_good=sum(map(good, E0)), n_cand_ok=sum(map(ok, E1)),
               J_gt=J_of(gtp, Qs, tree_all), J_sel=C[jsel]['J'], e_sel=E1[jsel])
    out['cat'] = 'C' if out['n_cand_ok'] else 'B' if out['n_cand_good'] else 'A' if out['n_init_good'] else '-'
    cam_xy = [np.unique(np.round(p[:, :2] / 0.1), axis=0) * 0.1 for p in cam_pts]; ranks = []
    for c, k, g in variants(fulls, M):                  # rank (0 = best) of the best good anchor pose by the grouped score, per grouping
        order = np.argsort([-grouped_score(p, cam_xy, g, raster) for p in inits]); rk = [r for r, q in enumerate(order) if good(EA[q])]
        ranks.append((c, k, rk[0] if rk else -1))
    out['good_rank'] = ranks
    cam_all, lid_all = np.concatenate(cam_pts), np.concatenate(lid_pts); lt = cKDTree(lid_all); rows = []
    for q, c in enumerate(C):
        if not good(E0[q]):
            continue
        g = c['g']; st = ['ok' if gt[i][1] >= 0.3 and gt[i][3] == j else 'none' if gt[i][1] < 0.3 else 'wrong' for i, j in g.items()]
        go = {i: int(gt[i][3]) for i in g if gt[i][1] >= 0.3}
        po = grouped_icp(cam_pts, go, lid_trees, lid_pts, c['p0']) if len(go) >= 2 else None
        ns, s1 = stacking(cam_pts, g, lid_trees, c['pose']); _, sg = stacking(cam_pts, g, lid_trees, gtp)
        rows.append(dict(c=c['c'], k=c['k'], a=c['a'], n=len(g), n_ok=st.count('ok'), n_none=st.count('none'), n_wrong=st.count('wrong'),
                         e0=E0[q], e1=E1[q], J=c['J'], e_plain=perr(plain_icp(cam_all, lt, lid_all, c['p0'])),
                         e_oracle=perr(po) if po is not None else (np.inf, np.inf), J_oracle=J_of(po, Qs, tree_all) if po is not None else 1.0,
                         n_shared=ns, stack_final=s1, stack_gt=sg))
    out['good_cands'] = rows
    return out


def support(cam_pts, g, lid_trees, lid_pts, pose, d=0.15):
    """Within-cluster support of the grouped ICP (2026-12-02, --support): per LiDAR cluster j of the grouping g at the pose, per RGB-D
    node i assigned to it: n = its points, m = points with a LiDAR point of j within d (the last gate of grouped_icp), tgt = distinct
    LiDAR points they are matched to, cov = LiDAR points of j within d of the node.  union / shared = matched LiDAR points of j / those
    matched by >= 2 nodes; cov_any / cov_multi = LiDAR points within d of any node / of >= 2 nodes."""
    by, out = {}, []
    for i, j in g.items():
        by.setdefault(j, []).append(i)
    for j, I in by.items():
        cl, fr, near = {}, [], np.zeros(len(lid_pts[j]), int)
        for i in I:
            S = cam_pts[i]; X = np.c_[S[:, :2] @ rot2(pose[0]).T + pose[1], S[:, 2]]; dist, k = lid_trees[j].query(X, distance_upper_bound=d); m = np.isfinite(dist)
            u = np.unique(k[m]); c = np.isfinite(cKDTree(X).query(lid_pts[j], distance_upper_bound=d)[0]); near += c
            fr.append((int(i), len(S), int(m.sum()), len(u), int(c.sum())))
            for q in u.tolist():
                cl[q] = cl.get(q, 0) + 1
        out.append(dict(j=int(j), n_lid=len(lid_pts[j]), frags=fr, union=len(cl), shared=sum(c >= 2 for c in cl.values()), cov_any=int((near >= 1).sum()), cov_multi=int((near >= 2).sum())))
    return out


def group_check(G, fulls, cX, lX, cam_pts, perr):
    """Group anchors (2026-12-02): does a many-to-one group give a better start than its one-to-one anchor?  base = the 8 anchors as in the
    method; repl = the same anchors, but an anchor (i, j) whose RGB-D node i is grouped with others on j (full grouping g) uses the centroid of
    the whole group (all points of the nodes on j); grp = one anchor per LiDAR cluster of g (group centroid <-> LiDAR centroid), strongest
    group (summed coupling mass) first.  Union over the full groupings of the coupling solutions.  Returns counts of starts within
    1 m / 30 deg and within 0.5 m / 10 deg, and the best start error, per kind; dev = max |node centroid - mean of its points| (check)."""
    base = anchors_of(G)[:8]; P = [p[:, :2] for p in cam_pts]; mean = np.array([p.mean(0) for p in P])
    res = dict(dev=float(np.abs(mean - cX).max()), n_groups2=[], base=[perr(p) for p in anchor_poses(base, cX, lX)], repl=[], grp=[])
    for g in fulls:
        by = {}
        for i, j in g.items():
            by.setdefault(j, []).append(i)
        cg = {j: np.concatenate([P[i] for i in I]).mean(0) for j, I in by.items()}
        res['n_groups2'].append(sum(len(by.get(j, [])) >= 2 and g.get(i) == j for i, j in base))
        cX2 = cX.copy()
        for i, j in base:
            if g.get(i) == j and len(by[j]) >= 2:
                cX2[i] = cg[j]
        res['repl'] += [perr(p) for p in anchor_poses(base, cX2, lX)]
        J = sorted(by, key=lambda j: -G[by[j], j].sum())[:8]
        res['grp'] += [perr(p) for p in anchor_poses([(k, k) for k in range(len(J))], np.array([cg[j] for j in J]), lX[J])]
    for k in ('base', 'repl', 'grp'):
        E = res[k]; res[k] = dict(n=len(E), good=sum(map(good, E)), ok=sum(map(ok, E)),
                                  best=min(E, key=lambda e: max(e[0], e[1] / 30)) if E else (np.inf, np.inf))
    return res


if __name__ == '__main__':
    import os, pickle, sys
    import pandas as pd
    O = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'); pd.set_option('display.width', 250)
    S, R = [], []
    for f in sorted(os.listdir(O)):
        if f.startswith('seqP_pg_prog_icp_sboot_fsam_log_cands_gonly_diag_') and f.endswith('.pkl'):
            v = f[len('seqP_pg_prog_icp_sboot_fsam_log_cands_gonly_diag_'):-4]; csv = pd.read_csv(os.path.join(O, f[:-4] + '.csv'), dtype={'video': str, 'L': str})
            okG = {f'{x.video}_{x.L}_{x.start}': int(x.ok_G) for x in csv.itertuples()}
            for key, L in pickle.load(open(os.path.join(O, f), 'rb'))['log'].items():
                D = L['diag']; gr = [r for _, _, r in D['good_rank'] if r >= 0]
                S.append(dict(scene=v, key=key, okG=okG.get(key), cat=D['cat'], init_good=D['n_init_good'], cands=D['n_cand'], cand_good=D['n_cand_good'],
                              cand_ok=D['n_cand_ok'], best_good_rank=min(gr) if gr else -1, J_gt=round(D['J_gt'], 3), J_sel=round(D['J_sel'], 3),
                              e_sel=f"{D['e_sel'][0]:.2f}m/{D['e_sel'][1]:.0f}"))
                for r in D['good_cands']:
                    R.append(dict(key=key, **{k: r[k] for k in ('c', 'k', 'a', 'n', 'n_ok', 'n_none', 'n_wrong', 'n_shared')},
                                  e0=f"{r['e0'][0]:.2f}/{r['e0'][1]:.0f}", e1=f"{r['e1'][0]:.2f}/{r['e1'][1]:.0f}", ok1=int(ok(r['e1'])), J=round(r['J'], 3),
                                  plain=f"{r['e_plain'][0]:.2f}/{r['e_plain'][1]:.0f}", ok_plain=int(ok(r['e_plain'])),
                                  oracle=f"{r['e_oracle'][0]:.2f}/{r['e_oracle'][1]:.0f}", ok_oracle=int(ok(r['e_oracle'])), J_oracle=round(r['J_oracle'], 3),
                                  stack_final=round(r['stack_final'], 2), stack_gt=round(r['stack_gt'], 2)))
    S, R = pd.DataFrame(S), pd.DataFrame(R)
    print(S.to_string(index=False)); print()
    if len(R):
        print(R.to_string(index=False))
