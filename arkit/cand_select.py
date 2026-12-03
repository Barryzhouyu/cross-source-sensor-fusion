"""Candidate log for the selection ablation (run_arkit_seq_pg_P.py --cands; --var=prog, the map without labels).
all_candidates repeats register_hyps_anchor on the same hypotheses but keeps every candidate pose (hypothesis x top-3 anchor poses,
after the grouped ICP) with: c = rank of the coupling it comes from (0 = lowest FGW objective), k = one-to-k version (0 = the full
grouping), a = rank of its anchor pose by the grouped score, n = number of matches, full / f0 = the hypothesis is a full grouping /
the full grouping of coupling 0, J, score = the grouped score at the pose (sum over the matched RGB-D nodes) and the residual of the
grouped ICP (rmse and fit = RMSE and share of the matched points within 0.15 m of their LiDAR cluster).
pick: the candidate chosen by every selection rule, all on the same candidates."""
import math
import numpy as np
from fgw_tile_registration import wrap, rot2
from progressive_grouping import anchor_poses, grouped_score, grouped_icp, J_of, progressive_variants

COLS = ['c', 'k', 'a', 'n', 'full', 'f0', 'J', 'score', 'rmse', 'fit']


def variants(fulls, M):
    """[(c, k, grouping)] in the order of progressive_variants(fulls, M)."""
    out, seen = [], set()
    for c, g in enumerate(fulls):
        for k, h in progressive_variants([g], M):
            key = tuple(sorted(h.items()))
            if key not in seen:
                seen.add(key); out.append((c, 0 if k is None else k, h))
    return out


def resid(cam_pts, g, lid_trees, pose, d=0.15):
    """RMSE of the matched RGB-D points within d of their LiDAR cluster, and their share (the last stage of grouped_icp)."""
    groups = {}
    for i, j in g.items():
        groups.setdefault(j, []).append(cam_pts[i])
    dd = []
    for j, v in groups.items():
        S = np.concatenate(v); dd.append(lid_trees[j].query(np.c_[S[:, :2] @ rot2(pose[0]).T + pose[1], S[:, 2]], distance_upper_bound=d)[0])
    dd = np.concatenate(dd); ok = np.isfinite(dd)
    return (float(np.sqrt(np.mean(dd[ok] ** 2))) if ok.any() else d), float(ok.mean())


def all_candidates(fulls, M, anchors, cX, lX, cam_pts, raster, lid_trees, lid_pts, Qs, tree_all, top=3, score=None):
    cam_xy = [np.unique(np.round(p[:, :2] / 0.1), axis=0) * 0.1 for p in cam_pts]; inits = anchor_poses(anchors, cX, lX); out = []; score = score or grouped_score     # score: ranks the anchor poses of a grouping (--qbi: bi_score)
    for c, k, g in variants(fulls, M):
        ranked, sel = sorted(((score(p, cam_xy, g, raster), p) for p in inits), key=lambda x: -x[0]), []
        for _, p in ranked:
            if all(abs(wrap(p[0] - o[0])) > math.radians(15) or np.linalg.norm(p[1] - o[1]) > 0.5 for o in sel):
                sel.append(p)
            if len(sel) == top:
                break
        for a, p0 in enumerate(sel):
            p1 = grouped_icp(cam_pts, g, lid_trees, lid_pts, p0); rm, fit = resid(cam_pts, g, lid_trees, p1)
            out.append(dict(c=c, k=k, a=a, n=len(g), g=g, p0=p0, full=int(any(g == f for f in fulls)), f0=int(g == fulls[0]), pose=p1, J=J_of(p1, Qs, tree_all),
                            score=grouped_score(p1, cam_xy, g, raster), rmse=rm, fit=fit))
    return out


def bi_score(cam_pts, lid_pts, Qs, tau=0.3):
    """Many-to-one group consistency score (2026-12-02 test, --qbi): for every LiDAR cluster j of the grouping, with its group = the n_j
    RGB-D clusters assigned to it,  n_j * sqrt(F_j * R_j);  F_j = forward support = mean over the group of the share of a cluster's
    points within tau of L_j (the terms of grouped_score, so sum_j n_j F_j = grouped_score);  R_j = reverse support = among the points
    of L_j that the RGB-D piece reaches at this pose (within tau of any piece point), the share within tau of a point of the group
    (0 if the piece reaches none).  All in xy on 0.1 m cells, as grouped_score.  Returns score(pose, cam_xy, g, raster)."""
    from scipy.spatial import cKDTree
    cell = lambda P: np.unique(np.round(P[:, :2] / 0.1), axis=0) * 0.1
    piece = cKDTree(cell(Qs)); ct = [cKDTree(cell(p)) for p in cam_pts]; lxy = [cell(p) for p in lid_pts]

    def score(pose, cam_xy, g, raster):
        by, s = {}, 0.0
        for i, j in g.items():
            by.setdefault(j, []).append(i)
        for j, I in by.items():
            F = grouped_score(pose, cam_xy, {i: j for i in I}, raster, tau) / len(I); X = (lxy[j] - pose[1]) @ rot2(pose[0])      # L_j in the RGB-D frame
            X = X[np.isfinite(piece.query(X, distance_upper_bound=tau)[0])]
            R = float(np.any([np.isfinite(ct[i].query(X, distance_upper_bound=tau)[0]) for i in I], axis=0).mean()) if len(X) else 0.0
            s += len(I) * math.sqrt(F * R)
        return s
    return score


def pick(C, E):
    """{rule: index of the chosen candidate or None}.  E = [(e_t, e_r)]: GT errors of the candidates, used by 'oracle' only.
    J = the method; score / score_sum = grouped score per match / summed; rmse / fit = residual of the grouped ICP;
    first = no selection (coupling 0, full grouping, best anchor pose); c0 / full / a0 = J among the candidates of coupling 0 /
    of the full groupings / of the best anchor pose only; oracle = lowest GT error (analysis only)."""
    I = list(range(len(C))); best = lambda S, f: min(S, key=f) if S else None                       # ties: the first, as register_hyps_anchor
    return dict(J=best(I, lambda i: C[i]['J']), score=best(I, lambda i: -C[i]['score'] / C[i]['n']), score_sum=best(I, lambda i: -C[i]['score']),
                rmse=best(I, lambda i: C[i]['rmse']), fit=best(I, lambda i: -C[i]['fit']),
                first=best([i for i in I if C[i]['f0'] and C[i]['a'] == 0], lambda i: 0),
                c0=best([i for i in I if C[i]['c'] == 0], lambda i: C[i]['J']), full=best([i for i in I if C[i]['full']], lambda i: C[i]['J']),
                a0=best([i for i in I if C[i]['a'] == 0], lambda i: C[i]['J']), oracle=best(I, lambda i: max(E[i][0] / 0.5, E[i][1] / 10.0)))
