"""Summary of the node mass ablation (run_wmass.sh, 2026-12-03), map without labels: mass of the RGB-D nodes in the semi-relaxed FGW =
uniform (uni, the paper's setting), sqrt(points) or points; optional _api = anchors ranked by the row-normalised coupling.  Per dataset
and variant:
  ok        : registrations within 0.5 m / 10 deg (ok_G after the final ICP); fixed / broken against uni, two-sided sign test;
  match     : share of the RGB-D nodes (with >= 30 % of their points on a LiDAR cluster at the true pose) that the lowest-objective
              coupling sends to their true LiDAR cluster (row argmax; 'unmatched' counts as wrong), per node and per point;
  unm       : share of all RGB-D nodes sent to the 'unmatched' column;
  anchors   : share of the (up to 8) anchors that are a node with its true LiDAR cluster;
  one-hot   : share of the rows with > 99 % of their mass on one column; size order = share of registrations whose anchor rows are
              in increasing index order (the RGB-D clusters are sorted by size, largest first).
uni is also compared with the main run (seqP_pg_prog_icp_sboot_fsam_log_cands_gonly_*).  Usage: python3 -I sum_wmass.py"""
import os, pickle
import numpy as np
import pandas as pd
from scipy.stats import binomtest

A = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(A, 'out'); P = 'seqP_pg_prog_icp_sboot_fsam_log_gonly_w'; MAIN = 'seqP_pg_prog_icp_sboot_fsam_log_cands_gonly_'
SPP = [l.strip() for l in open(os.path.join(A, 'spp_scenes.txt')) if l.strip()]; ARK = [l.split()[0] for l in open(os.path.join(A, 'venue_videos.txt')) if l.strip()]
VARS = ('uni', 'sqrt', 'pts', 'sqrt_api', 'pts_api')


def load(pfx, v):
    c = pd.read_csv(os.path.join(O, pfx + v + '.csv'), dtype={'video': str, 'L': str}); c['key'] = c.video + '_' + c.L + '_' + c.start.astype(str)
    return c.set_index('key').ok_G.astype(int)


for ds, V in (('ARKitScenes', ARK), ('ScanNet++', SPP)):
    R = {}
    for w in VARS:
        vs = [v for v in V if os.path.exists(os.path.join(O, f'{P}{w}_{v}.pkl'))]
        if not vs:
            continue
        ok = pd.concat([load(f'{P}{w}_', v) for v in vs]); s = dict(nn=0, nc=0, pn=0, pc=0, rows=0, unm=0, an=0, ac=0, hot=0, inc=0, reg=0)
        for v in vs:
            for key, L in pickle.load(open(os.path.join(O, f'{P}{w}_{v}.pkl'), 'rb'))['log'].items():
                if 'pimax' not in L:
                    continue
                gt = np.array(L['gt'], float); has = gt[:, 1] >= 0.3; tj = np.where(has, gt[:, 3], -1).astype(int); g = L['fulls'][0]
                hit = np.array([g.get(i, -2) == tj[i] for i in range(len(gt))]) & has
                s['nn'] += has.sum(); s['nc'] += hit.sum(); s['pn'] += gt[has, 0].sum(); s['pc'] += gt[hit, 0].sum(); s['rows'] += len(gt); s['unm'] += int(np.sum(L['unm']))
                s['an'] += len(L['anc']); s['ac'] += sum(tj[i] == j for i, j in L['anc']); s['hot'] += int((L['pimax'] > 0.99).sum())
                r = [i for i, _ in L['anc']]; s['inc'] += r == sorted(r); s['reg'] += 1
        R[w] = (vs, ok, s)
    if 'uni' not in R:
        continue
    u = R['uni'][1]; print(f'\n=== {ds}')
    m = pd.concat([load(MAIN, v) for v in R['uni'][0]]); print(f'uni against the main run: {len(u)} registrations, main {m.sum()}, uni {u.sum()}, different {(m.reindex(u.index) != u).sum()}')
    for w, (vs, ok, s) in R.items():
        c = u.reindex(ok.index); fx = ok.index[(c == 0) & (ok == 1)].tolist(); br = ok.index[(c == 1) & (ok == 0)].tolist()
        p = binomtest(len(fx), len(fx) + len(br), 0.5).pvalue if fx or br else 1.0
        print(f"{w:9s}: {len(vs)} venues, ok {ok.sum()} / {len(ok)} (uni on the same {c.sum()}), fixed {len(fx)}, broken {len(br)}, sign test p = {p:.2f} | match nodes {s['nc'] / s['nn']:.1%}, points {s['pc'] / s['pn']:.1%}"
              f" | unm {s['unm'] / s['rows']:.1%} | anchors {s['ac'] / s['an']:.1%} ({s['an'] / s['reg']:.1f} per reg.) | one-hot {s['hot'] / s['rows']:.1%}, size order {s['inc'] / s['reg']:.1%}")
        if w != 'uni':
            print('           fixed', fx, '\n           broken', br)
