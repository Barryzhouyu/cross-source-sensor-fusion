"""[pose-saving copy: every piece row also stores pose_G / pose_ours = "psi tx ty" after ICP] Closed loop (no ideal labels) with the SLIDE METHOD on whole clusters: FGW coupling -> grouping hypotheses -> anchor initial
guesses -> grouped ICP -> min J; then GPU 4-DoF ICP and the J gate.  Map building as run_arkit_seq_cand.py (accepted visits add
crops at the estimated pose; clusters split by class names); LiDAR nodes for registration = the refined clusters.
Usage: python3 -I run_arkit_seq_pg.py ROOT VENUE VIDEO [VIDEO ...] --icp --var=semi|bal|part|prog|semonly|icponly  -> out/seqP_pg_<var>_icp_<venue>.csv/.pkl
chain = progressive refinement: per A2 grouping, k = 1 from the anchor starts, its grouped-ICP result is the start of k = 2, then k = 3,
full; min J over the chain ends.  chainv = the same, but a stage is kept only if it lowers J (else the previous pose is kept).
--var=o2o: control of the many-to-one matching: same FGW objective and back end, but a LiDAR node takes at most one RGB-D node.
--len=50,100: the pieces have these numbers of keyframes instead of 150 and the full video (length sweep).
--gicp=plain|noguide: controls of grouped ICP (same coupling and anchor poses): plain = the same top-3 starts per grouping, ICP against the
  whole LiDAR map instead of the assigned clusters; noguide = no grouping at all, every anchor pose -> plain ICP -> min J.  Suffix _<x>icp.
--lseg=hdbscan|smooth|lccp: clustering of the LiDAR side only (the RGB-D side stays as --seg says): HDBSCAN, normal-based region growing
  or LCCP (cached labels, seg_variants.lccp_clusters) instead of DBSCAN.
--featlog: for every node cost M that is computed, store per RGB-D node the rank of its true LiDAR node (pkl key 'featlog'); the results do not change.
--asw: alpha = 0 (no structure term) once the map has labels (M from CLIP); alpha = 0.8 on the map without labels as usual.
--nogate: the J gate is off, every visit updates the map with its estimated pose.
--flip=180|4|180m|4m (2026-12-14): if J of the returned pose is above the gate, the registered cloud turned by 180 deg (4: 90, 180, 270) about its own
  centroid (m: also about the centroid and the box centre of the LiDAR map)
  is refined by the final ICP as well, lowest J wins (180-deg ambiguity of the Husky lab).  Timed with the registration.  Suffix _flip<x>.
--w=uni|sqrt|pts (2026-12-03, run_wmass.sh): mass of the RGB-D nodes in the semi-relaxed FGW = uniform (the default, uni only adds the log and the
  suffix), sqrt(points) or points; with --log also the largest share of every node's mass on one column and the 8 anchors.  Suffix _w<x>.
--arank=pi: the anchors are ranked by the row-normalised coupling G_ij / w_i instead of G_ij (the same order when the mass is uniform).  Suffix _api.
--refine=b: map refinement B (refine_b.py: Mask2Former segments, evidence accumulated over the accepted visits, region merging) instead of
  refinement A; the LiDAR clusters of the refined map still carry the pooled CLIP embeddings of their best views for the labelled-map cost.
--gpu (2026-12-16): the back end on CUDA (gpu_icp.py): grouped / plain ICP, grouped score, J, voxel filters, icponly; the LiDAR cluster
  features pooled once per map state.  Suffix _gpu.  --icpstarts=N (with --var=icponly --gpu): N yaw starts evenly spaced instead of 8.  Suffix _stN.
--dense: the structure term as the dense (n x n x K+1 x K+1) tensor, as in all runs before 2026-12-13; default since then = factorised form
  (same couplings, see tolerant_gw.srfgw_tensor).  Suffix _dense.
--cands (with --var=prog): on the map without labels, log every candidate pose and the result of every selection rule (cand_select.py).
Ablations: semonly = prog with alpha = 0 (no GW structure term, node cost M only); icponly = no matching: centroids aligned, 8 yaw starts
(every 45 deg), global ICP from each, min J.
prog1 = prog with only the lowest-objective semi-relaxed solution (one grouping instead of up to 6 local solutions).
--sonata=boot: the Sonata cost (sonata_feat.py, cached in out/sonata) replaces M_geo when the map has no labels; --sonata=all: Sonata
cost always (CLIP only labels the map).  Output suffix _sboot / _sall.
--seg=hdbscan|smooth|oracle|wallgt: clustering variant of seg_variants.py instead of DBSCAN (oracle = camera clusters cut by the LiDAR
clusters at the GT pose, wallgt = camera walls removed with the LiDAR walls at the GT pose; both diagnostics; sfeatNN = camera clusters
cut where the Sonata features change, sonata_split.py); camera Sonata features from out/sonata_<seg> (seg_dump.py + sonata_feat.py).  Output suffix _<seg>."""
import csv, glob, os, sys, time
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Polygon
from scipy.spatial import ConvexHull, cKDTree
from sklearn.metrics import adjusted_rand_score
from arkit_data import floor_z, gt_pose2d, voxel
from arkit_sem import best_crops, embed, mean_embedding, embed_text, CLASSES, box_index
from data_api import Traj, keyframes, load_laser, gt_transform, load_views, gt_boxes          # ARKitScenes, or ScanNet++ with FGW_DATASET=spp
from fgw_tile_registration import segment, make_nodes, tile_labels, Raster, pose_error, rot2, semantic_cost, geometric_cost, srfgw
from progressive_grouping import balanced_fgw, progressive_hyps, semi_hyps, anchors_of, register_hyps_anchor, progressive_variants, anchor_poses, grouped_score, grouped_icp, J_of
from fgw_tile_registration import wrap
from tolerant_gw import srfgw_tensor, standard_tensor
from seg_variants import lccp_clusters, lidar_clusters, lidar_index, lidar_walls, camera_clusters, consistency

ICP = '--icp' in sys.argv; VAR = next((a.split('=')[1] for a in sys.argv if a.startswith('--var=')), 'semi'); args = [a for a in sys.argv[1:] if not a.startswith('--')]      # --icp: output = matcher + 4-DoF ICP (README), J gate on it
root, venue, videos = args[0], args[1], sorted(args[2:]); SUF = '_icp' if ICP else ''
SON = next((a.split('=')[1] for a in sys.argv if a.startswith('--sonata=')), None); SUF += f'_s{SON}' if SON else ''   # --sonata=boot|all
SEG = next((a.split('=')[1] for a in sys.argv if a.startswith('--seg=')), 'dbscan'); SUF += f'_{SEG}' if SEG != 'dbscan' else ''
LSEG = next((a.split('=')[1] for a in sys.argv if a.startswith('--lseg=')), None); SUF += f'_l{LSEG}' if LSEG else ''        # --lseg=hdbscan|smooth: LiDAR clustering only (ablation)
REV = '--dir=rev' in sys.argv; SUF += '_rev' if REV else ''          # --dir=rev: switched roles, many LiDAR nodes -> one RGB-D node (reg_rev)
LOGF = '--log' in sys.argv; SUF += '_log' if LOGF else ''; LOG = {}; CANDS = '--cands' in sys.argv; SUF += '_cands' if CANDS else ''; NOGATE = '--nogate' in sys.argv; SUF += '_nogate' if NOGATE else ''; ASW = '--asw' in sys.argv; SUF += '_asw' if ASW else ''; RB = '--refine=b' in sys.argv; SUF += '_rb' if RB else ''; FEATLOG = '--featlog' in sys.argv; SUF += '_featlog' if FEATLOG else ''; FLOG = []      # --log: per registration on the map without labels, the groupings, every hypothesis with its J, and the GT of the camera clusters
GICP = next((a.split('=')[1] for a in sys.argv if a.startswith('--gicp=')), 'grouped'); SUF += f'_{GICP}icp' if GICP != 'grouped' else ''
GONLY = '--gonly' in sys.argv; SUF += '_gonly' if GONLY else ''
WMODE = next((a.split('=')[1] for a in sys.argv if a.startswith('--w=')), None); SUF += f'_w{WMODE}' if WMODE else ''; ARANK = '--arank=pi' in sys.argv; SUF += '_api' if ARANK else ''   # --w / --arank=pi (2026-12-03): node mass ablation, see the docstring
FLIP = next((x.split('=')[1] for x in sys.argv if x.startswith('--flip=')), None); SUF += f'_flip{FLIP}' if FLIP else ''   # --flip=180|4 (2026-12-14), see the docstring
RETRY = '--retry' in sys.argv; SUF += '_retry' if RETRY else ''; QBI = '--qbi' in sys.argv; SUF += '_qbi' if QBI else ''; SUPPORT = '--support' in sys.argv; SUF += '_support' if SUPPORT else ''; DIAG = '--diag' in sys.argv; SUF += '_diag' if DIAG else ''; GDIAG = '--gdiag' in sys.argv; SUF += '_gdiag' if GDIAG else ''; DIAGK = set(os.environ.get('DIAG_KEYS', '').split()); SUF += '_keys' if DIAGK and SUPPORT else ''   # --diag (2026-12-02, diag_icp.py): failure diagnosis of the back end; DIAG_KEYS = only these pieces
TIMING = '--timing' in sys.argv; SUF += '_timing' if TIMING else ''; GPU = '--gpu' in sys.argv; SUF += '_gpu' if GPU else ''; NST = next((int(a.split('=')[1]) for a in sys.argv if a.startswith('--icpstarts=')), None); SUF += f'_st{NST}' if NST else '';      # --gpu (2026-12-16): back end on CUDA (gpu_icp.py)
STAGES = '--stages' in sys.argv and GPU; SUF += '_stages' if STAGES else ''      # --stages (with --gpu --timing, 2026-12-18): seconds per back-end stage, columns st_<stage>
RTAG = next((a.split('=')[1] for a in sys.argv if a.startswith('--tag=')), None); SUF += f'_{RTAG}' if RTAG else ''      # --tag=X: extra suffix, so a rerun never overwrites earlier outputs
REFSTATS = '--refstats' in sys.argv; SUF += '_refstats' if REFSTATS else '';      # --refstats (2026-12-13): no registration; per piece, at the reference pose: J_ref, footprint, share of the map footprint, RGB-D nodes
DENSE = '--dense' in sys.argv; SUF += '_dense' if DENSE else ''     # --dense (2026-12-13): dense 4-D structure tensor as before (default now factorised)
SLIDE = '--slide' in sys.argv; SUF += '_slide' if SLIDE else ''      # --slide (2026-12-01): SlideMatch (slidematch.py) on every piece registered on the LABELLED map, same nodes / CLIP class names / map state as ours, + the same final ICP -> err/yaw/ok/inl/sec_slide; the map-without-labels registrations (G) are skipped (they do not change the map)      # --timing (2026-12-01): per registration the back-end seconds (column sec_G / sec_ours)      # --gonly (2026-11-30): only the registrations on the map without labels (ok_G); no labelled map, no map update   # --gicp=plain|noguide (2026-11-30): controls of grouped ICP, see progressive_grouping.register_hyps_anchor
LENGTHS = [150, 'all']; H = (0.05, 2.4)
LENA = next((a.split('=')[1] for a in sys.argv if a.startswith('--len=')), None)             # --len=50,100: pieces of these lengths instead (length sweep)
if LENA:
    LENGTHS = [int(x) for x in LENA.split(',')]; SUF += '_len' + LENA.replace(',', '-')
VOCAB = CLASSES + ['door', 'window', 'wall', 'floor', 'plant', 'lamp', 'curtain', 'picture']; J_GATE, J_DO = 0.2, 0.2
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')

lid_all = load_laser(os.path.join(root, 'laser', venue)); fl = floor_z(lid_all)
if ICP:                                                  # same 4-DoF ICP as fgw_methods/common.refine_icp, on the GPU (open3d tensor)
    import math, open3d as o3d, open3d.core as o3c
    CDEV = o3c.Device('CUDA:0'); TREG = o3d.t.pipelines.registration; L_ = lid_all - [0, 0, fl]
    TGT = o3d.t.geometry.PointCloud(o3c.Tensor(voxel(L_[(L_[:, 2] > 0.1) & (L_[:, 2] < 2.0)], 0.08), o3c.float32, CDEV))


LFC = {}
if GPU:
    import gpu_icp
    from progressive_grouping import anchor_poses as PG_anchor_poses


def icp_ref(P, pose):
    if not ICP or pose is None:
        return pose
    if GPU:                                             # --gpu: height filter and voxel filter on the GPU
        P_ = gpu_icp.T(P); P_ = P_[(P_[:, 2] > 0.1) & (P_[:, 2] < 2.0)]; src = o3d.t.geometry.PointCloud(gpu_icp.o3(gpu_icp.voxel(P_, 0.08).float()))
    else:
        P = P[(P[:, 2] > 0.1) & (P[:, 2] < 2.0)]; src = o3d.t.geometry.PointCloud(o3c.Tensor(voxel(P, 0.08), o3c.float32, CDEV))
    T = np.eye(4); T[:2, :2] = rot2(pose[0]); T[:2, 3] = pose[1]
    for dmax in (0.5, 0.25, 0.15):
        T = TREG.icp(src, TGT, dmax, o3c.Tensor(T), TREG.TransformationEstimationPointToPoint(), TREG.ICPConvergenceCriteria(max_iteration=15)).transformation.cpu().numpy()
        y = math.atan2(T[1, 0], T[0, 0]); t = T[:2, 3].copy(); T = np.eye(4); T[:2, :2] = rot2(y); T[:2, 3] = t
    return math.atan2(T[1, 0], T[0, 0]), T[:2, 3].copy()


def jscore(Q, p):
    if GPU:
        return float(gpu_icp.J_batch(gpu_icp.T(Q), gpu_icp.T([p[0]]), gpu_icp.T(np.asarray(p[1])[None]))[0])
    X = np.c_[Q[:, :2] @ rot2(p[0]).T + p[1], Q[:, 2]]; return float(np.mean(TQ.query(X, distance_upper_bound=J_DO)[0] > J_DO))


def flip_rescue(Q, p):
    """--flip: if J of the returned pose is above the gate, also try it turned about the centroid of the RGB-D points (180 deg, or 90/180/270),
    each refined by the same final ICP; the lowest J wins (the original pose included)."""
    if not FLIP or p is None:
        return p
    j0 = jscore(Q, p)
    if j0 <= J_GATE:
        return p
    best = (j0, p); R0_ = rot2(p[0])
    for th in ((np.pi,) if FLIP.startswith('180') else (np.pi / 2, np.pi, 3 * np.pi / 2)):
        for o in (R0_ @ Q[:, :2].mean(0) + p[1],) + ((QL[:, :2].mean(0), (QL[:, :2].min(0) + QL[:, :2].max(0)) / 2) if FLIP.endswith('m') else ()):
            y = p[0] + th; q = icp_ref(Q, (y, rot2(th) @ (p[1] - o) + o)); j = jscore(Q, q)          # the registered cloud turned by th about o
            if j < best[0]:
                best = (j, q)
    return best[1]


QL = lid_all - [0, 0, fl]; QL = QL[(QL[:, 2] > H[0]) & (QL[:, 2] < H[1])]; TQ = cKDTree(QL); gpu_icp.set_map(QL) if GPU else None; MAPC = {tuple(c) for c in np.floor(QL[:, :2] / 0.25).astype(int)}      # MAPC: 0.25 m cells of the map (--refstats)
LC = lccp_clusters(venue, QL) if LSEG == 'lccp' else lidar_clusters(QL, LSEG or SEG); GTI = lidar_index(LC); WT = lidar_walls(QL) if SEG == 'wallgt' else None; lid0 = make_nodes(LC, tiles=False); R0 = Raster(lid0, bounds=QL)
V = {}
for vid in videos:
    vdir = glob.glob(os.path.join(root, 'raw', '*', vid))[0]; traj = Traj(vdir); kfs = keyframes(vdir, traj)
    allP = np.concatenate([p for _, _, p in kfs]); fc = floor_z(allP); T, _ = gt_transform(vdir, traj, lid_all)
    y0, t0, _ = gt_pose2d(T, voxel(allP) - [0, 0, fc], fc, fl); Q = voxel(allP) - [0, 0, fc]
    V[vid] = dict(kfs=kfs, fc=fc, y0=y0, t0=t0, T=T, Q=Q[(Q[:, 2] > H[0]) & (Q[:, 2] < H[1])], views=load_views(vdir, traj, kfs))
boxes = gt_boxes(root, {v: gt_transform(glob.glob(os.path.join(root, 'raw', '*', v))[0], Traj(glob.glob(os.path.join(root, 'raw', '*', v))[0]), lid_all)[0]
                        for v in videos}, fl)
TXT = embed_text(VOCAB)
names = lambda nodes: [VOCAB[int(np.argmax(TXT @ f))] if h else None for f, h in zip(nodes['F'], nodes['has'])]


SD = os.path.join(out_dir, 'sonata'); SDC = SD if SEG == 'dbscan' or SEG.startswith('ltile') else SD + '_' + ('c' + SEG[1:] if SEG.startswith('btile') else SEG); CUR = None                    # CUR = key of the camera point cloud being registered
if SON:
    LPF = np.load(os.path.join(SD, f'{venue}_lidar_pfeat.npy')).astype(np.float32)


def sonata_cost(cam, lid):
    """M_pt = 1 - cos of cluster-mean Sonata features: camera clusters from the cache of this piece (same segment() order), LiDAR
    clusters (original or refined) pooled from the per-point LiDAR features (cluster points are a subset of QL)."""
    C = np.load(os.path.join(SDC, f'{venue}_{CUR}_feat.npy')); assert len(C) == len(cam['X']), (CUR, len(C), len(cam['X']))
    if GPU and id(lid['pts']) in LFC and LFC[id(lid['pts'])][0] is lid['pts']:      # --gpu: the LiDAR cluster features are a property of the map state,
        return 1 - C @ LFC[id(lid['pts'])][1].T            # pooled once per map (as TGT / the hash indexes); the cache check of the RGB-D clusters is skipped
    if not GPU:
        z = np.load(os.path.join(SDC, f'{venue}_{CUR}.npz')); tz = cKDTree(z['coord'])          # the cached clusters are these clusters
        assert all((z['label'][tz.query(p)[1]] == k).all() for k, p in enumerate(cam['pts'])), CUR
    L = []
    for p in lid['pts']:
        d, i = TQ.query(p); e = LPF[i[d < 1e-6]].mean(0) if (d < 1e-6).any() else np.zeros(LPF.shape[1]); L.append(e / max(np.linalg.norm(e), 1e-9))
    if GPU:
        LFC[id(lid['pts'])] = (lid['pts'], np.array(L))
    return 1 - C @ np.array(L).T


def cam_nodes(Q, views, fc, d):
    cl = camera_clusters(Q, SEG, (*GTI, d['y0'], d['t0']), walls=WT, cache=os.path.join(SDC, f'{venue}_{CUR}.npz'))
    if not cl:
        return None
    E = np.array([e if (e := mean_embedding(best_crops(p + [0, 0, fc], views, 3))) is not None else np.zeros(512) for p in cl])
    nodes = make_nodes(cl, emb=E, tiles=False); nodes['w'] = np.full(len(nodes['w']), 1.0 / len(nodes['w']))                   # uniform weights
    if WMODE in ('sqrt', 'pts'):                         # --w: mass of an RGB-D node = sqrt(points) or points (voxel points), normalised
        n_ = np.array([len(p) for p in nodes['pts']], float); nodes['w'] = np.sqrt(n_) if WMODE == 'sqrt' else n_; nodes['w'] = nodes['w'] / nodes['w'].sum()
    nodes['gt'] = consistency(cl, *GTI, d['y0'], d['t0']) if LOGF else None; nodes['gtp'] = (d['y0'], d['t0']); return nodes


def reg(cam, lid, semantic, raster, Q, alpha=0.8):
    """Slide method on whole clusters: FGW coupling -> grouping hypotheses -> anchor initial guesses -> grouped ICP -> min J.
    VAR = semi (6 lowest semi-relaxed solutions), part (semi-relaxed + unmatched column, A2) or bal (balanced FGW + progressive grouping).  M = 1 - cos, or geometry (no labels)."""
    if VAR == 'icponly' and GPU:
        return gpu_icp.icponly(Q, lambda p0: icp_ref(Q, p0), *((np.arange(NST) * 360.0 / NST,) if NST else ()))
    if VAR == 'icponly':                                # ablation: global ICP only, 8 yaw starts at the aligned centroids, min J
        cQ, cL = Q[:, :2].mean(0), QL[:, :2].mean(0); best = None; Qv = voxel(Q, 0.1)
        for y in np.radians(np.arange(0, 360, 45)):
            p = icp_ref(Q, (y, cL - rot2(y) @ cQ)); X = np.c_[Qv[:, :2] @ rot2(p[0]).T + p[1], Qv[:, 2]]
            j = float(np.mean(TQ.query(X, distance_upper_bound=J_DO)[0] > J_DO))
            if best is None or j < best[0]:
                best = (j, p)
        return best[1]
    if VAR == 'semonly':                                # ablation: no structure term
        alpha = 0.0
    if ASW and semantic:                                # --asw: structure term only while the map has no labels
        alpha = 0.0
    if SON == 'all' or (SON == 'boot' and not semantic):          # Sonata cost (sonata_feat.py): boot = replaces M_geo only, all = always
        M = sonata_cost(cam, lid)
    else:
        M = semantic_cost(cam, lid) if semantic else geometric_cost(cam, lid)
    if STAGES:
        gpu_icp.tick('cost')
    if FEATLOG:                                          # --featlog: per RGB-D node, the rank of its true LiDAR node under the node cost M (0 = the most similar one)
        from seg_variants import true_cluster
        tr_, lb_ = lidar_index(lid['pts']); rr = []
        for i_, c_ in enumerate(cam['pts']):
            jt = true_cluster(c_, tr_, lb_, *cam['gtp']); h_ = jt >= 0
            if h_.mean() < 0.3:
                rr.append((len(c_), h_.mean(), 0, -1)); continue
            cn = np.bincount(jt[h_], minlength=M.shape[1]); t_ = int(cn.argmax()); rr.append((len(c_), h_.mean(), cn.max() / h_.sum(), int((M[i_] < M[i_, t_]).sum())))
        FLOG.append(dict(key=CUR, kind='clip' if semantic else 'sonata', K=M.shape[1], rows=np.array(rr, np.float32)))
    CS = np.linalg.norm(cam['X'][:, None] - cam['X'][None], axis=-1) / 10.0; CL = np.linalg.norm(lid['X'][:, None] - lid['X'][None], axis=-1) / 10.0
    if REV:
        return reg_rev(cam, lid, M, CS, CL, alpha, Q)
    if VAR == 'bal':
        G = balanced_fgw(M, CS, CL, alpha); hyps = progressive_hyps(G)
    elif VAR in ('part', 'prog', 'prog1', 'semonly', 'chain', 'chainv', 'o2o'):                       # A2: semi-relaxed + 'unmatched' column (cost = 25 % quantile of M, no structure)
        K = M.shape[1]
        if alpha == 0 and VAR != 'o2o':                 # no structure term: the (n x n x K+1 x K+1) tensor is not built (OOM with the hundreds of clusters of refinement B)
            L4 = None
        elif VAR != 'o2o' and not DENSE:                # 2026-12-13: factorised structure term, O(n^2 K + n K^2) time and O(n^2 + K^2) memory per
            L4 = (CS, CL)                               # iteration, same iterates as the dense tensor (tolerant_gw.srfgw_tensor); --dense = the old tensor (one-to-one keeps it)
        else:
            L4 = np.zeros((len(M), len(M), K + 1, K + 1)); L4[:, :, :K, :K] = standard_tensor(CS, CL)
        import o2o_gw                                   # --var=o2o: the same objective, a LiDAR node takes at most one RGB-D node
        sols = (o2o_gw.fgw_one2one if VAR == 'o2o' else srfgw_tensor)(np.c_[M, np.full(len(M), np.quantile(M, 0.25))], L4, cam['w'], alpha); GF = min(sols, key=lambda s: s[0])[1]; G = GF[:, :K]
        if STAGES:
            gpu_icp.tick('fgw')
        hyps, seen = [], set()
        for _, Gr in sorted(sols, key=lambda s: s[0])[:1 if VAR == 'prog1' else 6]:
            g = o2o_gw.groups(Gr) if VAR == 'o2o' else {i: int(j) for i, j in enumerate(Gr.argmax(1)) if j < K}; key = tuple(sorted(g.items()))
            if key not in seen and len(g) >= 2:
                seen.add(key); hyps.append(g)
        if not hyps:
            return None
        fulls = list(hyps)
        if VAR in ('prog', 'prog1', 'semonly'):                             # supervisor's progressive one-to-1/2/3 on top of the A2 groupings
            hyps = [h for _, h in progressive_variants(hyps, M)]
        if VAR in ('chain', 'chainv'):
            return register_chain(hyps, M, anchors_of(G), cam['X'][:, :2], lid['X'][:, :2], [voxel(q, 0.08) for q in cam['pts']], raster,
                                  [cKDTree(q) for q in lid['pts']], lid['pts'], voxel(Q, 0.1), TQ, VAR == 'chainv')
    else:
        sols = srfgw(M, CS, CL, cam['w'], alpha, seed=0); G = min(sols, key=lambda s: s[0])[1]; hyps = semi_hyps(sols)
    if CANDS and lid is lid0 and VAR == 'prog':             # selection ablation (cand_select.py): every candidate pose, and the one chosen by each rule, refined
        from cand_select import all_candidates, pick, COLS
        C = all_candidates(fulls, M, anchors_of(G), cam['X'][:, :2], lid['X'][:, :2], [voxel(q, 0.08) for q in cam['pts']], raster,
                           [cKDTree(q) for q in lid['pts']], lid['pts'], voxel(Q, 0.1), TQ)
        if not C:
            return None
        E = [pose_error(c_['pose'], Q[:, :2], *cam['gtp']) for c_ in C]; sel = pick(C, E)
        from progressive_grouping import anchor_poses               # anchor log (2026-12-02, anchor_stats.py): the 8 anchors, the anchor pair of every initial pose, its error before ICP
        anc = anchors_of(G)[:8]; cX_, lX_ = cam['X'][:, :2], lid['X'][:, :2]
        prs = [(a, b) for a in range(len(anc)) for b in range(a + 1, len(anc))
               if np.linalg.norm(cX_[anc[b][0]] - cX_[anc[a][0]]) >= 0.5 and abs(np.linalg.norm(cX_[anc[b][0]] - cX_[anc[a][0]]) - np.linalg.norm(lX_[anc[b][1]] - lX_[anc[a][1]])) <= 3.0] + ([(-1, -1)] if len(anc) >= 2 else [])
        EA = [pose_error(p0, Q[:, :2], *cam['gtp']) for p0 in anchor_poses(anc, cX_, lX_)]; assert len(EA) == len(prs)
        LOG[CUR] = dict(cols=COLS + ['e_t', 'e_r'], cand=np.array([[c_[k_] for k_ in COLS] + list(e) for c_, e in zip(C, E)], np.float32), sel=sel, ncoup=len(fulls),
                        anc=anc, apair=prs, ea=np.array(EA, np.float32), gt=cam.get('gt'),
                        ref={i: pose_error(icp_ref(Q, C[i]['pose']), Q[:, :2], *cam['gtp']) for i in sorted({i for i in sel.values() if i is not None})})
        if QBI:                                         # --qbi (2026-12-02): the same candidates when the anchor poses are ranked by the group consistency score (cand_select.bi_score)
            from cand_select import bi_score
            cp_ = [voxel(q, 0.08) for q in cam['pts']]; C2 = all_candidates(fulls, M, anchors_of(G), cX_, lX_, cp_, raster, [cKDTree(q) for q in lid['pts']], lid['pts'], voxel(Q, 0.1), TQ, score=bi_score(cp_, lid['pts'], voxel(Q, 0.1)))
            pe_ = lambda p: pose_error(p, Q[:, :2], *cam['gtp']); arr = lambda CC: np.array([[c_[k_] for k_ in COLS] + list(pe_(c_['pose'])) + list(pe_(c_['p0'])) for c_ in CC], np.float32)
            LOG[CUR].update(qcols=COLS + ['e_t', 'e_r', 'e0_t', 'e0_r'], q1=arr(C), q2=arr(C2))
        if DIAG and not GDIAG:
            from diag_icp import diag
            LOG[CUR]['diag'] = diag(C, fulls, M, anchors_of(G), cX_, lX_, [voxel(q, 0.08) for q in cam['pts']], raster, [cKDTree(q) for q in lid['pts']], lid['pts'],
                                    voxel(Q, 0.1), TQ, lambda p: pose_error(p, Q[:, :2], *cam['gtp']), cam['gt'], cam['gtp'], sel['J'])
        if GDIAG:                                       # --gdiag (2026-12-02): group anchors only (diag_icp.group_check)
            from diag_icp import group_check
            LOG[CUR]['gdiag'] = group_check(G, fulls, cX_, lX_, cam['pts'], lambda p: pose_error(p, Q[:, :2], *cam['gtp']))
        return C[sel['J']]['pose']
    if STAGES:
        gpu_icp.tick('hyps')
    GA = G / cam['w'][:, None] if ARANK else G           # --arank=pi: anchors ranked by the row-normalised coupling (share of the node's own mass)
    if GPU:                                             # --gpu: the same candidates, grouped ICP, J and selection on CUDA (gpu_icp.py)
        p, jv, rec = gpu_icp.register_hyps_anchor(hyps, PG_anchor_poses(anchors_of(GA), cam['X'][:, :2], lid['X'][:, :2]), cam['pts'], raster, lid['pts'], Q, icp=GICP)
    else:
        p, jv, rec = register_hyps_anchor(hyps, anchors_of(GA), cam['X'][:, :2], lid['X'][:, :2], [voxel(q, 0.08) for q in cam['pts']], raster,
                                         [cKDTree(q) for q in lid['pts']], lid['pts'], voxel(Q, 0.1), TQ, icp=GICP)
    if RETRY and VAR == 'prog':                         # --retry (2026-12-02): J above the gate -> other matchings on the same nodes, lowest J wins
        B_ = (cam['X'][:, :2], lid['X'][:, :2], [voxel(q, 0.08) for q in cam['pts']], raster, [cKDTree(q) for q in lid['pts']], lid['pts'], voxel(Q, 0.1), TQ)
        alts = [('main', p, jv)]
        if jv > J_GATE:
            alts.append(('all', *register_hyps_anchor([], anchors_of(G), *B_, icp='noguide')[:2]))             # every anchor pose of the same coupling, plain ICP
            if alpha > 0:                               # the same semi-relaxed matching without the structure term: standard back end, and every anchor pose
                s0 = srfgw_tensor(np.c_[M, np.full(len(M), np.quantile(M, 0.25))], None, cam['w'], 0.0); G0 = min(s0, key=lambda s: s[0])[1][:, :K]; f0, seen = [], set()
                for _, Gr in sorted(s0, key=lambda s: s[0])[:6]:
                    g = {i: int(j) for i, j in enumerate(Gr.argmax(1)) if j < K}; key = tuple(sorted(g.items()))
                    if key not in seen and len(g) >= 2:
                        seen.add(key); f0.append(g)
                alts.append(('nostruct', *register_hyps_anchor([h for _, h in progressive_variants(f0, M)], anchors_of(G0), *B_)[:2]))
                alts.append(('nostruct_all', *register_hyps_anchor([], anchors_of(G0), *B_, icp='noguide')[:2]))
            p = min((a_ for a_ in alts if a_[1] is not None), key=lambda a_: a_[2])[1]
        LOG[CUR + ('|L' if lid is not lid0 else '')] = dict(retry=[(n_, float(j_), pose_error(p_, Q[:, :2], *cam['gtp']) if p_ is not None else (np.inf, np.inf)) for n_, p_, j_ in alts])
    if LOGF and lid is lid0 and VAR in ('part', 'prog'):
        LOG[CUR] = dict(K=len(lid['pts']), gt=cam['gt'], fulls=fulls, rec=[(h, float(j)) for h, _, j in rec], M=M.astype(np.float32))
        if WMODE and VAR == 'prog':                     # mass ablation: per RGB-D node its mass, the largest share of it on one column (incl. 'unmatched'), and the 8 anchors used
            pi_ = GF / cam['w'][:, None]; LOG[CUR].update(w=cam['w'].astype(np.float32), pimax=pi_.max(1).astype(np.float32), unm=pi_.argmax(1) == K, anc=anchors_of(GA)[:8])
    if SUPPORT and lid is lid0 and rec:                 # --support (2026-12-02, diag_icp.support): which LiDAR points of its cluster every RGB-D node is matched to, selected grouping and pose
        from diag_icp import support
        g_, p_, _ = min(rec, key=lambda r: r[2]); cp_ = [voxel(q, 0.08) for q in cam['pts']]
        LOG.setdefault(CUR, {}).update(support=support(cp_, g_, [cKDTree(q) for q in lid['pts']], lid['pts'], p_), gsel=dict(g_), psel=(float(p_[0]), np.asarray(p_[1], float)), gt=cam.get('gt'))
        if CUR in DIAGK:                                # DIAG_KEYS: also dump the points of this registration (plot_support.py)
            import pickle
            pickle.dump(dict(key=CUR, cam=cp_, camraw=cam['pts'], lid=lid['pts'], g=dict(g_), pose=p_, gtp=cam['gtp'], gt=cam.get('gt')), open(os.path.join(out_dir, f'support_dump_{CUR}.pkl'), 'wb'))
    return p


def reg_rev(cam, lid, M, CS, CL, alpha, Q):
    """Switched roles (--dir=rev, VAR = part | prog | semonly): rows = LiDAR nodes (uniform weights), columns = RGB-D nodes + 'unmatched'
    (same cost: 25 % quantile of M); grouping = many LiDAR nodes -> one RGB-D node; one-to-k versions keep, per RGB-D node, the k
    LiDAR nodes with the lowest M.  Back end with the roles swapped: anchors, grouped score and grouped ICP move the LiDAR-node points
    onto their RGB-D node, the pose is inverted, and the selection is the same J (RGB-D points vs the whole LiDAR map)."""
    N, K = M.shape; Mt = M.T; L4 = np.zeros((K, K, N + 1, N + 1)); L4[:, :, :N, :N] = standard_tensor(CL, CS)
    sols = srfgw_tensor(np.c_[Mt, np.full(K, np.quantile(M, 0.25))], L4, np.full(K, 1.0 / K), alpha); G = min(sols, key=lambda s: s[0])[1][:, :N]
    hyps, seen = [], set()
    for _, Gr in sorted(sols, key=lambda s: s[0])[:6]:
        g = {j: int(i) for j, i in enumerate(Gr.argmax(1)) if i < N}; key = tuple(sorted(g.items()))
        if key not in seen and len(g) >= 2:
            seen.add(key); hyps.append(g)
    if not hyps:
        return None
    if VAR in ('prog', 'semonly'):
        hyps = [h for _, h in progressive_variants(hyps, Mt)]
    inv = lambda p: (-p[0], -rot2(-p[0]) @ p[1]); Rc = Raster(cam, bounds=Q); Qs = voxel(Q, 0.1); best = None
    lp = [voxel(q, 0.08) for q in lid['pts']]; lxy = [np.unique(np.round(p[:, :2] / 0.1), axis=0) * 0.1 for p in lp]; ct = [cKDTree(q) for q in cam['pts']]
    inits = anchor_poses(anchors_of(G), lid['X'][:, :2], cam['X'][:, :2])
    for g in hyps:
        sel = []
        for _, p in sorted(((grouped_score(p, lxy, g, Rc), p) for p in inits), key=lambda x: -x[0]):
            if all(abs(wrap(p[0] - o[0])) > np.radians(15) or np.linalg.norm(p[1] - o[1]) > 0.5 for o in sel):
                sel.append(p)
            if len(sel) == 3:
                break
        for p0 in sel:
            p1 = inv(grouped_icp(lp, g, ct, cam['pts'], p0)); jv = J_of(p1, Qs, TQ)
            if best is None or jv < best[0]:
                best = (jv, p1, g)
    if LOGF and lid is lid0 and best is not None:             # --log: the grouping of the selected hypothesis {LiDAR node: RGB-D node} and all hypotheses
        LOG[CUR] = dict(K=len(lid['pts']), rev=dict(best[2]), J=float(best[0]), hyps=[dict(h) for h in hyps])
    return None if best is None else best[1]


def register_chain(full, M, anchors, cX, lX, cam_pts, raster, lid_trees, lid_pts, Qs, tree_all, verify, top=3):
    """progressive refinement: for every A2 grouping, the versions k = 1, 2, 3, full (no duplicates) in order; k = 1 starts from the
    top-3 anchor poses by its grouped score (NMS 15 deg / 0.5 m), every later version starts from the previous result.  verify: keep a
    stage only if it lowers J.  Returns the chain end with the lowest J."""
    cam_xy = [np.unique(np.round(p[:, :2] / 0.1), axis=0) * 0.1 for p in cam_pts]; inits = anchor_poses(anchors, cX, lX); best = None
    for g in full:
        chain = [h for _, h in progressive_variants([g], M)]
        if not chain:
            continue
        ranked, sel = sorted(((grouped_score(p, cam_xy, chain[0], raster), p) for p in inits), key=lambda x: -x[0]), []
        for _, p in ranked:
            if all(abs(wrap(p[0] - o[0])) > np.radians(15) or np.linalg.norm(p[1] - o[1]) > 0.5 for o in sel):
                sel.append(p)
            if len(sel) == top:
                break
        for p0 in sel:
            p = grouped_icp(cam_pts, chain[0], lid_trees, lid_pts, p0); jv = J_of(p, Qs, tree_all)
            for h in chain[1:]:
                pc = grouped_icp(cam_pts, h, lid_trees, lid_pts, p); jc = J_of(pc, Qs, tree_all)
                if not verify or jc < jv:
                    p, jv = pc, jc
            if best is None or jv < best[0]:
                best = (jv, p)
    return None if best is None else best[1]


def pooled_emb(pool):
    """LiDAR cell feature from every accepted visit: its best 6 views over all of them (each projected with that visit's estimate)."""
    def f(c, q):
        cr = sorted([x for to_traj, views in pool for x in best_crops(to_traj(q), views, 6)], key=lambda x: -x[0])[:6]
        return mean_embedding(cr)
    return f


def refine(clusters, nodes):
    """split every cluster by the class names of its cells (unlabelled cells / dropped points join the nearest labelled cell)."""
    nm = names(nodes); out, tag, n = [], [], 0
    for p in clusters:
        lab, k = tile_labels(p, cube=True)
        if (lab < 0).any():
            ok = lab >= 0; lab[~ok] = lab[ok][cKDTree(p[ok]).query(p[~ok])[1]]
        t = lab + n; n += k; cells = [c for c in sorted(set(t)) if nodes['has'][c]]; groups = sorted({nm[c] for c in cells})
        if len(groups) < 2:
            out.append(p); tag.append(groups[0] if groups else None); continue
        g = np.full(len(p), -1)
        for c in cells:
            g[t == c] = groups.index(nm[c])
        miss = g < 0
        if miss.any():
            g[miss] = g[~miss][cKDTree(p[~miss]).query(p[miss])[1]]
        for j, k_ in enumerate(groups):
            out.append(p[g == j]); tag.append(k_)
    return out, tag


def ari(clusters):
    P = np.concatenate(clusters); lab = np.concatenate([[k] * len(c) for k, c in enumerate(clusters)]); b = box_index(P, boxes); m = b >= 0
    if not m.any():                                     # no 3-D boxes (ScanNet++)
        return float('nan')
    return round(adjusted_rand_score(b[m], lab[m]), 3)


pool, LCm, lidm, Rm, tags, rows, states = [], LC, lid0, R0, [None] * len(LC), [], []
if RB:
    from refine_b import RefineB
    RBM = RefineB(LC)
for v, A in enumerate(videos, 1):
    d = V[A]; sem = bool(pool)
    if GONLY:                                           # --gonly: no visit registration on the labelled map, no map update (the map without labels does not depend on them)
        eA, JA, acc, pose = (np.inf, np.inf), 1.0, False, None
    else:
        CUR = f'{A}_all_0'; camA = cam_nodes(d['Q'], d['views'], d['fc'], d); pose = flip_rescue(d['Q'], icp_ref(d['Q'], reg(camA, lidm, sem, Rm, d['Q'])))
        eA = pose_error(pose, d['Q'][:, :2], d['y0'], d['t0']); XA = np.c_[d['Q'][:, :2] @ rot2(pose[0]).T + pose[1], d['Q'][:, 2]]
        JA = float(np.mean(TQ.query(XA, distance_upper_bound=J_DO)[0] > J_DO)); acc = NOGATE or JA <= J_GATE          # --nogate: every visit updates the map (ablation of the J gate)
    n = len(d['kfs']); okc = {'G': 0, 'ours': 0}; N = 0
    for L in LENGTHS:                                   # this visit's pieces on the map built by the previous visits
        spans = [(0, n)] if L == 'all' else [(int(s), int(s) + L) for s in np.unique(np.round(np.linspace(0, n - L, min(8, n - L + 1))))] if L < n else []
        for a, b in spans:
            Q = voxel(np.concatenate([p for _, _, p in d['kfs'][a:b]])) - [0, 0, d['fc']]; Q = Q[(Q[:, 2] > H[0]) & (Q[:, 2] < H[1])]
            CUR = f'{A}_{L}_{a}'
            if DIAGK and CUR not in DIAGK:
                continue
            cam = cam_nodes(Q, d['views'][a:b], d['fc'], d)
            if cam is None:
                if LENA:                                # length sweep (2026-11-30): a piece without RGB-D nodes is a failure of ours, kept as a row so that the baselines run on it too
                    rows.append(dict(visit=v, video=A, map_from_visits=len(pool), L=L, start=a, **{f'{k}_{m}': v_ for m in ('G', 'ours') for k, v_ in (('err', np.inf), ('yaw', np.inf), ('ok', 0), ('pose', ''))})); N += 1
                continue
            row = dict(visit=v, video=A, map_from_visits=len(pool), L=L, start=a)
            if REFSTATS:
                XR = np.c_[Q[:, :2] @ rot2(d['y0']).T + d['t0'], Q[:, 2]]; cR = {tuple(c) for c in np.floor(XR[:, :2] / 0.25).astype(int)}
                row |= {'J_ref': round(float(np.mean(TQ.query(XR, distance_upper_bound=J_DO)[0] > J_DO)), 4), 'area_m2': len(cR) * 0.0625,
                        'map_cover': round(len(cR & MAPC) / len(MAPC), 4), 'n_cam': len(cam['X']), 'pts': len(Q),
                        'map_m2': len(MAPC) * 0.0625, 'c_off': round(float(np.linalg.norm(XR[:, :2].mean(0) - QL[:, :2].mean(0))), 3)}   # (2026-12-16) c_off: piece centroid at the reference pose vs map centroid = the translation error of the icponly start
                rows.append(row); N += 1; continue
            if GONLY:                                   # --gonly: only the map without labels; the labelled-map columns are left empty
                row |= {'err_ours': np.inf, 'yaw_ours': np.inf, 'ok_ours': 0, 'pose_ours': ''}
            for m, ln, rr, s_ in ((('G', lid0, R0, False),) if not SLIDE else ()) + ((('ours', lidm, Rm, sem),) if not GONLY else ()):
                t_reg = time.perf_counter(); gpu_icp.tick_start() if STAGES else None; r_ = reg(cam, ln, s_, rr, Q); gpu_icp.tick('select') if STAGES else None
                p_ = flip_rescue(Q, icp_ref(Q, r_)); gpu_icp.tick('final') if STAGES else None; t_reg = time.perf_counter() - t_reg; e, ye = pose_error(p_, Q[:, :2], d['y0'], d['t0'])
                if TIMING:
                    row |= {f'st_{k_}': round(v_, 5) for k_, v_ in (gpu_icp.ST or {}).items()} if STAGES else {}
                    row[f'sec_{m}'] = round(t_reg, 4)       # --timing: FGW + candidate poses + ICP + J + final ICP of this registration
                    XJ = np.c_[Q[:, :2] @ rot2(p_[0]).T + p_[1], Q[:, 2]] if p_ is not None else None          # (2026-12-13) J of the returned pose, as the visit gate J_A; after the clock
                    row[f'J_{m}'] = round(float(np.mean(TQ.query(XJ, distance_upper_bound=J_DO)[0] > J_DO)), 4) if p_ is not None else 1.0
                row |= {f'err_{m}': round(e, 3), f'yaw_{m}': round(ye, 2), f'ok_{m}': int(e < 0.5 and ye < 10),
                        f'pose_{m}': '' if p_ is None else f'{p_[0]:.6f} {p_[1][0]:.4f} {p_[1][1]:.4f}'}
            if SLIDE:
                if sem:                                 # SlideMatch needs class names on both sides: only on the labelled map
                    from slidematch import slidematch, inliers
                    nc_, nl_ = names(cam), names(lidm)
                    t_reg = time.perf_counter(); r_ = slidematch(cam['X'][:, :2], nc_, lidm['X'][:, :2], nl_)
                    p_ = icp_ref(Q, (r_[0], r_[1])) if r_ else None; t_reg = time.perf_counter() - t_reg; e, ye = pose_error(p_, Q[:, :2], d['y0'], d['t0'])
                    row |= {'err_slide': round(e, 3), 'yaw_slide': round(ye, 2), 'ok_slide': int(e < 0.5 and ye < 10), 'inl_slide': r_[2] if r_ else 0, 'sec_slide': round(t_reg, 4),
                            'inl_gt_slide': inliers(cam['X'][:, :2], nc_, lidm['X'][:, :2], nl_, d['y0'], d['t0']),          # its score at the ground-truth pose (2026-12-01 failure diagnosis)
                            'pose_slide': '' if p_ is None else f'{p_[0]:.6f} {p_[1][0]:.4f} {p_[1][1]:.4f}'}
                else:
                    row |= {'err_slide': np.nan, 'yaw_slide': np.nan, 'ok_slide': np.nan, 'inl_slide': np.nan, 'sec_slide': np.nan, 'inl_gt_slide': np.nan, 'pose_slide': ''}
                row |= {'err_G': np.nan, 'yaw_G': np.nan, 'ok_G': 0, 'pose_G': ''}
            rows.append(row); N += 1; okc = {k: okc[k] + row[f'ok_{k}'] for k in okc}
    ari_before = ari(LCm)
    if acc:                                             # map refinement with this visit
        pool.append(((lambda pose, fc: lambda X: np.c_[(X[:, :2] - pose[1]) @ rot2(pose[0]), X[:, 2] + fc])(pose, d['fc']), d['views']))
        if RB:
            LCm, tags = RBM.update(glob.glob(os.path.join(root, 'raw', '*', A))[0], A, d['kfs'], d['views'], pose, d['fc'])
        else:
            feat = make_nodes(LC, emb=pooled_emb(pool), cube=True); LCm, tags = refine(LC, feat)
        lidm = make_nodes(LCm, emb=pooled_emb(pool), tiles=False); Rm = Raster(lidm, bounds=QL)
    states.append(dict(v=v, video=A, method='S' if sem else 'G', err=eA, J=JA, acc=acc, N=N, ok=okc, ari=ari(LCm), clusters=LCm, tags=list(tags),
                       cells=(lidm['pts'], names(lidm)) if pool else None))
    print(f"visit {v} = {A}: map from {len(pool) - acc} earlier visit(s), registered with {'S' if sem else 'G'}: {eA[0]:.2f} m / {eA[1]:.1f} deg, "
          f"J {JA:.2f} -> {'accepted' if acc else 'rejected'} | its {N} pieces: no labels {okc['G']}, ours {okc['ours']} | "
          f"map ARI {ari_before} -> {ari(LCm)}, {len(LCm)} clusters", flush=True)

import pickle
pickle.dump(dict(venue=venue, fl=fl, LC=LC, boxes=boxes, var=VAR, log=LOG, featlog=FLOG,
                 states=[{k: x[k] for k in ('v', 'video', 'acc', 'J', 'err', 'clusters', 'tags', 'ari', 'cells')} for x in states]),
            open(os.path.join(out_dir, f'seqP_pg_{VAR}{SUF}_{venue}.pkl'), 'wb'))
with open(os.path.join(out_dir, f'seqP_pg_{VAR}{SUF}_{venue}.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)

