"""ScanNet++ behind the call signatures of arkit_data.py / arkit_sem.py, so that the ARKitScenes scripts run unchanged
(FGW_DATASET=spp, see data_api.py).  ROOT is a folder of links made by spp_link.sh: ROOT/raw/val/<scene> and ROOT/laser/<scene> both
point to the scene folder of ScanNet++; venue = video = scene id (one iPhone video per scene).
LiDAR = vertices of the laser mesh, RGB-D = the iPhone video (scannetpp_data.py).  A keyframe is identified by its frame index
(where ARKitScenes has a timestamp).  SPP_ZMAX (m, default 4.5 as for ARKitScenes) = depth range kept when back-projecting: ScanNet++
has no depth-confidence map and the far iPhone depth is unreliable; SPP_EDGE (e.g. 0.05) = the pixels at depth jumps above this
relative size are dropped (scannetpp_data.no_edges).  Setting used: SPP_ZMAX=2 SPP_EDGE=0.05, fixed from the fit of the depth to the laser scan.  No 3-D boxes are read (gt_boxes = [], the map ARI is not defined)."""
import os
import numpy as np
import scannetpp_data as S

ZMAX = float(os.environ.get('SPP_ZMAX', '4.5')); EDGE = float(os.environ['SPP_EDGE']) if os.environ.get('SPP_EDGE') else None; _V = {}


def Traj(vdir):
    k = os.path.realpath(vdir)
    if k not in _V:
        _V[k] = S.Video(k)
    return _V[k]


def keyframes(vdir, traj, dmove=0.15, dturn=10.0):
    return S.keyframes(traj, dmove=dmove, dturn=dturn, zmax=ZMAX, edge=EDGE)


def load_laser(ldir):
    return S.load_laser(os.path.realpath(ldir))


def gt_transform(vdir, traj, lid=None):
    """own z-up frame -> scan frame (the dataset's aligned poses) and (median, max) of the ARKit drift against them."""
    return traj.gt_transform()


def frames(vdir, asset):
    return [(float(k), f'{k:06d}.jpg') for k in range(len(Traj(vdir)))]


def load_views(vdir, traj, kfs):
    return S.load_views(traj, kfs)


def gt_boxes(root, Ts, fl, merge=0.3):
    return []
