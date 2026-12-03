"""ARKitScenes loader for the tile FGW registration (fgw_tile_registration.py).
Camera side: iPad lowres depth + lowres_wide.traj (own ARKit session per video, z up, metric), keyframes as in the lab protocol.
LiDAR side: Faro laser scan of the venue.  Ground truth traj -> laser: highres_depth (rendered from the Faro mesh at the traj
poses) back-projected and registered to the laser cloud, so the GT is laser-to-laser (median residual ~2 cm)."""
import glob, math, os
import cv2
import numpy as np
import open3d as o3d
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation, Slerp

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')


def voxel(P, s=0.05):
    return np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(s).points)


class Traj:
    """lowres_wide.traj (~12 Hz, world -> camera, axis-angle) -> camera-to-world pose at any timestamp (slerp)."""
    def __init__(self, vdir):
        rows = np.array([l.split() for l in open(os.path.join(vdir, 'lowres_wide.traj')) if l.strip()], float)
        self.t = rows[:, 0]; P = np.zeros((len(rows), 4, 4))
        for k, r in enumerate(rows):
            E = np.eye(4); E[:3, :3] = cv2.Rodrigues(r[1:4])[0]; E[:3, 3] = r[4:7]; P[k] = np.linalg.inv(E)
        self.P = P; self.slerp = Slerp(self.t, Rotation.from_matrix(P[:, :3, :3]))

    def __call__(self, ts):
        E = np.eye(4); E[:3, :3] = self.slerp([ts]).as_matrix()[0]; E[:3, 3] = [np.interp(ts, self.t, self.P[:, i, 3]) for i in range(3)]
        return E


def frames(vdir, asset):
    vid = os.path.basename(vdir.rstrip('/'))
    return [(float(os.path.basename(f)[len(vid) + 1:-4]), f) for f in sorted(glob.glob(os.path.join(vdir, asset, '*.png')))]


def intrinsics(vdir, ts, width):
    vid = os.path.basename(vdir.rstrip('/'))
    for d in (0, -0.001, 0.001):
        f = os.path.join(vdir, 'lowres_wide_intrinsics', f'{vid}_{ts + d:.3f}.pincam')
        if os.path.exists(f):
            w, h, fx, fy, cx, cy = np.loadtxt(f); s = width / w
            return fx * s, fy * s, (cx + 0.5) * s - 0.5, (cy + 0.5) * s - 0.5
    return None


def backproject(d, K, pose, step=2, zmin=0.2, zmax=4.5, conf=None):
    fx, fy, cx, cy = K; v, u = np.mgrid[0:d.shape[0]:step, 0:d.shape[1]:step]; z = d[v, u]; m = (z > zmin) & (z < zmax)
    if conf is not None:
        m &= conf[v, u] >= 1
    P = np.c_[(u[m] - cx) * z[m] / fx, (v[m] - cy) * z[m] / fy, z[m]]
    return P @ pose[:3, :3].T + pose[:3, 3]


def keyframes(vdir, traj, dmove=0.15, dturn=10.0):
    """lab rule: new keyframe when the camera moves > 0.15 m or turns > 10 deg.  Returns [(ts, pose, points)] in the traj frame."""
    out, last = [], None
    for ts, f in frames(vdir, 'lowres_depth'):
        if not traj.t[0] <= ts <= traj.t[-1]:
            continue
        T = traj(ts)
        if last is not None:
            ang = math.degrees(np.arccos(np.clip((np.trace(last[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1)))
            if np.linalg.norm(T[:3, 3] - last[:3, 3]) <= dmove and ang <= dturn:
                continue
        K = intrinsics(vdir, ts, 256)
        if K is None:
            continue
        d = cv2.imread(f, -1).astype(float) / 1000.0; c = cv2.imread(os.path.join(vdir, 'confidence', os.path.basename(f)), -1)
        out.append((ts, T, backproject(d, K, T, conf=c))); last = T
    return out


def floor_z(P):
    """height of the lowest strong horizontal surface (2 cm histogram of points with vertical normals)."""
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(voxel(P))); pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(20))
    z = np.asarray(pc.points)[np.abs(np.asarray(pc.normals)[:, 2]) > 0.9, 2]
    hist, e = np.histogram(z, np.arange(z.min() - 0.02, z.max() + 0.04, 0.02)); pk, _ = find_peaks(np.r_[0, hist, 0], height=0.2 * hist.max())
    z0 = 0.5 * (e[pk[0] - 1] + e[pk[0]]); near = z[np.abs(z - z0) < 0.05]
    return float(np.median(near))


def load_laser(ldir):
    """all Faro scans of a venue, voxelised to 5 cm (cached: the raw ply is ~2 GB per scan).  Scans come either as raw ply or as
    <scan>_v005.npy from fetch_venue.py; the plys of a venue are already in one frame (the _pose.txt files need not be applied)."""
    os.makedirs(CACHE, exist_ok=True); fn = os.path.join(CACHE, f'laser_{os.path.basename(ldir.rstrip("/"))}_v005.npy')
    if not os.path.exists(fn):
        np.save(fn, voxel(np.concatenate([np.asarray(o3d.io.read_point_cloud(p).voxel_down_sample(0.05).points)
                                          for p in sorted(glob.glob(os.path.join(ldir, '*.ply')))] +
                                         [np.load(p) for p in sorted(glob.glob(os.path.join(ldir, '*_v005.npy')))])))
    return np.load(fn)


def _nn(X, Y):
    tree = o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Y)))
    return np.array([np.sqrt(tree.search_knn_vector_3d(x, 1)[2][0]) for x in X])


def gt_transform(vdir, traj, lid, seeds=5):
    """traj frame -> laser frame (4x4) from highres_depth; returns T and (median residual, fraction < 5 cm). Cached."""
    vid = os.path.basename(vdir.rstrip('/')); fn = os.path.join(CACHE, f'T_{vid}.npz')
    if os.path.exists(fn):
        z = np.load(fn); return z['T'], tuple(z['check'])
    pts = []
    for ts, f in frames(vdir, 'highres_depth'):
        K = intrinsics(vdir, ts, 1920)
        if traj.t[0] <= ts <= traj.t[-1] and K is not None:
            pts.append(backproject(cv2.imread(f, -1).astype(float) / 1000.0, K, traj(ts), step=8, zmax=6.0))
    hr = voxel(np.concatenate(pts)); reg = o3d.pipelines.registration

    def prep(X, vs=0.1):
        p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)).voxel_down_sample(vs)
        p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2 * vs, max_nn=30))
        return p, reg.compute_fpfh_feature(p, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * vs, max_nn=100))
    (s, fs), (d, fd) = prep(hr), prep(lid); best = None
    for seed in range(seeds):
        o3d.utility.random.seed(seed)
        r = reg.registration_ransac_based_on_feature_matching(s, d, fs, fd, True, 0.15, reg.TransformationEstimationPointToPoint(False), 3,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(0.15)], reg.RANSACConvergenceCriteria(400000, 0.999))
        best = r if best is None or r.fitness > best.fitness else best
    T = best.transformation; S = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(hr)); D = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(lid))
    D.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.15, max_nn=30))
    for rad in (0.2, 0.1, 0.05):
        T = reg.registration_icp(S, D, rad, T, reg.TransformationEstimationPointToPlane(), reg.ICPConvergenceCriteria(max_iteration=50)).transformation
    dd = _nn(hr @ T[:3, :3].T + T[:3, 3], lid); check = (float(np.median(dd)), float(np.mean(dd < 0.05)))
    np.savez(fn, T=T, check=np.array(check)); return T, check


def gt_pose2d(T, Xc, floor_c, floor_l):
    """GT (yaw, t) between floor-subtracted camera xy and floor-subtracted laser xy, and the mean z residual (floor consistency)."""
    Y = (Xc + [0, 0, floor_c]) @ T[:3, :3].T + T[:3, 3] - [0, 0, floor_l]
    a0, b0 = Xc[:, :2].mean(0), Y[:, :2].mean(0); H = (Xc[:, :2] - a0).T @ (Y[:, :2] - b0)
    y = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1]); R = np.array([[math.cos(y), -math.sin(y)], [math.sin(y), math.cos(y)]])
    return y, b0 - R @ a0, float(np.mean(Y[:, 2] - Xc[:, 2]))
