"""ScanNet++ loader with the interface of arkit_data.py / arkit_sem.py, for the same registration pipeline.
RGB-D side: iPhone video of the scene, its own ARKit poses ('pose', y-up world, converted here to z-up), lz4 per-frame depth
(256x192, mm), RGB from rgb.mkv (1920x1440, kept at 640x480 for crops).  Camera convention OpenCV (checked: depth back-projected
with 'aligned_pose' lies 1-4 cm from the laser mesh).
LiDAR side: the laser-scan mesh mesh_aligned_0.05.ply (vertices only, colours ignored), z up, voxelised to 5 cm.
Trajectory: the ARKit 'pose' drifts w.r.t. the COLMAP-refined 'aligned_pose' (rigid-fit residual ~4.5 cm median, up to 16 cm),
so the RGB-D side uses the aligned (drift-free) trajectory mapped back into the ARKit z-up frame by the fitted rigid transform:
the camera cloud keeps its own gravity-aligned frame with unknown yaw / translation, and the ground truth is that transform."""
import json, math, os, site, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]; sys.path.append(site.getusersitepackages())   # lz4: user site
import cv2
import lz4.block
import numpy as np
import open3d as o3d
from arkit_data import voxel, backproject

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')
UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)        # ARKit world (y up) -> z up


class Video:
    def __init__(self, scene_dir):
        self.dir = scene_dir; self.id = os.path.basename(scene_dir.rstrip('/'))
        j = json.load(open(os.path.join(scene_dir, 'iphone', 'pose_intrinsic_imu.json'))); self.keys = sorted(j)
        self.P = np.array([UP @ np.array(j[k]['pose']) for k in self.keys])               # camera -> own world (z up)
        self.A = np.array([np.array(j[k]['aligned_pose']) for k in self.keys])            # camera -> scan frame (GT only)
        self.Kfull = np.array([np.array(j[k]['intrinsic']) for k in self.keys])
        self.T, self.arkit_res = self._fit()                                               # ARKit (z up) -> scan, rigid
        self.P = np.einsum('ij,kjl->kil', np.linalg.inv(self.T), self.A)                 # drift-free trajectory in the own frame
        self.off = []; f = open(os.path.join(scene_dir, 'iphone', 'depth.bin'), 'rb'); pos = 0
        while True:
            b = f.read(4)
            if len(b) < 4:
                break
            s = int.from_bytes(b, 'little'); self.off.append((pos + 4, s)); f.seek(s, 1); pos += 4 + s
        assert len(self.off) == len(self.keys), (len(self.off), len(self.keys))
        self._rgb = {}

    def __len__(self):
        return len(self.keys)

    def depth(self, k):
        with open(os.path.join(self.dir, 'iphone', 'depth.bin'), 'rb') as f:
            f.seek(self.off[k][0]); buf = f.read(self.off[k][1])
        return np.frombuffer(lz4.block.decompress(buf, uncompressed_size=192 * 256 * 2), np.uint16).reshape(192, 256).astype(np.float32) / 1000

    def K(self, k, width):                               # (fx, fy, cx, cy) for an image of this width (aspect 4:3)
        s = width / 1920.0; K = self.Kfull[k]
        return K[0, 0] * s, K[1, 1] * s, (K[0, 2] + 0.5) * s - 0.5, (K[1, 2] + 0.5) * s - 0.5

    def load_rgb(self, idx, width=640):
        """frames idx at width x 3/4 width (RGB).  Decoded from rgb.mkv once per scene and cached as JPEG under cache/spp_rgb_<scene>/
        (ffmpeg here has no CUDA decoder, so decoding is the CPU-heavy step; 4 threads)."""
        cdir = os.path.join(CACHE, f'spp_rgb_{self.id}'); os.makedirs(cdir, exist_ok=True); fn = lambda k: os.path.join(cdir, f'{k:06d}.jpg')
        need = sorted(k for k in set(idx) if k not in self._rgb and not os.path.exists(fn(k)))
        if need:
            cv2.setNumThreads(4); cap = cv2.VideoCapture(os.path.join(self.dir, 'iphone', 'rgb.mkv')); k, want = 0, set(need)
            while want:
                if not cap.grab():
                    break
                if k in want:
                    _, im = cap.retrieve(); cv2.imwrite(fn(k), cv2.resize(im, (width, width * 3 // 4), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95]); want.discard(k)
                k += 1
            cap.release()
        for k in set(idx):
            if k not in self._rgb:
                self._rgb[k] = cv2.imread(fn(k))[:, :, ::-1]

    def gt_transform(self):
        """own world (z up) -> scan frame (exact by construction), and the ARKit-vs-aligned centre residual (median, max)."""
        return self.T, self.arkit_res

    def _fit(self):
        R = np.einsum('kij,klj->il', self.A[:, :3, :3], self.P[:, :3, :3]); U, _, Vt = np.linalg.svd(R); R = U @ Vt
        t = np.mean(self.A[:, :3, 3] - self.P[:, :3, 3] @ R.T, axis=0); T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
        r = np.linalg.norm(self.P[:, :3, 3] @ R.T + t - self.A[:, :3, 3], axis=1); return T, (float(np.median(r)), float(r.max()))


def no_edges(d, r):
    """depth image with the pixels at depth jumps set to 0 (dropped): a pixel goes if its depth differs from one of its 8 neighbours
    by more than r times its own depth (flying pixels between foreground and background; ScanNet++ has no confidence map)."""
    p = np.pad(d, 1, mode='edge'); h, w = d.shape; j = np.zeros_like(d)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            j = np.maximum(j, np.abs(p[dy:dy + h, dx:dx + w] - d))
    out = d.copy(); out[j > r * d] = 0; return out


def keyframes(video, a=0, b=None, dmove=0.15, dturn=10.0, zmax=4.5, edge=None):
    """lab rule (new keyframe when the camera moves > 0.15 m or turns > 10 deg) over frames a..b.  [(frame, pose, points)] in the
    video's own z-up world.  zmax = depth range kept (m); edge = relative depth jump above which a pixel is dropped (no_edges), None = keep all."""
    out, last = [], None
    for k in range(a, len(video) if b is None else b):
        T = video.P[k]
        if last is not None:
            ang = math.degrees(np.arccos(np.clip((np.trace(last[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1)))
            if np.linalg.norm(T[:3, 3] - last[:3, 3]) <= dmove and ang <= dturn:
                continue
        out.append((k, T, backproject(video.depth(k) if edge is None else no_edges(video.depth(k), edge), video.K(k, 256), T, zmax=zmax))); last = T
    return out


def load_laser(scene_dir):
    os.makedirs(CACHE, exist_ok=True); fn = os.path.join(CACHE, f'spp_laser_{os.path.basename(scene_dir.rstrip("/"))}_v005.npy')
    if not os.path.exists(fn):
        np.save(fn, voxel(np.asarray(o3d.io.read_triangle_mesh(os.path.join(scene_dir, 'scans', 'mesh_aligned_0.05.ply')).vertices)))
    return np.load(fn)


class View:
    """one keyframe: depth (0.15 m visibility check) and the RGB frame of the same instant (crop), same pose (arkit_sem.View API)."""
    def __init__(self, video, k):
        self.T = self.Tv = video.P[k]; self.K = video.K(k, 256); self.Kv = video.K(k, 640); self.depth = video.depth(k); self.img = video._rgb[k]
        up = self.T[2, :3]
        self.k = (0 if up[1] < 0 else 2) if abs(up[1]) >= abs(up[0]) else (1 if up[0] > 0 else 3)

    def visible(self, P):
        X = (P - self.T[:3, 3]) @ self.T[:3, :3]; fx, fy, cx, cy = self.K; z = X[:, 2]; m = (z > 0.2) & (z < 4.5)
        u, v = fx * X[m, 0] / z[m] + cx, fy * X[m, 1] / z[m] + cy; h, w = self.depth.shape
        ins = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1); Pm = P[m][ins]
        d = self.depth[v[ins].astype(int), u[ins].astype(int)]; return Pm[np.abs(d - z[m][ins]) < 0.15]

    def crop(self, Pv):
        X = (Pv - self.Tv[:3, 3]) @ self.Tv[:3, :3]; fx, fy, cx, cy = self.Kv; z = np.maximum(X[:, 2], 0.05)
        u, v = fx * X[:, 0] / z + cx, fy * X[:, 1] / z + cy; h, w = self.img.shape[:2]
        u, v = np.clip(u, 0, w - 1), np.clip(v, 0, h - 1); px, py = 0.1 * np.ptp(u) + 2, 0.1 * np.ptp(v) + 2
        c = self.img[max(0, int(v.min() - py)):min(h, int(v.max() + py) + 1), max(0, int(u.min() - px)):min(w, int(u.max() + px) + 1)]
        return np.ascontiguousarray(np.rot90(c, self.k)) if min(c.shape[:2]) >= 16 else None


def load_views(video, kfs):
    video.load_rgb([k for k, _, _ in kfs]); return [View(video, k) for k, _, _ in kfs]


if __name__ == '__main__':                                          # check one scene: keyframes, GT, residual to the laser
    import sys
    from scipy.spatial import cKDTree
    from arkit_data import floor_z
    v = Video(sys.argv[1]); T, res = v.gt_transform(); kfs = keyframes(v); L = load_laser(sys.argv[1])
    Q = voxel(np.concatenate([p for _, _, p in kfs])); d = cKDTree(L).query(Q @ T[:3, :3].T + T[:3, 3])[0]
    print(f'{v.id}: {len(v)} frames, {len(kfs)} keyframes, camera points {len(Q)}, laser points {len(L)} | ARKit drift vs aligned: median {res[0]:.3f} '
          f'max {res[1]:.3f} m | camera->laser at GT: median {np.median(d):.3f} m, < 5 cm {np.mean(d < 0.05):.0%} | floors cam {floor_z(Q):.2f} laser {floor_z(L):.2f}')
    vw = load_views(v, kfs[::40]); print('views', len(vw), 'img', vw[0].img.shape)
