"""CLIP crops for ARKitScenes (lab protocol, Section 4 of fgw_tile_registration.py), shared by run_arkit_s.py and run_arkit_loop.py.
A View is one keyframe: lowres depth for the 0.15 m depth check + the nearest vga_wide RGB frame for the crop.  best_crops()
projects points (traj frame of that video) into views and returns the n views with the most visible points, cropped (10 %
padding) and rotated upright.  Also the 3D object boxes (3dod annotation) in the LiDAR frame, for map evaluation."""
import json, os, site, sys
sys.path.append(site.getusersitepackages())         # open_clip -> huggingface_hub needs filelock from the user site
import cv2
import numpy as np
from arkit_data import intrinsics, frames

_clip = {}
CLASSES = ['cabinet', 'refrigerator', 'shelf', 'stove', 'bed', 'sink', 'washer', 'toilet', 'bathtub', 'oven', 'dishwasher',
           'fireplace', 'stool', 'chair', 'table', 'tv_monitor', 'sofa']            # ARKitScenes 3dod classes


def clip():
    if not _clip:
        import open_clip, torch
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        m, _, prep = open_clip.create_model_and_transforms('ViT-B-16', pretrained='laion2b_s34b_b88k', device=dev); m.eval()
        _clip.update(model=m, prep=prep, dev=dev, tok=open_clip.get_tokenizer('ViT-B-16'))
    return _clip


def embed(crops):
    import torch
    from PIL import Image
    c = clip()
    if not crops:
        return np.zeros((0, 512))
    with torch.inference_mode():
        f = c['model'].encode_image(torch.stack([c['prep'](Image.fromarray(x)) for x in crops]).to(c['dev'])).float()
    return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()


def embed_text(names):
    import torch
    c = clip()
    with torch.inference_mode():
        f = c['model'].encode_text(c['tok'](['a photo of a ' + n.replace('_', ' ') for n in names]).to(c['dev'])).float()
    return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()


def mean_embedding(crops):
    """normalised mean CLIP embedding of [(count, crop)], or None."""
    if not crops:
        return None
    e = embed([c for _, c in crops]).mean(0); return e / np.linalg.norm(e)


def pincam(f):
    w, h, fx, fy, cx, cy = np.loadtxt(f); return fx, fy, cx, cy


class View:
    """one keyframe: lowres depth (depth check) + the nearest vga_wide RGB frame (crop), each with its own pose."""
    def __init__(self, vdir, traj, ts, T, lo, vga):
        self.T, self.K = T, intrinsics(vdir, ts, 256); self.depth = cv2.imread(lo[ts], -1).astype(np.float32) / 1000
        tv, fv = vga; self.Tv = traj(min(max(tv, traj.t[0]), traj.t[-1])); self.Kv = pincam(fv.replace('/vga_wide/', '/vga_wide_intrinsics/')[:-4] + '.pincam')
        self.img = cv2.imread(fv)[:, :, ::-1]
        up = T[2, :3]                                  # world z in camera coords (OpenCV: image up = -y)
        self.k = (0 if up[1] < 0 else 2) if abs(up[1]) >= abs(up[0]) else (1 if up[0] > 0 else 3)

    def visible(self, P):
        X = (P - self.T[:3, 3]) @ self.T[:3, :3]; fx, fy, cx, cy = self.K; z = X[:, 2]; m = (z > 0.2) & (z < 4.5)
        u, v = fx * X[m, 0] / z[m] + cx, fy * X[m, 1] / z[m] + cy; h, w = self.depth.shape
        ins = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1); Pm = P[m][ins]
        d = self.depth[v[ins].astype(int), u[ins].astype(int)]; vis = np.abs(d - z[m][ins]) < 0.15
        return Pm[vis]

    def crop(self, Pv):
        X = (Pv - self.Tv[:3, 3]) @ self.Tv[:3, :3]; fx, fy, cx, cy = self.Kv; z = np.maximum(X[:, 2], 0.05)
        u, v = fx * X[:, 0] / z + cx, fy * X[:, 1] / z + cy; h, w = self.img.shape[:2]
        u, v = np.clip(u, 0, w - 1), np.clip(v, 0, h - 1); px, py = 0.1 * np.ptp(u) + 2, 0.1 * np.ptp(v) + 2
        c = self.img[max(0, int(v.min() - py)):min(h, int(v.max() + py) + 1), max(0, int(u.min() - px)):min(w, int(u.max() + px) + 1)]
        return np.ascontiguousarray(np.rot90(c, self.k)) if min(c.shape[:2]) >= 16 else None


def load_views(vdir, traj, kfs):
    lo = dict(frames(vdir, 'lowres_depth')); vg = frames(vdir, 'vga_wide'); tv = np.array([t for t, _ in vg])
    return [View(vdir, traj, ts, Tk, lo, vg[int(np.argmin(np.abs(tv - ts)))]) for ts, Tk, _ in kfs]


def best_crops(P, views, n):
    P = P[::max(1, len(P) // 400)]; sc = []
    for k, vw in enumerate(views):
        Pv = vw.visible(P)
        if len(Pv) >= 15:
            sc.append((len(Pv), k, Pv))
    out = []
    for cnt, k, Pv in sorted(sc, key=lambda s: -s[0]):
        c = views[k].crop(Pv)
        if c is not None:
            out.append((cnt, c))
        if len(out) == n:
            break
    return out


def gt_boxes(root, Ts, fl, merge=0.3):
    """3dod boxes of every video, moved to the floor-subtracted LiDAR frame with that video's GT; duplicates (same label,
    centres < merge m) kept once.  Returns [(label, centre, R rows = box axes, size)]."""
    out = []
    for vid, T in Ts.items():
        for o in json.load(open(os.path.join(root, 'raw', 'Validation', vid, f'{vid}_3dod_annotation.json')))['data']:
            b = o['segments']['obbAligned']; R = np.array(b['normalizedAxes']).reshape(3, 3)
            c = T[:3, :3] @ np.array(b['centroid']) + T[:3, 3] - [0, 0, fl]
            if not any(l == o['label'] and np.linalg.norm(c - c2) < merge for l, c2, _, _ in out):
                out.append((o['label'], c, R @ T[:3, :3].T, np.array(b['axesLengths'])))
    return out


def box_index(P, boxes, pad=0.02):
    """index of the (first) box containing each point, -1 = none."""
    lab = np.full(len(P), -1)
    for k, (_, c, R, s) in enumerate(boxes):
        m = (lab < 0) & np.all(np.abs((P - c) @ R.T) <= s / 2 + pad, 1); lab[m] = k
    return lab
