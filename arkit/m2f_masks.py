"""Mask2Former (Swin-L, ADE20K panoptic, facebook/mask2former-swin-large-ade-panoptic, default post-processing) on every keyframe
image of out/m2f_masks/<video>_list.npz (m2f_list.py), image rotated upright as for FastSAM, label image rotated back.
-> out/m2f_masks/<video>.npz: <image name> = label image (uint16, 0 = no segment, i = segment i), cls__<image name> = ADE20K class id
of segment i at index i - 1 (kept for the map update).  Skips videos already done.
Env: HF_HOME=~/fgw/ext/hf_yz PYTHONNOUSERSITE=1 ~/miniconda3/envs/sonata_yz/bin/python -s m2f_masks.py VIDEO [VIDEO ...]"""
import os, sys, time
import numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

MD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'm2f_masks'); M = 'facebook/mask2former-swin-large-ade-panoptic'
proc = AutoImageProcessor.from_pretrained(M); net = Mask2FormerForUniversalSegmentation.from_pretrained(M).cuda().eval()
for vid in sys.argv[1:]:
    out = os.path.join(MD, vid + '.npz')
    if os.path.exists(out):
        continue
    L = np.load(os.path.join(MD, vid + '_list.npz')); D = {}; t0 = time.time(); ns = []
    for nm, p, k in zip(L['names'], L['paths'], L['k']):
        if nm in D:
            continue
        img = np.ascontiguousarray(np.rot90(np.asarray(Image.open(p).convert('RGB')), k))
        with torch.no_grad():
            o = net(**{a: b.cuda() for a, b in proc(images=img, return_tensors='pt').items()})
        r = proc.post_process_panoptic_segmentation(o, target_sizes=[img.shape[:2]])[0]; seg = np.clip(r['segmentation'].cpu().numpy(), 0, None).astype(np.uint16)
        cls = np.zeros(int(seg.max()), np.int16)
        for s in r['segments_info']:
            cls[s['id'] - 1] = s['label_id']
        D[str(nm)] = np.ascontiguousarray(np.rot90(seg, -k)); D['cls__' + str(nm)] = cls; ns.append(len(r['segments_info']))
    np.savez_compressed(out + '.tmp.npz', **D); os.replace(out + '.tmp.npz', out)
    print(f'{vid}: {len(ns)} keyframes, {np.mean(ns):.1f} segments per keyframe, {time.time() - t0:.0f} s', flush=True)
