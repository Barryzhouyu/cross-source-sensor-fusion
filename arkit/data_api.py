"""Dataset switch for the registration pipeline: the scripts import the loaders from here.  Default = ARKitScenes (arkit_data.py,
arkit_sem.py); with FGW_DATASET=spp in the environment = ScanNet++ through spp_compat.py (same call signatures)."""
import os
if os.environ.get('FGW_DATASET') == 'spp':
    from spp_compat import Traj, keyframes, load_laser, gt_transform, frames, load_views, gt_boxes
else:
    from arkit_data import Traj, keyframes, load_laser, gt_transform, frames
    from arkit_sem import load_views, gt_boxes
