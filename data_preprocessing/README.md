# Data Preprocessing

## Dataset Adapters

- [Dataset API selection](../arkit/data_api.py)
- [ARKitScenes](../arkit/arkit_data.py)
- [ScanNet++](../arkit/scannetpp_data.py)
- [ScanNet++ compatibility interface](../arkit/spp_compat.py)
- [Semantic crops and embeddings](../arkit/arkit_sem.py)

## Segmentation and Feature Caches

- [Segmentation variants](../arkit/seg_variants.py)
- [FastSAM / alternative mask processing](../arkit/fsam_dump.py)
- [Mask2Former mask preparation](../arkit/m2f_masks.py)
- [Segmentation cache preparation](../arkit/seg_dump.py)
- [LCCP source](../arkit/lidar_lccp.cpp)
- [Sonata input preparation](../arkit/sonata_dump.py)
- [Sonata inputs for one venue](../arkit/sonata_dump_venue.py)
- [Sonata feature extraction](../arkit/sonata_feat.py)
- [Sonata-based segmentation](../arkit/sonata_split.py)

Models, data and external dependencies must be provisioned separately.
Scripts can still contain original workstation paths.
[Repository overview](../README.md)
