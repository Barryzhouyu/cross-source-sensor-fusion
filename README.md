# Cross-Source Sensor Fusion

Research code for registering an RGB-D sequence to a LiDAR map that was built
by another agent and carries no images. Both sides are segmented into clusters,
the clusters are matched with semi-relaxed fused Gromov-Wasserstein (FGW), and
the matching is turned into a pose by grouping, grouped ICP and a final ICP.
Accepted registrations are then used to refine the clusters of the LiDAR map.

The two sides usually cut the scene differently: several RGB-D clusters often
lie on one LiDAR cluster. The semi-relaxed matching therefore lets many RGB-D
clusters go to one LiDAR cluster (many-to-one).

## Pipeline

The pipeline is driven by
[arkit/run_arkit_seq_pg_P.py](arkit/run_arkit_seq_pg_P.py); its docstring lists
every flag. The steps and where they are implemented:

| Step | What happens | Code |
| --- | --- | --- |
| 1. Nodes | One node per cluster on each side: RGB-D clusters from image masks (FastSAM), LiDAR clusters from DBSCAN | `camera_clusters` in [seg_variants.py](arkit/seg_variants.py); `segment`, `make_nodes` in [fgw_tile_registration.py](fgw_tile_registration.py) |
| 2. Node cost | Point-cloud features (Sonata) while the map has no labels; class embeddings (CLIP) once it has | `sonata_cost` in the run script; `semantic_cost` in [fgw_tile_registration.py](fgw_tile_registration.py) |
| 3. Matching | Semi-relaxed FGW with an extra "unmatched" column; only the RGB-D side has fixed mass | `srfgw_tensor`, `standard_tensor` in [tolerant_gw.py](arkit/tolerant_gw.py) |
| 4. Groupings | Each RGB-D cluster is assigned to its strongest LiDAR cluster; progressive versions keep at most 1, 2 or 3 RGB-D clusters per LiDAR cluster | `progressive_variants` in [progressive_grouping.py](arkit/progressive_grouping.py) |
| 5. Initial poses | One-to-one anchor pairs read from the coupling give candidate poses; each grouping ranks them and keeps the best three | `anchors_of`, `anchor_poses`, `grouped_score` in [progressive_grouping.py](arkit/progressive_grouping.py) |
| 6. Grouped ICP | Every RGB-D cluster searches nearest points only inside its assigned LiDAR cluster | `grouped_icp`, `register_hyps_anchor` in [progressive_grouping.py](arkit/progressive_grouping.py) |
| 7. Selection | The candidate with the lowest J wins. J is the share of RGB-D points farther than 0.2 m from the map | `J_of` in [progressive_grouping.py](arkit/progressive_grouping.py) |
| 8. Final ICP and gate | 4-DoF ICP against the whole map; a registration with J above 0.2 does not update the map | `icp_ref` in the run script |
| 9. Map refinement | Image segments (Mask2Former) of the accepted visits are projected onto the map with the estimated pose and split merged LiDAR clusters | `RefineB` in [refine_b.py](arkit/refine_b.py) |

Poses have four degrees of freedom: yaw and translation, with gravity-aligned
and metric input on both sides.

[fgw_tile_registration.py](fgw_tile_registration.py) is the shared library of
this pipeline (clustering, node construction, node costs, rasters). Its
`register()` entry point is an earlier tile-based matcher; that method is not
the pipeline above.

## Results

Success counts and ablations on ARKitScenes and ScanNet++ are in
[RESULTS.md](RESULTS.md).

## Code Map

| Area | Contents |
| --- | --- |
| [Method](method/README.md) | Matching, grouping, grouped ICP, selection and map refinement |
| [Data preprocessing](data_preprocessing/README.md) | Data adapters, segmentation and feature caches |
| [Evaluation](evaluation/README.md) | Pose metrics, Chamfer distance and mass-ablation summaries |
| [Experiments](experiments/README.md) | Sequential pipeline and mass-weight experiment |

Source files keep their locations in the root and `arkit/` so local imports and
cache paths remain consistent. The four area directories are short guides
linking to those implementations.

## Scope

This branch contains the current pipeline and its supporting source, not the
full experiment archive. Historical experiments, plotting and report generators,
feature-training experiments and unrelated robot integrations are omitted.
No datasets, model weights, caches or third-party implementations are bundled.

## Running

This is research code, not an installable package. Read each script's docstring
and paths before running: some scripts still contain paths of the original
workstation. Dataset adapters expect the ARKitScenes or ScanNet++ layout;
segmentation and feature extraction need separately installed models and
weights. Cached inputs are stored in `arkit/out/`.

A typical call, once the segmentation and feature caches exist:

```
python3 arkit/run_arkit_seq_pg_P.py DATA_ROOT VENUE VIDEO [VIDEO ...] --icp --var=prog --sonata=boot --seg=fsam --refine=b
```

The core uses NumPy, SciPy, scikit-learn, PyTorch and Open3D; grouping also uses
POT. Semantic processing and the segmentation variants add further
dependencies. No single dependency environment has been validated.

`python3 fgw_tile_registration.py --selftest` runs a synthetic check of the
tile-based method in that file; it does not exercise the pipeline above.
The data-dependent experiments have not been rerun from this repository.
No project-wide license is asserted.
