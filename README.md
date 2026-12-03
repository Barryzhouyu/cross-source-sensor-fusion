# Cross-Source Sensor Fusion

A focused research implementation of camera/RGB-D to LiDAR registration using
semantic and geometric graphs, semi-relaxed fused Gromov-Wasserstein matching,
progressive grouping and ICP refinement.

## Code Map

| Area | Contents |
| --- | --- |
| [Method](method/README.md) | FGW, grouping, candidate selection and refinement |
| [Data preprocessing](data_preprocessing/README.md) | Data adapters, segmentation and feature caches |
| [Evaluation](evaluation/README.md) | Pose metrics, Chamfer distance and mass-ablation summaries |
| [Experiments](experiments/README.md) | Current sequential pipeline and mass-weight experiment |

The main implementation is [fgw_tile_registration.py](fgw_tile_registration.py).
The current sequential experiment is
[run_arkit_seq_pg_P.py](arkit/run_arkit_seq_pg_P.py).

Source files retain their relative locations in the root and `arkit/` so local
imports and cache paths remain consistent. The four area directories are short
guides linking to those implementations.

## Scope

This branch contains the current pipeline and its supporting source, not the
full experiment archive. Historical experiments, plotting/report generators,
feature-training experiments and unrelated robot integrations are omitted.
No datasets, model weights, caches or third-party implementations are bundled.

## Running

This remains research code, not a standalone installed package. Inspect each
script's docstring and paths before running. Dataset adapters require the
expected dataset layout; segmentation and feature extraction require separately
installed models and weights. Cached inputs are normally stored in `arkit/out/`.

The core uses NumPy, SciPy, scikit-learn, PyTorch and Open3D; grouping also uses
POT. Semantic processing and alternative segmentation introduce additional
dependencies. No universal dependency environment has been validated.

A synthetic check is available as `python3 fgw_tile_registration.py --selftest`.
Full data-dependent experiments have not been rerun as part of repository cleanup.
No project-wide license is asserted.
