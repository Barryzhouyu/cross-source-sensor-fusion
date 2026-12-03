# Evaluation

- [Pose-set evaluation](../arkit/eval_poses.py)
- [Bidirectional Chamfer evaluation](../arkit/eval_bichamfer.py)
- [Mass-weight experiment summary](../arkit/sum_wmass.py)
- [Core implementation with synthetic --selftest](../fgw_tile_registration.py)

The evaluators consume previously saved results. Some expect historical result
filenames from experiments no longer shipped on this branch; inspect their
docstrings and input schemas before use. Result files are not bundled.
[Repository overview](../README.md)
