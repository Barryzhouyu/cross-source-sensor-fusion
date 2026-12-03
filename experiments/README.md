# Experiments

- [Sequential FGW / progressive-grouping pipeline](../arkit/run_arkit_seq_pg_P.py)
- [Mass-weight ablation launcher](../arkit/run_wmass.sh)
- [ARKit venue/video list](../arkit/venue_videos.txt)
- [ScanNet++ scene list](../arkit/spp_scenes.txt)

The launcher compares uniform, square-root point-count and point-count mass.
It assumes datasets and segmentation / Sonata caches have already been prepared.
Optional pipeline flags may require additional externally prepared caches.
The launcher starts GPU experiments: do not run it just to inspect the repository.
[Repository overview](../README.md)
