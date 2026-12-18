# Results

Numbers produced with the pipeline in this repository. Raw outputs are not
bundled. The success counts were recomputed from the raw outputs on 2026-12-03,
except Section 12; the timing, failure-stage and map-quality numbers are taken
from the summaries saved when those experiments were run.

## Protocol

| | ARKitScenes | ScanNet++ |
| --- | --- | --- |
| Scenes | 24 | 17 |
| Registrations | 502 (66 full videos, 436 pieces) | 145 (17 full videos, 128 pieces) |

- A piece is 150 consecutive keyframes of a video.
- Success: translation error below 0.5 m and yaw error below 10 degrees.
- "Map without labels": the LiDAR map before any refinement. All ablations
  use this setting unless stated.
- "Closed loop": visits are registered in order, and every accepted visit
  refines the map used by the next one.
- p-values are exact two-sided tests on the registrations where two variants
  disagree.

Limits that apply to every table:

- Pieces of one video overlap strongly, so registrations are not independent
  samples. Differences concentrated in two or three scenes should be read with
  care.
- Thresholds and design choices were set on the ARKitScenes scenes that are
  also used for evaluation. ScanNet++ was run afterwards with the same settings.

## 1. Main configuration

| | ARKitScenes | ScanNet++ |
| --- | --- | --- |
| Map without labels | 492 / 502 | 131 / 145 |
| Full videos | 62 / 66 | 17 / 17 |
| Pieces | 430 / 436 | 114 / 128 |
| Closed loop | 496 / 502 | 131 / 145 |

ScanNet++ has one video per scene, so there is no second visit and the closed
loop equals the map without labels.

## 2. Comparison with other methods

Map without labels, the same registrations for every method, and the same final
ICP after every method.

| Method | ARKitScenes (502) | ScanNet++ (145) |
| --- | --- | --- |
| Global ICP from 8 yaw angles | 180 | 86 |
| FPFH + TEASER++ | 347 | 86 |
| FPFH + RANSAC | 399 | 99 |
| ROMAN association (CLIPPER) on our clusters | 392 | 100 |
| Lowest node cost per cluster, no further steps | 256 | 80 |
| Ours | 492 | 131 |

- ROMAN is used as an adaptation: its association step with its default
  parameters, on our RGB-D and LiDAR clusters, with the point-cloud feature in
  place of its image feature, because the map has no images. With the clusters
  of ROMAN's own RGB-D front end it gives 337 on ARKitScenes.
- The parameters of the FPFH baselines were not tuned on these data.
- Learned registration networks are not part of this table.

SlideMatch needs class names on the map, so it is compared only on the 283
ARKitScenes registrations made on a refined map, with the same clusters and
class names (our NumPy port of the official matching, followed by the same
final ICP): ours 283 / 283, SlideMatch 276 / 283 (p = 0.016).

## 3. Does the many-to-one grouping help?

The coupling and the initial poses are kept fixed. Only the groupings that may
rank the initial poses and constrain ICP are changed (selection by lowest J,
error before the final ICP). Every grouping keeps its three best initial poses.

| Groupings used | Refined poses (median) | ARKitScenes (502) | ScanNet++ (145) |
| --- | --- | --- | --- |
| One-to-one grouping only | 3 | 466 | 124 |
| Full many-to-one grouping only | 3 | 484 | 125 |
| At most two RGB-D clusters per LiDAR cluster | 6 | 482 | 127 |
| At most three | 9 | 487 | 130 |
| All four groupings (pipeline) | 12 | 492 | 130 |

With the same number of refined poses, the full many-to-one grouping gives 18
more correct registrations than the one-to-one grouping on ARKitScenes (25
registrations only it solves against 7, p = 0.002). On ScanNet++ the two are
equal (125 against 124, p = 1.0). Using all four groupings adds 8 on
ARKitScenes and 5 on ScanNet++.

One-to-one control at the matching level: the same FGW objective and back end,
but a LiDAR cluster takes at most one RGB-D cluster. It gives 454 against 492 on
ARKitScenes (not run on ScanNet++). This control changes the coupling and, with
it, the groupings and the initial poses that are kept, so it does not separate
these effects. The table above does.

## 4. Controlled fragmentation, and other structure costs

Ground-truth objects are the LiDAR nodes; the RGB-D points of every object are
cut into k fragments. The table gives the share of fragments (%) assigned to
their true LiDAR node. This experiment isolates the matching; no pose is
estimated.

ARKitScenes, 66 videos:

| Matching | k = 1 | k = 2 | k = 4 | k = 8 |
| --- | --- | --- | --- | --- |
| Semi-relaxed FGW, standard structure cost (pipeline) | 80.7 | 77.6 | 75.4 | 74.1 |
| Semi-relaxed FGW, containment structure cost | 78.2 | 75.6 | 72.4 | 71.3 |
| Semi-relaxed FGW, radius-tolerant structure cost | 76.9 | 74.1 | 70.6 | 69.6 |
| Node cost only (no structure term) | 74.3 | 71.8 | 68.0 | 66.6 |
| One-to-one FGW | 84.9 | 41.6 | 20.5 | 10.2 |

ScanNet++, 15 videos (12 at k = 8, where three videos exceed the node limit):

| Matching | k = 1 | k = 2 | k = 4 | k = 8 |
| --- | --- | --- | --- | --- |
| Semi-relaxed FGW, standard structure cost (pipeline) | 64.9 | 57.9 | 53.9 | 58.4 |
| Semi-relaxed FGW, containment structure cost | 60.1 | 54.0 | 50.8 | 55.9 |
| Semi-relaxed FGW, radius-tolerant structure cost | 55.1 | 52.1 | 49.7 | 55.0 |
| Node cost only (no structure term) | 51.1 | 48.1 | 45.7 | 51.7 |
| One-to-one FGW | 69.3 | 32.3 | 15.1 | 7.6 |

The tolerant and containment costs in `arkit/tolerant_gw.py` are below the
standard cost at every k. They were tested only here, not in the full pipeline.

One object cut into k fragments:

<p>
  <img src="figures/fragmentation_example.png" width="98%" alt="One object cut into k RGB-D fragments">
</p>

Other matchers on the same fragments:

<p>
  <img src="figures/fragmentation_arkitscenes.png" width="49%" alt="Controlled fragmentation, ARKitScenes">
  <img src="figures/fragmentation_scannetpp.png" width="49%" alt="Controlled fragmentation, ScanNet++">
</p>

### Real fragmentation

No object is cut by hand: the RGB-D clusters are the FastSAM clusters and the
LiDAR clusters the DBSCAN clusters of the registrations of Section 1. The true
LiDAR cluster of an RGB-D cluster is the one holding most of its points at the
true pose (at least 30 % of its points within 0.2 m of a LiDAR cluster). RGB-D
clusters are grouped by how many RGB-D clusters share their true LiDAR cluster.
Share of the RGB-D clusters (%) assigned to their true LiDAR cluster, all
groups pooled:

| Matching | ARKitScenes (502) | ScanNet++ (145) | Husky (92) |
| --- | --- | --- | --- |
| Semi-relaxed FGW (pipeline) | 70.9 | 49.1 | 33.1 |
| Node cost only | 62.1 | 50.3 | 43.8 |
| Balanced FGW | 21.1 | 34.8 | 9.0 |
| One-to-one FGW | 8.1 | 9.0 | 2.8 |
| ROMAN association (CLIPPER) | 4.7 | 5.6 | 1.2 |

- Balanced FGW fixes the mass every LiDAR cluster receives (1/K). It allows
  many-to-one assignments, but only in equal shares, and it must send mass to
  LiDAR clusters the piece does not see. Its share drops as fragmentation grows
  (ARKitScenes: 40 % for one RGB-D cluster per LiDAR cluster, 16 % for eight or
  more).
- Node cost only assigns almost every RGB-D cluster; the semi-relaxed FGW
  leaves more of them unmatched (unmatched counts as wrong here) and makes
  fewer wrong assignments: for eight or more RGB-D clusters per LiDAR cluster,
  14-17 % wrong against 33-50 % for node cost only.
- Husky: the reference pose is the ICP of the whole walk, not ground truth.
- Balanced FGW: `arkit/real_bal.py` (same nodes, node cost and structure term).

<p>
  <img src="figures/real_fragmentation_arkitscenes.png" width="32%" alt="Real fragmentation, ARKitScenes">
  <img src="figures/real_fragmentation_scannetpp.png" width="32%" alt="Real fragmentation, ScanNet++">
  <img src="figures/real_fragmentation_husky.png" width="32%" alt="Real fragmentation, Husky">
</p>

## 5. Does the structure term help?

ARKitScenes, structure weight 0.8 against 0:

| Structure term | Map without labels | Registrations on maps with labels | Closed loop |
| --- | --- | --- | --- |
| Always | 492 | 278 / 283 | 491 |
| Never | 480 | 292 / 292 | 495 |
| Only while the map has no labels (pipeline) | 492 | 283 / 283 | 496 |

The first two rows use an earlier map refinement; the third row is the same
with either refinement. The rule of the third row was chosen after seeing these
scenes, and its total cannot be told apart from "never".

## 6. Does the grouped back end help?

Same coupling and anchors in every row.

| Back end | ARKitScenes | ScanNet++ | Time, ARKitScenes | Time, ScanNet++ |
| --- | --- | --- | --- | --- |
| Grouping + grouped ICP (pipeline) | 492 | 131 | 1.13 s | 0.66 s |
| Same initial poses, global ICP | 492 | 131 | 3.31 s | 2.32 s |

The success counts are equal. The grouped back end is about 3 times faster
(2.9 and 3.5 times). Time is the
median back-end time per registration on the first three scenes of each data
set (47 and 27 registrations).

## 7. Candidate selection

ARKitScenes, the same candidates per registration (median 12), different
selection rules:

| Rule | Correct of 502 |
| --- | --- |
| Lowest J (pipeline) | 492 |
| Highest grouped score | 484 |
| Highest ICP inlier share | 483 |
| Lowest ICP RMSE | 477 |
| No selection (full grouping, first initial pose) | 480 |
| Oracle (lowest true error) | 493 |

A correct candidate exists in 492 registrations, and J selects it in all of
them. On ScanNet++ a correct candidate exists in 130 registrations and J
selects it in all of them; the final ICP brings one more within the limits.

Success when J may choose only among the first b candidates:

| b | 1 | 2 | 4 | 8 | 12 |
| --- | --- | --- | --- | --- | --- |
| ARKitScenes | 455 | 474 | 488 | 490 | 492 |
| ScanNet++ | 118 | 122 | 128 | 130 | 130 |

## 8. Where the failures come from

The 24 failures of the main configuration (10 ARKitScenes, 14 ScanNet++):

| Stage | ARKitScenes | ScanNet++ |
| --- | --- | --- |
| No initial pose within 1 m and 30 degrees | 10 | 5 |
| A good initial pose exists but is not among those refined | 0 | 6 |
| A good initial pose is refined and ICP still fails | 0 | 3 |

So 21 of 24 failures are decided before ICP starts, and selection by J is not a
cause.

## 9. Is the acceptance gate reliable?

ARKitScenes, J after the final ICP. Correct registrations have J up to 0.207,
wrong ones J from 0.220.

| Gate | Accepted | Wrong accepted | Correct rejected |
| --- | --- | --- | --- |
| J at most 0.15 | 484 | 0 | 8 |
| J at most 0.20 (pipeline) | 489 | 0 | 3 |
| J at most 0.25 | 493 | 1 | 0 |

Closed loop with and without the gate (ARKitScenes):

| | Visits that update the map | Of them with a wrong pose | Closed loop |
| --- | --- | --- | --- |
| Gate on | 62 / 66 | 0 | 496 / 502 |
| Gate off | 66 / 66 | 6 | 466 / 502 |

## 10. Is map refinement beneficial?

Registration (ARKitScenes): the 283 registrations made on a refined map are all
correct; the same 283 on the unrefined map give 279.

Map quality on the 23 ARKitScenes scenes whose map was updated, against 228
annotated objects, after the last visit:

| Map | Object recall at IoU 0.5 | Named recall at IoU 0.5 | Purity | ARI | Split objects | Clusters per map |
| --- | --- | --- | --- | --- | --- | --- |
| Before refinement | 38.2 % | none (no labels) | 65.7 % | 0.574 | 4.8 % | 20 |
| After refinement | 70.2 % | 57.5 % | 87.9 % | 0.697 | 21.1 % | 227 |

After refinement, point-level accuracy inside the annotated boxes is 75.8 %,
mean class accuracy 74.6 % and mean IoU 61.3 %. Refinement also splits more
objects and creates many small clusters outside the annotated boxes, which the
metrics above do not score.

## 11. Node mass in the semi-relaxed FGW

| Mass of an RGB-D cluster | ARKitScenes | ScanNet++ | Clusters sent to their true LiDAR cluster |
| --- | --- | --- | --- |
| Uniform (pipeline) | 492 | 131 | 70.9 % / 49.1 % |
| Square root of the point count | 492 | 131 | 70.3 % / 47.9 % |
| Point count | 490 | 131 | 70.2 % / 47.3 % |

The last column is ARKitScenes / ScanNet++. In every variant each row of the
coupling puts all its mass on one column, and the RGB-D clusters are indexed by
size. The anchors are therefore the largest RGB-D clusters with distinct LiDAR
clusters under every mass definition, and ranking anchors by the row-normalised
coupling would select the same anchors. That variant was not run.
Scripts: `arkit/run_wmass.sh`, `arkit/sum_wmass.py`.

## 12. Robustness to the clustering

ARKitScenes, RGB-D clusters from FastSAM, different LiDAR clusterings:

| LiDAR clustering | Map without labels | Closed loop |
| --- | --- | --- |
| DBSCAN (pipeline) | 492 | 496 |
| HDBSCAN | 494 | 496 |
| Normal-based region growing | 498 | 501 |
| LCCP | 500 | 502 |

No wrong pose is accepted in any of them. The differences over scenes are not
significant (p = 0.125 for the last two rows against DBSCAN).

## 13. Changes that were tested and not adopted

| Change | ARKitScenes | ScanNet++ |
| --- | --- | --- |
| Group centroids as anchors (failures with a good initial pose: before / after) | 0 / 0 of 10 | 9 / 7 of 14 |
| Reverse coverage added to the grouped score (fixed / broken) | 0 / 0 | 1 / 0 |

The reverse-coverage test used a proximity test for the visible part of a LiDAR
cluster, not a frustum and occlusion test.

A retry triggered by J (when J of the selected pose is above 0.2, other
matchings on the same nodes are tried and the lowest J wins) is implemented as
`--retry` but is not part of the main configuration:

| | Main | With retry | Triggered | Fixed | Broken |
| --- | --- | --- | --- | --- | --- |
| ARKitScenes | 492 | 497 | 3.4 % | 5 | 0 |
| ScanNet++ | 131 | 140 | 9.7 % | 9 | 0 |

The retry was designed after looking at these failures. Its runtime and its
effect in the closed loop have not been measured.

## 14. Computational cost

All times are measured on the desktop (RTX 4070 SUPER, i7-14700F) with the GPU
back end of `arkit/gpu_icp.py`; CLIPPER, whose official implementation runs only
on the CPU, is the exception.

### Matching

Matching time on the controlled experiment of Section 4 (ARKitScenes, 66
videos; median, ms). Every method gets the same clusters, features and cost
matrix. Each method is warmed up once; every call is then timed three times
with CUDA synchronisation and the median is kept. FGW methods include 12
initialisations. The assignment step of one-to-one FGW runs on the CPU. SG-Reg
is one forward pass of the published network with ground-truth class names.
N RGB-D clusters (10 at k = 1, 80 at k = 8), K LiDAR clusters (median 10), d
feature dimension.

| Matching | Complexity per iteration | k = 1 | k = 8 |
| --- | --- | --- | --- |
| Node cost only | O(NKd) | 0.6 | 0.6 |
| One-to-one FGW | O(N²K + NK²), plus an N x K assignment problem | 1.9 | 2.0 |
| ROMAN association (CLIPPER, CPU) | O(N²K²) | 0.4 | 11.6 |
| SG-Reg | network | 56.4 | 71.0 |
| Semi-relaxed FGW (pipeline) | O(N²K + NK²) | 1.1 | 1.6 |

At k = 1 CLIPPER is the fastest matcher; from k = 1 to k = 8 (8 times as many
RGB-D clusters) its time grows 27-fold and ours 1.5-fold.

<p>
  <img src="figures/matching_cost.png" width="70%" alt="Matching time per method at k = 1 and k = 8">
</p>

### Registration against global ICP

Time of one registration (median, s) and success rate (%, error < 0.5 m and
< 10 deg) on all registrations: ARKitScenes (24 scenes, 502 registrations),
ScanNet++ (17 scenes, 145) and Husky (room2 and lab, 92; success against the
reference pose, which is not ground truth). Global ICP aligns the centroids,
starts from S evenly spaced yaw angles, runs point-to-point ICP on the whole map
and keeps the pose with the lowest objective. Ours includes the FGW matching.
Both run with `arkit/run_arkit_seq_pg_P.py --timing --gpu --tag=all` (global
ICP: `--var=icponly --icpstarts=S`).

| Method | Complexity | ARKitScenes time | success | ScanNet++ time | success | Husky time | success |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Global ICP, S = 4 | O(SIn) | 0.26 | 28.3 (142) | 0.25 | 51.7 (75) | 0.37 | 12.0 (11) |
| Global ICP, S = 8 | O(SIn) | 0.47 | 40.6 (204) | 0.44 | 66.2 (96) | 0.66 | 27.2 (25) |
| Global ICP, S = 16 | O(SIn) | 0.89 | 41.4 (208) | 0.81 | 69.7 (101) | 1.29 | 46.7 (43) |
| Global ICP, S = 32 | O(SIn) | 1.73 | 43.8 (220) | 1.57 | 69.7 (101) | 2.61 | 46.7 (43) |
| Ours | O(N²K + NK² + HIn) | 0.26 | 98.0 (492) | 0.19 | 90.3 (131) | 0.50 | 66.3 (61) |

S yaw starts, I ICP iterations, n map points, H candidate poses of the grouped
ICP. Success counts in brackets; ours equals the main results.

- The time of global ICP grows linearly with S, but its success stops rising:
  from S = 16 to S = 32 it gains 12 registrations on ARKitScenes and none on
  ScanNet++ and Husky.
- Its start is the centroid of the piece placed on the centroid of the map.
  When the piece covers only part of the room, these centroids lie far apart
  (on six scenes we measured, 0.24 m median for the successful registrations
  on ARKitScenes and 0.6-1.5 m on ScanNet++), beyond the 0.5 m reach of the
  first ICP stage, so more yaw angles do not help.
- Our time is about that of global ICP with 4 starts on ARKitScenes and
  ScanNet++, and between the 4- and 8-start times on Husky.

<p>
  <img src="figures/registration_time.png" width="49%" alt="Registration time, global ICP against ours">
  <img src="figures/registration_success.png" width="49%" alt="Registration success, global ICP against ours">
</p>

### Back end

Cluster-constrained ICP against plain ICP from the same initial poses (every
RGB-D point searches the whole LiDAR map; `--gicp=plain`), same coupling and
selection:

| Back end | ARKitScenes | ScanNet++ | Husky |
| --- | --- | --- | --- |
| Cluster-constrained ICP (ours) | 0.26 s, 492 | 0.19 s, 131 | 0.50 s, 61 |
| Plain ICP, same initial poses | 0.46 s, 492 | 0.32 s, 131 | 1.16 s, 63 |

The cluster constraint makes the back end 1.7-2.3 times faster at a similar
success.

Share of the back-end time per stage (`--stages`: CUDA-synchronised timers at
every stage boundary; the poses equal those of the untimed run):

| Stage | ARKitScenes | ScanNet++ | Husky |
| --- | --- | --- | --- |
| Matching (node cost, FGW with 12 starts, groupings) | 3.0 % | 4.0 % | 2.8 % |
| Candidate poses (anchors, voxel filters, scores) | 13.8 % | 10.7 % | 10.5 % |
| Cluster-constrained ICP | 64.2 % | 64.2 % | 69.2 % |
| J and selection | 2.6 % | 2.0 % | 3.2 % |
| Final full-map ICP | 16.4 % | 19.1 % | 14.2 % |

Per registration the FGW matching takes 3-6 ms (median), the
cluster-constrained ICP 110-360 ms.
