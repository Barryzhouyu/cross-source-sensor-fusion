# Results

Numbers produced with the pipeline in this repository. Raw outputs are not
bundled. The success counts were recomputed from the raw outputs on 2026-12-03,
except Section 11; the timing, failure-stage and map-quality numbers are taken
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

## 2. Does many-to-one matching help?

One-to-one control: the same FGW objective, but a LiDAR cluster takes at most
one RGB-D cluster.

| Matching | Back end | ARKitScenes | ScanNet++ |
| --- | --- | --- | --- |
| Many-to-one (semi-relaxed) | standard | 492 | 131 |
| One-to-one | standard | 454 | not run |
| Many-to-one (semi-relaxed) | every anchor pose, global ICP | 492 | 135 |
| One-to-one | every anchor pose, global ICP | 482 | 135 |

With the standard back end the gap is 38 registrations. When every anchor pose
is tried, it shrinks to 10 on ARKitScenes (p = 0.076) and to 0 on ScanNet++.
Most of the gap with the standard back end therefore comes from how the
grouping prunes the initial poses.

Same coupling and same initial poses, only the groupings allowed in ranking and
grouped ICP differ (ARKitScenes, selection by lowest J):

| Groupings allowed | Correct of 502 |
| --- | --- |
| At most one RGB-D cluster per LiDAR cluster | 466 |
| At most two | 482 |
| At most three | 487 |
| Full many-to-one grouping only | 484 |
| All of the above (pipeline) | 492 |

## 3. Controlled fragmentation, and other structure costs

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

## 4. Does the structure term help?

ARKitScenes, structure weight 0.8 against 0:

| Structure term | Map without labels | Registrations on maps with labels | Closed loop |
| --- | --- | --- | --- |
| Always | 492 | 278 / 283 | 491 |
| Never | 480 | 292 / 292 | 495 |
| Only while the map has no labels (pipeline) | 492 | 283 / 283 | 496 |

The first two rows use an earlier map refinement; the third row is the same
with either refinement. The rule of the third row was chosen after seeing these
scenes, and its total cannot be told apart from "never".

## 5. Does the grouped back end help?

Same coupling and anchors in every row.

| Back end | ARKitScenes | ScanNet++ | Time, ARKitScenes | Time, ScanNet++ |
| --- | --- | --- | --- | --- |
| Grouping + grouped ICP (pipeline) | 492 | 131 | 1.13 s | 0.66 s |
| Same initial poses, global ICP | 492 | 131 | 3.31 s | 2.32 s |
| No grouping, every anchor pose, global ICP | 492 | 135 | 5.57 s | 3.73 s |

Success counts do not differ significantly (ScanNet++ 135 against 131:
p = 0.22). The grouped back end is about 3 to 6 times faster. Time is the
median back-end time per registration on the first three scenes of each data
set (47 and 27 registrations).

## 6. Candidate selection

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

## 7. Where the failures come from

The 24 failures of the main configuration (10 ARKitScenes, 14 ScanNet++):

| Stage | ARKitScenes | ScanNet++ |
| --- | --- | --- |
| No initial pose within 1 m and 30 degrees | 10 | 5 |
| A good initial pose exists but is not among those refined | 0 | 6 |
| A good initial pose is refined and ICP still fails | 0 | 3 |

So 21 of 24 failures are decided before ICP starts, and selection by J is not a
cause.

## 8. Is the acceptance gate reliable?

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

## 9. Is map refinement beneficial?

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

## 10. Node mass in the semi-relaxed FGW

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

## 11. Robustness to the clustering

ARKitScenes, RGB-D clusters from FastSAM, different LiDAR clusterings:

| LiDAR clustering | Map without labels | Closed loop |
| --- | --- | --- |
| DBSCAN (pipeline) | 492 | 496 |
| HDBSCAN | 494 | 496 |
| Normal-based region growing | 498 | 501 |
| LCCP | 500 | 502 |

No wrong pose is accepted in any of them. The differences over scenes are not
significant (p = 0.125 for the last two rows against DBSCAN).

## 12. Changes that were tested and not adopted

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

## Not included

Comparisons with other registration methods are not reported in this file.
