# Method

In pipeline order (see the table in the [repository overview](../README.md)):

- [Pipeline driver: node costs, matching call, final ICP, J gate, map update](../arkit/run_arkit_seq_pg_P.py)
- [Semi-relaxed FGW solver used by the pipeline](../arkit/tolerant_gw.py)
  (`srfgw_tensor` with `standard_tensor`; the radius-tolerant and containment
  tensors in the same file are experimental variants, not part of the pipeline)
- [Groupings, anchor poses, grouped ICP and selection by J](../arkit/progressive_grouping.py)
- [Map refinement](../arkit/refine_b.py)
- [Shared library: clustering, node construction, node costs, rasters](../fgw_tile_registration.py)
  (its `register()` is an earlier tile-based method, not the pipeline)

Controls and diagnostics, used only by optional flags:

- [One-to-one matching control (`--var=o2o`)](../arkit/o2o_gw.py)
- [Candidate logging and selection rules (`--cands`)](../arkit/cand_select.py)
- [Registration diagnostics (`--diag`, `--support`)](../arkit/diag_icp.py)
- [SlideMatch comparison (`--slide`), our NumPy reimplementation](../arkit/slidematch.py)

These are links to the implementations, not duplicate packages.
