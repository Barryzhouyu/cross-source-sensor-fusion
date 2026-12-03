#!/bin/bash
# Node mass ablation (2026-12-03): main configuration on the map without labels (--gonly --log) with the mass of the RGB-D nodes in the
# semi-relaxed FGW = uniform (uni, the paper's setting; must reproduce the main run), sqrt(points) or points (--w=).  ARKitScenes 24
# venues, then ScanNet++ 17 scenes, one variant after the other.  Extra flags after the variant list, e.g. --arank=pi (anchors ranked
# by the row-normalised coupling).  -> out/seqP_pg_prog_icp_sboot_fsam_log_gonly_w<x>[_api]_<venue>.{csv,pkl}.
# Summary: python3 -I arkit/sum_wmass.py.  Usage: bash arkit/run_wmass.sh ["uni sqrt pts"] [extra flags]
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
O=arkit/out; mkdir -p "$O"
VARS=${1:-"uni sqrt pts"}; X=$2; S=""; [ "$X" = "--arank=pi" ] && S="_api"
for w in $VARS; do
  F="--icp --var=prog --sonata=boot --seg=fsam --gonly --log --w=$w $X"; unset FGW_DATASET SPP_ZMAX SPP_EDGE
  while read -r v vids; do
    [ -z "$v" ] && continue; f=$O/seqP_pg_prog_icp_sboot_fsam_log_gonly_w$w${S}_$v.pkl; [ -s $f ] && continue; log=$O/wmass_$w${S}_$v.log
    taskset -c 0-3 python3 -I arkit/run_arkit_seq_pg_P.py datasets/arkitscenes $v $vids $F 2>&1 | grep -v -i "warn\|tensorrt" > $log
    echo "$w$S arkit $v $(grep -c -i 'error\|Traceback' $log) errors $(date +%H:%M)"
  done < arkit/venue_videos.txt
  export FGW_DATASET=spp SPP_ZMAX=2 SPP_EDGE=0.05
  for v in $(cat arkit/spp_scenes.txt); do
    f=$O/seqP_pg_prog_icp_sboot_fsam_log_gonly_w$w${S}_$v.pkl; [ -s $f ] && continue; log=$O/wmass_$w${S}_spp_$v.log
    taskset -c 0-3 python3 -I arkit/run_arkit_seq_pg_P.py datasets/scannetpp_ak $v $v $F 2>&1 | grep -v -i "warn\|tensorrt" > $log
    echo "$w$S spp $v $(grep -c -i 'error\|Traceback' $log) errors $(date +%H:%M)"
  done
done
echo done
