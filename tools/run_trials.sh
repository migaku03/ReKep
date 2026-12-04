#!/bin/bash
# usage: PY=<python> bash tools/run_trials.sh TAG "task:obj ..." "dx,dy ..."   (every object x every offset, one run each)
TAG=$1; OBJS=$2; OFFS=$3
AUDIT=tools/audit_traj.py
PY=${PY:-python}
cd "$(dirname "$0")/.."
k=0
for off in $OFFS; do
  k=$((k+1))
  for item in $OBJS; do
    task=${item%%:*}; obj=${item##*:}; name=${task}_${obj}_${TAG}${k}
    echo "=== $name offset $off start $(date +%H:%M:%S)"
    OPENAI_API_KEY=${OPENAI_API_KEY:-unused-cached-query} REKEP_TRAJ_LOG=scene_checks/runs/${name}_traj.csv OMNIGIBSON_HEADLESS=1 \
      timeout 480 $PY main.py --task $task --use_cached_query \
      --program_dir ./vlm_query/${task}_${obj} --config ./configs/config_widowxai.yaml --rekep_paper \
      --path_collision_margin 0.05 \
      --set env.og_sim.physics_frequency=200 \
      --set env.filter_grasp_collisions=true --set env.filter_restart_sim=true \
      --set main.grasp_table_clearance=0.003 \
      --obj_offset "${obj}:${off}" > scene_checks/runs/${name}.log 2>&1
    echo "=== $name exit $? $(date +%H:%M:%S)"
    grep -m1 "\[GRASP\] min eef z" scene_checks/runs/${name}.log
    $PY tools/analyze_run.py scene_checks/runs/${name}.log 2>&1 | grep -v Warning | grep "outcome" | head -2
    $PY $AUDIT scene_checks/runs/${name}_traj.csv 2>/dev/null | grep "VERDICT\|CONTACT"
  done
done
echo "=== ALL DONE $(date +%H:%M:%S)"
