#!/usr/bin/env bash
# Predicate axis: sampled by predicate so a constant answer sits near 1/20, not 50%.
set -u
cd "$(dirname "$0")/.."
export SCENE_REL_OUT=results/relations_v2p
export SCENE_SPECIFIC=predicate
export SCENE_MAX_ITEMS="${SCENE_MAX_ITEMS:-60}"
for round in $(seq 1 "${ROUNDS:-15}"); do
  PYTHONPATH=src python -u -c "
import sys; sys.path.insert(0,'src')
from scene import relation_axes as R
R.run(['bbox','img_bbox'], tasks=('specific',))
" >> /tmp/predrun.log 2>&1
  left=$(cat results/relations_v2p/*.jsonl 2>/dev/null | wc -l)
  echo "round $round · rows $left" >> /tmp/predrun.log
  if [ "$left" -ge 520 ]; then break; fi
done
