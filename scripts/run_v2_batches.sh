#!/usr/bin/env bash
# The local Ollama connection goes stale after a few dozen requests and the client
# then blocks forever. Restarting the process every batch is crude but reliable:
# build_items costs 0.7s because features are cached, so the overhead is small.
set -u
cd "$(dirname "$0")/.."
export SCENE_REL_OUT=results/relations_v2
export SCENE_MAX_ITEMS="${SCENE_MAX_ITEMS:-25}"
for round in $(seq 1 "${ROUNDS:-40}"); do
  PYTHONPATH=src python -u -c "
import sys; sys.path.insert(0,'src')
from scene import relation_axes as R
R.run(['bbox','bbox_diff','crop','given'], tasks=('simple',))
R.run(['bbox','img_bbox'], tasks=('specific',))
" >> /tmp/v2run.log 2>&1
  left=$(cat results/relations_v2/*.jsonl 2>/dev/null | wc -l)
  echo "round $round · rows $left" >> /tmp/v2run.log
  if [ "$left" -ge 1800 ]; then break; fi
done
