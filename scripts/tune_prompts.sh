#!/bin/bash
# Try alternative wordings on the ASSISTED images (never on gold). Run from the project folder:
#   bash scripts/tune_prompts.sh
# Compare the AP@0.5 column of eval/out/detector_p*.md per class, then keep the best wording.
set -e
run() { DATA_DIR=data PYTORCH_ENABLE_MPS_FALLBACK=1 backend/.venv/bin/python eval/detector_eval.py --split assisted --tag "$1" "${@:2}" | tail -1; }
run p0_base
run p1 --prompt e_scooter="a stand-up electric kick scooter" --prompt bicycle="a bicycle" --prompt traffic_light="a traffic signal"
run p2 --prompt e_scooter="a scooter" --prompt bicycle="a bike" --prompt traffic_light="a pedestrian traffic light" --prompt traffic_sign="a road sign"
run p3 --prompt e_scooter="a rental e-scooter" --prompt bicycle="a bicycle with wheels and handlebars" --prompt traffic_light="a traffic light on a pole" --prompt traffic_sign="a round or triangular road sign"
grep -H "^| " eval/out/detector_p0_base.md eval/out/detector_p1.md eval/out/detector_p2.md eval/out/detector_p3.md | awk -F'|' '{print $1 "|" $2 "|" $6}' | sed 's#eval/out/detector_##'
