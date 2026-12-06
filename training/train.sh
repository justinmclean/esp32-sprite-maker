#!/bin/bash
# Train the sprite model in three stages, then export it for the device.
#   1. All 1.4M sprites, 12,000 steps: outlines, shading, solid shapes (about 35 min on an M3)
#   2. The character sprites only, filtered and balanced, 1,500 steps from stage 1: what each
#      character looks like
#   3. 500 steps of quantisation-aware training (ESP32AI_QAT_STEPS) on the same sprites: each
#      step runs on the weights rounded to 4 bits as the device holds them. Rounding cost the
#      stage 2 model 0.035 in held-out loss and costs 0.009 after this; the classifier in
#      eval_sprites.py recognises 76% of sprites as their character, up from 66%.
# Needs justinmclean/esp32-ai (or slvDev's esp32-ai with esp32-ai.patch applied), and the
# data from prepare_data.sh.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ESP32AI=${ESP32AI:-$HOME/esp32-ai}
cd "$ESP32AI"
SHAPE="--arm ple --vocab 64 --d-model 128 --ple-dim 32 --n-layers 5 --target-core 700000 \
       --batch-size 32 --seq-len 257"
# 49 is the end-of-sprite token: training windows start at each sprite. QAT is left to
# stage 3 (ESP32AI_QAT_STEPS=0 here and in stage 2).
ESP32AI_DATA=data/sprites-all ESP32AI_ALIGN_EOT=49 ESP32AI_QAT_STEPS=0 PYTHONPATH=src \
    .venv/bin/python research/tinystories/train.py $SHAPE --steps 12000 --eval-every 1000 --tag sprites-all
# Leave out character sprites a classifier can't tell are their character (mislabelled by
# the atlas's captions), and even out the characters so rare ones are seen enough.
PYTHONPATH=src .venv/bin/python "$HERE/filter_sprites.py" data/sprites32/vocab-64 data/sprites32-bal/vocab-64 \
    --keep 0.5 --balance
ESP32AI_DATA=data/sprites32-bal ESP32AI_ALIGN_EOT=49 ESP32AI_INIT=runs/ple-sprites-all-s0.pt \
    ESP32AI_QAT_STEPS=0 PYTHONPATH=src \
    .venv/bin/python research/tinystories/train.py $SHAPE --steps 1500 --lr 3e-4 --warmup 50 \
    --eval-every 250 --tag sprites-ft
ESP32AI_DATA=data/sprites32-bal ESP32AI_ALIGN_EOT=49 ESP32AI_INIT=runs/ple-sprites-ft-s0.pt \
    ESP32AI_QAT_STEPS=500 PYTHONPATH=src \
    .venv/bin/python research/tinystories/train.py $SHAPE --steps 500 --lr 1e-4 --warmup 20 \
    --eval-every 250 --tag sprites-qat
PYTHONPATH=src .venv/bin/python "$HERE/export_sprites.py" runs/ple-sprites-qat-s0.pt \
    data/sprites32/vocab-64/tokenizer.json "$HERE/../firmware/model"
python3 "$HERE/make_sprites_h.py" "$HERE/../firmware/model/tokenizer.json"
PYTHONPATH=src .venv/bin/python "$HERE/sample_sprites.py" runs/ple-sprites-qat-s0.pt \
    data/sprites32/vocab-64/tokenizer.json "$HERE/../docs/sprites.png" -n 10 --temperature 0.8 --seed 7
