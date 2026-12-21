#!/usr/bin/env bash
set -euo pipefail

category=Industrial_and_Scientific
stem=${category}_5_2016-10-2018-11
info="data/Amazon/info/$stem.txt"
model=${MODEL_PATH:?Set MODEL_PATH to the trained checkpoint directory}
out="results/$(basename "$model")"
mkdir -p "$out"
python evaluate.py --base_model "$model" --category "$category" \
    --info_file "$info" --test_data_path "data/Amazon/test/$stem.csv" \
    --result_json_data "$out/$stem.json" --batch_size 8 --num_beams 50 \
    --max_new_tokens 256 --length_penalty 0.0
python calc.py --path "$out/$stem.json" --item_path "$info"
