#!/bin/bash
# create_toy_gpt_csv.sh

BASE_DIR="/dev/shm/dahye_tmp/datasets/251010_gpt_toy_testset/251010_gpt_toy_testset"
OUTPUT_DIR="./csv_files_toy_gpt"

mkdir -p $OUTPUT_DIR

echo "=== Creating CSV for toy GPT Dataset ==="
echo "Base directory: $BASE_DIR"
echo "========================================"

# ChatGPT 이미지는 모두 fake로 간주
python create_csv.py "$BASE_DIR" $OUTPUT_DIR/toy_gpt.csv --dir fake

echo "CSV file created:"
ls -la $OUTPUT_DIR/*.csv

# 이미지 개수 확인
echo ""
echo "Total images: $(wc -l < $OUTPUT_DIR/fake_chatgpt.csv) files"