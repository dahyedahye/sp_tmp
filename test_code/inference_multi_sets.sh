# inference_multi_sets.sh
#!/bin/bash

# 타임스탬프 생성
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_BASE="./results_${TIMESTAMP}"

# 출력 디렉토리 생성
mkdir -p "${OUTPUT_BASE}/ldm_fake"
mkdir -p "${OUTPUT_BASE}/holmes"
mkdir -p "${OUTPUT_BASE}/robust_ldm"

# 모델 설정
MODELS="corvi_plus,rajan_plus"

echo "Starting parallel inference on 3 GPUs..."
echo "Results will be saved to: ${OUTPUT_BASE}"

# GPU 4: LDM Fake Dataset
(
    echo "[GPU 4] Starting LDM Fake dataset processing..."
    for csv in csv_files/*.csv; do
        basename=$(basename "$csv" .csv)
        echo "[GPU 4] Processing: $basename"
        CUDA_VISIBLE_DEVICES=4 python main.py \
            --in_csv "$csv" \
            --out_csv "${OUTPUT_BASE}/ldm_fake/${basename}_scores.csv" \
            --weights_dir weights \
            --models $MODELS \
            --device cuda:0
    done
    echo "[GPU 4] Completed LDM Fake dataset"
) &

# GPU 5: Holmes Dataset
(
    echo "[GPU 5] Starting Holmes dataset processing..."
    for csv in holmes_csv/*.csv; do
        basename=$(basename "$csv" .csv)
        echo "[GPU 5] Processing: $basename"
        CUDA_VISIBLE_DEVICES=5 python main.py \
            --in_csv "$csv" \
            --out_csv "${OUTPUT_BASE}/holmes/${basename}_scores.csv" \
            --weights_dir weights \
            --models $MODELS \
            --device cuda:0
    done
    echo "[GPU 5] Completed Holmes dataset"
) &

# GPU 0: Robust LDM Dataset
(
    echo "[GPU 0] Starting Robust LDM dataset processing..."
    for csv in robust_ldm_csv/*.csv; do
        basename=$(basename "$csv" .csv)
        echo "[GPU 0] Processing: $basename"
        CUDA_VISIBLE_DEVICES=0 python main.py \
            --in_csv "$csv" \
            --out_csv "${OUTPUT_BASE}/robust_ldm/${basename}_scores.csv" \
            --weights_dir weights \
            --models $MODELS \
            --device cuda:0
    done
    echo "[GPU 0] Completed Robust LDM dataset"
) &

# 모든 백그라운드 작업이 완료될 때까지 대기
wait

echo "All inference completed!"
echo "Results saved in: ${OUTPUT_BASE}"