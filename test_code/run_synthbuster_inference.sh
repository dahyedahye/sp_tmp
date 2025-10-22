#!/bin/bash
# run_synthbuster_inference.sh

CSV_DIR="./synthbuster_csv"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="./results_synthbuster_${TIMESTAMP}"
WEIGHTS_DIR="weights"
MODELS="corvi_plus,rajan_plus"

# 사용할 GPU 설정
GPU_ID=1  # 기본 GPU

# 출력 디렉토리 생성
mkdir -p $OUTPUT_DIR

echo "=== Synthbuster Dataset Inference ==="
echo "Timestamp: $TIMESTAMP"
echo "CSV directory: $CSV_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "Models: $MODELS"
echo "GPU: $GPU_ID"
echo "======================================"

# 1. Real 이미지 inference
echo -e "\n[1/10] Processing real_RAISE_1k..."
if [ -f "$CSV_DIR/real_RAISE_1k.csv" ]; then
    CUDA_VISIBLE_DEVICES=$GPU_ID python main.py \
        --in_csv $CSV_DIR/real_RAISE_1k.csv \
        --out_csv $OUTPUT_DIR/real_RAISE_1k_scores.csv \
        --weights_dir $WEIGHTS_DIR \
        --models $MODELS \
        --device cuda:0
    echo "  ✓ Completed"
else
    echo "  ✗ CSV file not found"
fi

# 2. Fake 모델들 inference
FAKE_MODELS=(
    "dalle2"
    "dalle3"
    "firefly"
    "glide"
    "midjourney-v5"
    "stable-diffusion-1-3"
    "stable-diffusion-1-4"
    "stable-diffusion-2"
    "stable-diffusion-xl"
)

COUNTER=2
for model in "${FAKE_MODELS[@]}"; do
    echo -e "\n[$COUNTER/10] Processing $model..."
    
    safe_model_name=$(echo $model | tr ' ' '_')
    
    if [ -f "$CSV_DIR/${safe_model_name}.csv" ]; then
        CUDA_VISIBLE_DEVICES=$GPU_ID python main.py \
            --in_csv $CSV_DIR/${safe_model_name}.csv \
            --out_csv $OUTPUT_DIR/${safe_model_name}_scores.csv \
            --weights_dir $WEIGHTS_DIR \
            --models $MODELS \
            --device cuda:0
        echo "  ✓ Completed"
    else
        echo "  ✗ CSV file not found: ${safe_model_name}.csv"
    fi
    
    COUNTER=$((COUNTER + 1))
done

echo -e "\n=== Inference Complete ==="
echo "Results saved in: $OUTPUT_DIR"
echo "Score files created: $(ls -1 $OUTPUT_DIR/*_scores.csv 2>/dev/null | wc -l)"

# 결과 디렉토리 경로를 파일에 저장 (다음 스크립트에서 사용)
echo $OUTPUT_DIR > .last_synthbuster_results_dir