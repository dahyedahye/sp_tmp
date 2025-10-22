#!/bin/bash
# evaluate_synthbuster.sh

# 결과 디렉토리 설정
if [ -z "$1" ]; then
    # 인자가 없으면 마지막 결과 디렉토리 사용
    if [ -f ".last_synthbuster_results_dir" ]; then
        RESULT_DIR=$(cat .last_synthbuster_results_dir)
    else
        # 가장 최근 결과 디렉토리 찾기
        RESULT_DIR=$(ls -dt results_synthbuster_* 2>/dev/null | head -1)
    fi
else
    RESULT_DIR=$1
fi

if [ -z "$RESULT_DIR" ] || [ ! -d "$RESULT_DIR" ]; then
    echo "Error: Result directory not found"
    echo "Usage: $0 [result_directory]"
    exit 1
fi

EVAL_DIR="${RESULT_DIR}/evaluations"
mkdir -p $EVAL_DIR

echo "=== Synthbuster Evaluation ==="
echo "Result directory: $RESULT_DIR"
echo "Evaluation output: $EVAL_DIR"
echo "================================"

# Real scores 파일 확인
REAL_SCORES="${RESULT_DIR}/real_RAISE_1k_scores.csv"
if [ ! -f "$REAL_SCORES" ]; then
    echo "Error: Real scores file not found: $REAL_SCORES"
    exit 1
fi

# Fake 모델들 평가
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

echo -e "\nRunning evaluations..."
echo "------------------------"

COUNTER=1
TOTAL=${#FAKE_MODELS[@]}

for model in "${FAKE_MODELS[@]}"; do
    safe_model_name=$(echo $model | tr ' ' '_')
    FAKE_SCORES="${RESULT_DIR}/${safe_model_name}_scores.csv"
    
    echo -e "\n[$COUNTER/$TOTAL] Evaluating $model..."
    
    if [ -f "$FAKE_SCORES" ]; then
        # eval.py 실행 및 결과 저장
        python eval.py \
            --real "$REAL_SCORES" \
            --fake "$FAKE_SCORES" \
            --ix 2 \
            > "${EVAL_DIR}/${safe_model_name}_eval.txt" 2>&1
        
        # 주요 결과 추출 및 출력
        if [ -f "${EVAL_DIR}/${safe_model_name}_eval.txt" ]; then
            echo "  Results saved to: ${safe_model_name}_eval.txt"
            
            # ACC와 AP 값 추출 (간단한 grep)
            echo "  Summary:"
            grep -E "(corvi_plus|rajan_plus).*(ACC:|AP:)" "${EVAL_DIR}/${safe_model_name}_eval.txt" | tail -4 | sed 's/^/    /'
        fi
    else
        echo "  ✗ Scores file not found: ${safe_model_name}_scores.csv"
    fi
    
    COUNTER=$((COUNTER + 1))
done

echo -e "\n=== Evaluation Complete ==="
echo "All evaluation results saved in: $EVAL_DIR"
echo ""
echo "To view a specific result:"
echo "  cat ${EVAL_DIR}/[model_name]_eval.txt"
echo ""
echo "To see all ACC scores:"
echo "  grep 'Total ACC' ${EVAL_DIR}/*_eval.txt"