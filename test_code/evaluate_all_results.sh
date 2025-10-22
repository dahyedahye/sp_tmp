# evaluate_all_results.sh
#!/bin/bash

# 결과 디렉토리 설정 (가장 최근 것 또는 지정)
if [ -z "$1" ]; then
    # 인자가 없으면 가장 최근 results 디렉토리 사용
    RESULT_DIR=$(ls -dt results_* | head -1)
else
    RESULT_DIR=$1
fi

echo "Evaluating results in: $RESULT_DIR"
echo "=========================================="

# 평가 결과를 저장할 디렉토리
EVAL_DIR="${RESULT_DIR}/evaluations"
mkdir -p $EVAL_DIR

# 1. LDM Fake Dataset 평가
echo "1. Evaluating LDM Fake Dataset..."
echo "------------------------------------------"

# Original 버전
for model in "Midjourney" "amused" "flux" "kandinsky" "lcm" "pixelart" "playground" "sd" "wuerstchen"; do
    echo "  Evaluating $model (original)..."
    python eval.py \
        --real "${RESULT_DIR}/ldm_fake/real_images_scores.csv" \
        --fake "${RESULT_DIR}/ldm_fake/fake_${model}_scores.csv" \
        --ix 2 \
        > "${EVAL_DIR}/ldm_original_${model}.txt" 2>&1
done

# Post-processed 버전
for model in "Midjourney" "amused" "flux" "kandinsky" "lcm" "pixelart" "playground" "sd" "wuerstchen"; do
    echo "  Evaluating $model (post-processed)..."
    python eval.py \
        --real "${RESULT_DIR}/ldm_fake/postproc_real_scores.csv" \
        --fake "${RESULT_DIR}/ldm_fake/postproc_fake_${model}_scores.csv" \
        --ix 2 \
        > "${EVAL_DIR}/ldm_postproc_${model}.txt" 2>&1
done

# 2. Holmes Dataset 평가
echo -e "\n2. Evaluating Holmes Dataset..."
echo "------------------------------------------"

# Root 평가
echo "  Evaluating root..."
python eval.py \
    --real "${RESULT_DIR}/holmes/root_real_scores.csv" \
    --fake "${RESULT_DIR}/holmes/root_fake_scores.csv" \
    --ix 2 \
    > "${EVAL_DIR}/holmes_root.txt" 2>&1

# 각 모델별 평가
for model in "FLUX" "Infinity" "Janus" "Janus_Pro_1B" "Janus_Pro_7B" "LlamaGen" "PixArt_XL" "SD35_L" "Show_o" "VAR"; do
    echo "  Evaluating $model..."
    python eval.py \
        --real "${RESULT_DIR}/holmes/${model}_real_scores.csv" \
        --fake "${RESULT_DIR}/holmes/${model}_fake_scores.csv" \
        --ix 2 \
        > "${EVAL_DIR}/holmes_${model}.txt" 2>&1
done

# 3. Robust LDM Dataset 평가
echo -e "\n3. Evaluating Robust LDM Dataset..."
echo "------------------------------------------"

# Original 버전
for model in "kandinsky" "latent_consistency" "mj" "pixelart" "playground" "sd"; do
    echo "  Evaluating $model (original)..."
    python eval.py \
        --real "${RESULT_DIR}/robust_ldm/original_real_scores.csv" \
        --fake "${RESULT_DIR}/robust_ldm/original_${model}_scores.csv" \
        --ix 2 \
        > "${EVAL_DIR}/robust_ldm_original_${model}.txt" 2>&1
done

# Post-processed 버전
for model in "kandinsky" "latent_consistency" "mj" "pixelart" "playground" "sd"; do
    echo "  Evaluating $model (post-processed)..."
    python eval.py \
        --real "${RESULT_DIR}/robust_ldm/postproc_real_scores.csv" \
        --fake "${RESULT_DIR}/robust_ldm/postproc_${model}_scores.csv" \
        --ix 2 \
        > "${EVAL_DIR}/robust_ldm_postproc_${model}.txt" 2>&1
done

echo -e "\n=========================================="
echo "All evaluations completed!"
echo "Results saved in: ${EVAL_DIR}"