#!/bin/bash
# create_gemini_class_csvs.sh

BASE_DIR="/dev/shm/dahye_tmp/datasets/251015_gemini_class_toy_set/251015_gemini_class_toy_set"
OUTPUT_DIR="./csv_files_gemini_class"

mkdir -p $OUTPUT_DIR

echo "=== Creating CSV files for Gemini Class Dataset ==="
echo "Base directory: $BASE_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "===================================================="

# 클래스 목록
CLASSES=("full-body" "graphics" "illustration" "nature" "portrait" "scene")

# 각 클래스별 CSV 생성
for class in "${CLASSES[@]}"; do
    echo "Processing $class..."
    
    # 안전한 파일명 생성 (하이픈을 언더스코어로)
    safe_class_name=$(echo $class | tr '-' '_')
    
    if [ -d "$BASE_DIR/$class" ]; then
        python create_csv.py "$BASE_DIR/$class" "$OUTPUT_DIR/fake_${safe_class_name}.csv" --dir fake
        
        # 파일 개수 확인
        img_count=$(find "$BASE_DIR/$class" -type f \( -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" \) | wc -l)
        echo "  ✓ ${safe_class_name}.csv created ($img_count images)"
    else
        echo "  ✗ $class directory not found"
    fi
done

# 전체 통합 CSV 생성
echo ""
echo "Creating combined CSV for all classes..."
> "$OUTPUT_DIR/fake_all_classes.csv"

first=true
for csv in $OUTPUT_DIR/fake_*.csv; do
    if [ "$csv" != "$OUTPUT_DIR/fake_all_classes.csv" ]; then
        if $first; then
            cat "$csv" > "$OUTPUT_DIR/fake_all_classes.csv"
            first=false
        else
            tail -n +2 "$csv" >> "$OUTPUT_DIR/fake_all_classes.csv"
        fi
    fi
done

echo ""
echo "=== CSV Creation Complete ==="
echo "Individual class CSVs: $(ls -1 $OUTPUT_DIR/fake_*.csv | grep -v all_classes | wc -l)"
echo "Combined CSV: fake_all_classes.csv"
echo "Total images: $(tail -n +2 $OUTPUT_DIR/fake_all_classes.csv | wc -l)"