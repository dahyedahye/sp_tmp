# analyze_all_results.py
import pandas as pd
import torch
import torch.nn.functional as F
import numpy as np
import os
import glob

def get_model_name_from_filename(filename):
    """파일명에서 모델명 추출"""
    if 'corvi_plus' in filename:
        return 'corvi_plus'
    elif 'rajan_plus' in filename:
        return 'rajan_plus'
    elif 'ours_sync' in filename:
        return 'ours_sync'
    return None

def analyze_single_file_detailed(csv_file):
    """단일 CSV 파일의 상세 분석"""
    df = pd.read_csv(csv_file)
    
    # 모델명 추출
    model_name = get_model_name_from_filename(csv_file)
    if model_name is None:
        return None
    
    # 점수 컬럼 찾기
    score_column = None
    for col in df.columns:
        if col != 'filename':
            score_column = col
            break
    
    if score_column is None:
        return None
    
    # 점수를 확률로 변환
    logits = df[score_column].values
    probs = F.sigmoid(torch.tensor(logits)).numpy()
    
    # 예측 결과
    predictions = ['FAKE' if p >= 0.5 else 'REAL' for p in probs]
    
    # 이미지별 데이터 생성
    df['probability'] = probs
    df['prediction'] = predictions
    df['filename_short'] = df['filename'].apply(lambda x: os.path.basename(x))
    
    # 정렬
    df_sorted = df.sort_values('probability', ascending=False)
    
    results = {
        'model': model_name,
        'score_column': score_column,
        'num_images': len(probs),
        'probs': probs,
        'mean_prob': probs.mean(),
        'std_prob': probs.std(),
        'min_prob': probs.min(),
        'max_prob': probs.max(),
        'median_prob': np.median(probs),
        'detection_rate': (probs >= 0.5).mean() * 100,
        'num_detected_fake': (probs >= 0.5).sum(),
        'num_detected_real': (probs < 0.5).sum(),
        'top_5': df_sorted.head(5),
        'bottom_5': df_sorted.tail(5)
    }
    
    return results

def print_detailed_results(results, dataset_name, model_name):
    """상세 결과 출력"""
    
    print(f"\n{'='*60}")
    print(f"=== {model_name.upper()} Results ===")
    print(f"{'='*60}")
    
    # 통계
    print(f"\n📊 Statistics:")
    print(f"  • Mean probability: {results['mean_prob']:.4f}")
    print(f"  • Std deviation: {results['std_prob']:.4f}")
    print(f"  • Min probability: {results['min_prob']:.4f}")
    print(f"  • Max probability: {results['max_prob']:.4f}")
    print(f"  • Median probability: {results['median_prob']:.4f}")
    
    # Detection 결과
    print(f"\n🎯 Detection Results (threshold=0.5):")
    print(f"  • Detected as FAKE: {results['num_detected_fake']}/{results['num_images']} ({results['detection_rate']:.1f}%)")
    print(f"  • Detected as REAL: {results['num_detected_real']}/{results['num_images']} ({100-results['detection_rate']:.1f}%)")
    
    # 확률 분포
    print(f"\n📈 Probability Distribution:")
    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
    for low, high in bins:
        count = ((results['probs'] >= low) & (results['probs'] < high if high < 1.0 else results['probs'] <= high)).sum()
        percentage = count / len(results['probs']) * 100
        bar = '█' * int(percentage / 2)
        print(f"  [{low:.1f}-{high:.1f}): {count:2d} images ({percentage:5.1f}%) {bar}")
    
    # Top 5
    print(f"\n🔝 Top 5 (Most likely to be fake):")
    for idx, row in results['top_5'].iterrows():
        print(f"  {row['filename_short']:<50s} | Prob: {row['probability']:.4f} | {row['prediction']}")
    
    # Bottom 5
    print(f"\n🔻 Bottom 5 (Least likely to be fake):")
    for idx, row in results['bottom_5'].iterrows():
        print(f"  {row['filename_short']:<50s} | Prob: {row['probability']:.4f} | {row['prediction']}")

def analyze_gpt_dataset():
    """GPT 데이터셋의 상세 분석"""
    print("\n" + "="*70)
    print(" GPT FAKE DATASET ANALYSIS")
    print("="*70)
    
    gpt_dir = "./results_20251015/fake_toy_gpt"
    gpt_files = glob.glob(f"{gpt_dir}/*.csv")
    
    # 파일 수로 전체 이미지 수 추정
    if gpt_files:
        sample_df = pd.read_csv(gpt_files[0])
        total_images = len(sample_df)
        print(f"\n Total Images: {total_images}")
    
    for csv_file in sorted(gpt_files):
        results = analyze_single_file_detailed(csv_file)
        if results:
            print_detailed_results(results, "GPT", results['model'])
    
    print("\n" + "="*70)

def analyze_gemini_class_dataset():
    """Gemini Class 데이터셋의 상세 분석"""
    print("\n" + "="*70)
    print(" GEMINI CLASS DATASET ANALYSIS")
    print("="*70)
    
    gemini_dir = "./results_20251015/fake_toy_gemini_class"
    
    # 클래스별로 분석
    classes = ['full_body', 'graphics', 'illustration', 'nature', 'portrait', 'scene', 'all_classes']
    models = ['corvi_plus', 'rajan_plus', 'ours_sync']
    
    for cls in classes:
        print(f"\n" + "="*70)
        print(f" CLASS: {cls.upper()}")
        print("="*70)
        
        # 이 클래스의 이미지 수 확인
        first_file = glob.glob(f"{gemini_dir}/gemini_class_{cls}_*.csv")
        if first_file:
            sample_df = pd.read_csv(first_file[0])
            print(f"\n Total Images in {cls}: {len(sample_df)}")
        
        for model in models:
            csv_file = f"{gemini_dir}/gemini_class_{cls}_{model}_scores.csv"
            if os.path.exists(csv_file):
                results = analyze_single_file_detailed(csv_file)
                if results:
                    print_detailed_results(results, f"Gemini {cls}", model)
    
    print("\n" + "="*70)

def create_summary_table():
    """모든 결과의 요약 테이블"""
    print("\n" + "="*70)
    print(" FINAL SUMMARY TABLE")
    print("="*70)
    
    summary_data = []
    
    # GPT 데이터
    gpt_dir = "./results_20251015/fake_toy_gpt"
    for csv_file in glob.glob(f"{gpt_dir}/*.csv"):
        results = analyze_single_file_detailed(csv_file)
        if results:
            summary_data.append({
                'Dataset': 'GPT',
                'Class': '-',
                'Model': results['model'],
                'Images': results['num_images'],
                'Detection Rate (%)': f"{results['detection_rate']:.1f}",
                'Mean Prob': f"{results['mean_prob']:.4f}",
                'Std': f"{results['std_prob']:.4f}"
            })
    
    # Gemini 데이터
    gemini_dir = "./results_20251015/fake_toy_gemini_class"
    classes = ['all_classes', 'full_body', 'graphics', 'illustration', 'nature', 'portrait', 'scene']
    models = ['corvi_plus', 'rajan_plus', 'ours_sync']
    
    for cls in classes:
        for model in models:
            csv_file = f"{gemini_dir}/gemini_class_{cls}_{model}_scores.csv"
            if os.path.exists(csv_file):
                results = analyze_single_file_detailed(csv_file)
                if results:
                    summary_data.append({
                        'Dataset': 'Gemini',
                        'Class': cls,
                        'Model': model,
                        'Images': results['num_images'],
                        'Detection Rate (%)': f"{results['detection_rate']:.1f}",
                        'Mean Prob': f"{results['mean_prob']:.4f}",
                        'Std': f"{results['std_prob']:.4f}"
                    })
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        print("\n", summary_df.to_string(index=False))
        
        # CSV로 저장
        summary_df.to_csv('./results_20251015/comprehensive_summary.csv', index=False)
        print(f"\n💾 Summary saved to: ./results_20251015/comprehensive_summary.csv")

def main():
    print("="*70)
    print(" COMPREHENSIVE DETAILED ANALYSIS")
    print("="*70)
    
    # GPT 상세 분석
    analyze_gpt_dataset()
    
    # Gemini Class 상세 분석
    analyze_gemini_class_dataset()
    
    # 최종 요약 테이블
    create_summary_table()
    
    print("\n✅ Analysis complete!")

if __name__ == "__main__":
    main()