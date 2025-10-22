# analyze_gpt_results.py
import pandas as pd
import torch
import torch.nn.functional as F
import numpy as np
import os

def analyze_model_results(scores_csv, model_name):
    """단일 모델 결과 분석"""
    
    # CSV 읽기
    df = pd.read_csv(scores_csv)
    
    print(f"\n{'='*60}")
    print(f"=== {model_name.upper()} Results ===")
    print(f"{'='*60}")
    
    # Logit을 확률로 변환 (sigmoid)
    logits = df[model_name].values
    probs = F.sigmoid(torch.tensor(logits)).numpy()
    
    # 각 이미지별 결과
    df['probability'] = probs
    df['prediction'] = ['FAKE' if p >= 0.5 else 'REAL' for p in probs]
    df['filename_short'] = df['filename'].apply(lambda x: os.path.basename(x))
    
    # 기본 통계
    print(f"\n📊 Statistics:")
    print(f"  • Mean probability: {probs.mean():.4f}")
    print(f"  • Std deviation: {probs.std():.4f}")
    print(f"  • Min probability: {probs.min():.4f}")
    print(f"  • Max probability: {probs.max():.4f}")
    print(f"  • Median probability: {np.median(probs):.4f}")
    
    # Detection 결과
    threshold = 0.5
    num_fake = (probs >= threshold).sum()
    num_real = (probs < threshold).sum()
    detection_rate = num_fake / len(probs) * 100
    
    print(f"\n🎯 Detection Results (threshold={threshold}):")
    print(f"  • Detected as FAKE: {num_fake}/{len(probs)} ({detection_rate:.1f}%)")
    print(f"  • Detected as REAL: {num_real}/{len(probs)} ({100-detection_rate:.1f}%)")
    
    # 확률 구간별 분포
    print(f"\n📈 Probability Distribution:")
    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
    for low, high in bins:
        count = ((probs >= low) & (probs < high if high < 1.0 else probs <= high)).sum()
        percentage = count / len(probs) * 100
        bar = '█' * int(percentage / 2)
        print(f"  [{low:.1f}-{high:.1f}): {count:2d} images ({percentage:5.1f}%) {bar}")
    
    # Top 5 / Bottom 5
    df_sorted = df.sort_values('probability', ascending=False)
    
    print(f"\n🔝 Top 5 (Most likely to be fake):")
    for idx, row in df_sorted.head(5).iterrows():
        print(f"  {row['filename_short']:50s} | Prob: {row['probability']:.4f} | {row['prediction']}")
    
    print(f"\n🔻 Bottom 5 (Least likely to be fake):")
    for idx, row in df_sorted.tail(5).iterrows():
        print(f"  {row['filename_short']:50s} | Prob: {row['probability']:.4f} | {row['prediction']}")
    
    return df[['filename_short', 'probability', 'prediction']]

def compare_models(corvi_df, rajan_df, ours_df=None):
    """모델 비교"""
    
    print(f"\n{'='*60}")
    print(f"=== MODEL COMPARISON ===")
    print(f"{'='*60}")
    
    # 파일명을 기준으로 병합
    merged = pd.merge(
        corvi_df.rename(columns={'probability': 'corvi_prob', 'prediction': 'corvi_pred'}),
        rajan_df.rename(columns={'probability': 'rajan_prob', 'prediction': 'rajan_pred'}),
        on='filename_short'
    )
    
    if ours_df is not None:
        merged = pd.merge(
            merged,
            ours_df.rename(columns={'probability': 'ours_prob', 'prediction': 'ours_pred'}),
            on='filename_short'
        )
    
    # Detection Rate 비교
    corvi_detection = (merged['corvi_pred'] == 'FAKE').mean() * 100
    rajan_detection = (merged['rajan_pred'] == 'FAKE').mean() * 100
    
    print(f"\n📊 Detection Rate Comparison:")
    print(f"  • Corvi+: {corvi_detection:.1f}%")
    print(f"  • Rajan+: {rajan_detection:.1f}%")
    
    if ours_df is not None:
        ours_detection = (merged['ours_pred'] == 'FAKE').mean() * 100
        print(f"  • Ours-sync: {ours_detection:.1f}%")
    
    # Agreement 분석
    both_fake = ((merged['corvi_pred'] == 'FAKE') & (merged['rajan_pred'] == 'FAKE')).sum()
    both_real = ((merged['corvi_pred'] == 'REAL') & (merged['rajan_pred'] == 'REAL')).sum()
    disagree = len(merged) - both_fake - both_real
    
    print(f"\n🤝 Agreement Analysis (Corvi+ vs Rajan+):")
    print(f"  • Both detect as FAKE: {both_fake}/{len(merged)} ({both_fake/len(merged)*100:.1f}%)")
    print(f"  • Both detect as REAL: {both_real}/{len(merged)} ({both_real/len(merged)*100:.1f}%)")
    print(f"  • Disagree: {disagree}/{len(merged)} ({disagree/len(merged)*100:.1f}%)")
    
    if disagree > 0 and disagree <= 10:  # 불일치가 10개 이하일 때만 상세 출력
        print(f"\n🔍 Disagreement Details:")
        disagree_df = merged[merged['corvi_pred'] != merged['rajan_pred']]
        for idx, row in disagree_df.iterrows():
            print(f"  {row['filename_short']:30s} | Corvi: {row['corvi_prob']:.3f} ({row['corvi_pred']}) | Rajan: {row['rajan_prob']:.3f} ({row['rajan_pred']})")
    
    # 상관관계
    correlation = merged['corvi_prob'].corr(merged['rajan_prob'])
    print(f"\n📈 Probability Correlation (Corvi+ vs Rajan+): {correlation:.4f}")
    
    return merged

def save_results_csv(merged_df, output_path):
    """결과를 CSV로 저장"""
    
    # 전체 결과 저장
    full_path = output_path.replace('.csv', '_full.csv')
    merged_df.to_csv(full_path, index=False)
    
    # 요약 통계 생성
    summary = {
        'Metric': ['Total Images', 'Detection Rate (%)', 'Mean Probability', 'Std Deviation', 'Min Probability', 'Max Probability']
    }
    
    for model in ['corvi', 'rajan', 'ours']:
        prob_col = f'{model}_prob'
        pred_col = f'{model}_pred'
        
        if prob_col in merged_df.columns:
            summary[f'{model.capitalize()}+' if model != 'ours' else 'Ours-sync'] = [
                len(merged_df),
                round((merged_df[pred_col] == 'FAKE').mean() * 100, 2),
                round(merged_df[prob_col].mean(), 4),
                round(merged_df[prob_col].std(), 4),
                round(merged_df[prob_col].min(), 4),
                round(merged_df[prob_col].max(), 4)
            ]
    
    summary_df = pd.DataFrame(summary)
    summary_path = output_path.replace('.csv', '_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    
    print(f"\n📊 Summary Statistics:")
    print(summary_df.to_string(index=False))
    
    print(f"\n💾 Results saved to:")
    print(f"  • Full results: {full_path}")
    print(f"  • Summary: {summary_path}")

def main():
    # GPT 결과 분석
    base_dir = "./results_20251015/fake_toy_gpt"
    
    print("="*60)
    print(" GPT FAKE DATASET ANALYSIS")
    print("="*60)
    
    # 파일 존재 확인
    corvi_csv = f"{base_dir}/fake_toy_gpt_corvi_plus_scores.csv"
    rajan_csv = f"{base_dir}/fake_toy_gpt_rajan_plus_scores.csv"
    ours_csv = f"{base_dir}/fake_toy_gpt_ours_sync_scores.csv"
    
    # 각 모델 분석
    results = {}
    
    if os.path.exists(corvi_csv):
        results['corvi'] = analyze_model_results(corvi_csv, 'corvi_plus')
    
    if os.path.exists(rajan_csv):
        results['rajan'] = analyze_model_results(rajan_csv, 'rajan_plus')
    
    if os.path.exists(ours_csv):
        results['ours'] = analyze_model_results(ours_csv, 'ours_sync')
    
    # 모델 비교
    if 'corvi' in results and 'rajan' in results:
        ours_df = results.get('ours', None)
        merged_results = compare_models(results['corvi'], results['rajan'], ours_df)
        
        # 결과 저장
        output_path = f"{base_dir}/gpt_analysis_results.csv"
        save_results_csv(merged_results, output_path)
    
    print(f"\n✅ GPT Analysis complete!")

if __name__ == "__main__":
    main()