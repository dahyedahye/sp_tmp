# # analyze_gemini_results_no_excel.py
# import pandas as pd
# import torch
# import torch.nn.functional as F
# import numpy as np
# import os

# def analyze_model_results(scores_csv, model_name):
#     """단일 모델 결과 분석"""
    
#     # CSV 읽기
#     df = pd.read_csv(scores_csv)
    
#     print(f"\n{'='*60}")
#     print(f"=== {model_name.upper()} Results ===")
#     print(f"{'='*60}")
    
#     # Logit을 확률로 변환 (sigmoid)
#     logits = df[model_name].values
#     probs = F.sigmoid(torch.tensor(logits)).numpy()
    
#     # 각 이미지별 결과
#     df['probability'] = probs
#     df['prediction'] = ['FAKE' if p >= 0.5 else 'REAL' for p in probs]
#     df['filename_short'] = df['filename'].apply(lambda x: os.path.basename(x))
    
#     # 기본 통계
#     print(f"\n📊 Statistics:")
#     print(f"  • Mean probability: {probs.mean():.4f}")
#     print(f"  • Std deviation: {probs.std():.4f}")
#     print(f"  • Min probability: {probs.min():.4f}")
#     print(f"  • Max probability: {probs.max():.4f}")
#     print(f"  • Median probability: {np.median(probs):.4f}")
    
#     # Detection 결과
#     threshold = 0.5
#     num_fake = (probs >= threshold).sum()
#     num_real = (probs < threshold).sum()
#     detection_rate = num_fake / len(probs) * 100
    
#     print(f"\n🎯 Detection Results (threshold={threshold}):")
#     print(f"  • Detected as FAKE: {num_fake}/{len(probs)} ({detection_rate:.1f}%)")
#     print(f"  • Detected as REAL: {num_real}/{len(probs)} ({100-detection_rate:.1f}%)")
    
#     # 확률 구간별 분포
#     print(f"\n📈 Probability Distribution:")
#     bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
#     for low, high in bins:
#         count = ((probs >= low) & (probs < high if high < 1.0 else probs <= high)).sum()
#         percentage = count / len(probs) * 100
#         bar = '█' * int(percentage / 2)
#         print(f"  [{low:.1f}-{high:.1f}): {count:2d} images ({percentage:5.1f}%) {bar}")
    
#     # Top 5 / Bottom 5
#     df_sorted = df.sort_values('probability', ascending=False)
    
#     print(f"\n🔝 Top 5 (Most likely to be fake):")
#     for idx, row in df_sorted.head(5).iterrows():
#         print(f"  {row['filename_short']:30s} | Prob: {row['probability']:.4f} | {row['prediction']}")
    
#     print(f"\n🔻 Bottom 5 (Least likely to be fake):")
#     for idx, row in df_sorted.tail(5).iterrows():
#         print(f"  {row['filename_short']:30s} | Prob: {row['probability']:.4f} | {row['prediction']}")
    
#     return df[['filename_short', 'probability', 'prediction']]

# def compare_models(corvi_df, rajan_df):
#     """두 모델 비교"""
    
#     print(f"\n{'='*60}")
#     print(f"=== MODEL COMPARISON ===")
#     print(f"{'='*60}")
    
#     # 파일명을 기준으로 병합
#     merged = pd.merge(
#         corvi_df.rename(columns={'probability': 'corvi_prob', 'prediction': 'corvi_pred'}),
#         rajan_df.rename(columns={'probability': 'rajan_prob', 'prediction': 'rajan_pred'}),
#         on='filename_short'
#     )
    
#     # Detection Rate 비교
#     corvi_detection = (merged['corvi_pred'] == 'FAKE').mean() * 100
#     rajan_detection = (merged['rajan_pred'] == 'FAKE').mean() * 100
    
#     print(f"\n📊 Detection Rate Comparison:")
#     print(f"  • Corvi+: {corvi_detection:.1f}%")
#     print(f"  • Rajan+: {rajan_detection:.1f}%")
#     print(f"  • Difference: {abs(corvi_detection - rajan_detection):.1f}%")
    
#     # Agreement 분석
#     both_fake = ((merged['corvi_pred'] == 'FAKE') & (merged['rajan_pred'] == 'FAKE')).sum()
#     both_real = ((merged['corvi_pred'] == 'REAL') & (merged['rajan_pred'] == 'REAL')).sum()
#     disagree = len(merged) - both_fake - both_real
    
#     print(f"\n🤝 Agreement Analysis:")
#     print(f"  • Both detect as FAKE: {both_fake}/{len(merged)} ({both_fake/len(merged)*100:.1f}%)")
#     print(f"  • Both detect as REAL: {both_real}/{len(merged)} ({both_real/len(merged)*100:.1f}%)")
#     print(f"  • Disagree: {disagree}/{len(merged)} ({disagree/len(merged)*100:.1f}%)")
    
#     if disagree > 0:
#         print(f"\n🔍 Disagreement Details:")
#         disagree_df = merged[merged['corvi_pred'] != merged['rajan_pred']]
#         for idx, row in disagree_df.iterrows():
#             print(f"  {row['filename_short']:30s} | Corvi: {row['corvi_prob']:.3f} ({row['corvi_pred']}) | Rajan: {row['rajan_prob']:.3f} ({row['rajan_pred']})")
    
#     # 상관관계
#     correlation = merged['corvi_prob'].corr(merged['rajan_prob'])
#     print(f"\n📈 Probability Correlation: {correlation:.4f}")
    
#     return merged

# def save_results_csv(merged_df, output_dir):
#     """CSV로 결과 저장"""
    
#     # 전체 결과 저장
#     full_path = f"{output_dir}/gemini_full_results.csv"
#     merged_df.to_csv(full_path, index=False)
    
#     # 요약 통계 생성 및 저장
#     summary = pd.DataFrame({
#         'Metric': [
#             'Total Images',
#             'Detection Rate (%)', 
#             'Mean Probability', 
#             'Std Deviation', 
#             'Min Probability', 
#             'Max Probability',
#             'Images Detected as Fake',
#             'Images Detected as Real'
#         ],
#         'Corvi+': [
#             len(merged_df),
#             round((merged_df['corvi_pred'] == 'FAKE').mean() * 100, 2),
#             round(merged_df['corvi_prob'].mean(), 4),
#             round(merged_df['corvi_prob'].std(), 4),
#             round(merged_df['corvi_prob'].min(), 4),
#             round(merged_df['corvi_prob'].max(), 4),
#             (merged_df['corvi_pred'] == 'FAKE').sum(),
#             (merged_df['corvi_pred'] == 'REAL').sum()
#         ],
#         'Rajan+': [
#             len(merged_df),
#             round((merged_df['rajan_pred'] == 'FAKE').mean() * 100, 2),
#             round(merged_df['rajan_prob'].mean(), 4),
#             round(merged_df['rajan_prob'].std(), 4),
#             round(merged_df['rajan_prob'].min(), 4),
#             round(merged_df['rajan_prob'].max(), 4),
#             (merged_df['rajan_pred'] == 'FAKE').sum(),
#             (merged_df['rajan_pred'] == 'REAL').sum()
#         ]
#     })
    
#     summary_path = f"{output_dir}/gemini_summary.csv"
#     summary.to_csv(summary_path, index=False)
    
#     print(f"\n📊 Final Summary:")
#     print(summary.to_string(index=False))
    
#     print(f"\n💾 Results saved to:")
#     print(f"  • Full results: {full_path}")
#     print(f"  • Summary: {summary_path}")

# def main():
#     # 파일 경로
#     corvi_csv = "./results_20251010_184320/fake_toy_gemini/fake_toy_gemini_corvi_plus_scores.csv"
#     rajan_csv = "./results_20251010_184320/fake_toy_gemini/fake_toy_gemini_rajan_plus_scores.csv"
    
#     print("="*60)
#     print(" GEMINI FAKE DATASET ANALYSIS (43 images)")
#     print("="*60)
    
#     # 각 모델 분석
#     corvi_results = analyze_model_results(corvi_csv, 'corvi_plus')
#     rajan_results = analyze_model_results(rajan_csv, 'rajan_plus')
    
#     # 모델 비교
#     merged_results = compare_models(corvi_results, rajan_results)
    
#     # 결과 저장 (CSV만)
#     output_dir = "./results_20251010_184320/fake_toy_gemini"
#     save_results_csv(merged_results, output_dir)
    
#     print(f"\n✅ Analysis complete!")

# if __name__ == "__main__":
#     main()
import pandas as pd
import torch
import torch.nn.functional as F
import numpy as np
import os

def analyze_model_results(scores_csv, model_name, display_name=None):
    """단일 모델 결과 분석"""
    
    if display_name is None:
        display_name = model_name.upper()
    
    # CSV 읽기
    df = pd.read_csv(scores_csv)
    
    print(f"\n{'='*60}")
    print(f"=== {display_name} Results ===")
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
        print(f"  {row['filename_short']:30s} | Prob: {row['probability']:.4f} | {row['prediction']}")
    
    print(f"\n🔻 Bottom 5 (Least likely to be fake):")
    for idx, row in df_sorted.tail(5).iterrows():
        print(f"  {row['filename_short']:30s} | Prob: {row['probability']:.4f} | {row['prediction']}")
    
    return df[['filename_short', 'probability', 'prediction']]

def compare_three_models(corvi_df, rajan_df, ours_df):
    """세 모델 비교"""
    
    print(f"\n{'='*60}")
    print(f"=== THREE MODEL COMPARISON ===")
    print(f"{'='*60}")
    
    # 파일명을 기준으로 병합
    merged = pd.merge(
        corvi_df.rename(columns={'probability': 'corvi_prob', 'prediction': 'corvi_pred'}),
        rajan_df.rename(columns={'probability': 'rajan_prob', 'prediction': 'rajan_pred'}),
        on='filename_short'
    )
    merged = pd.merge(
        merged,
        ours_df.rename(columns={'probability': 'ours_prob', 'prediction': 'ours_pred'}),
        on='filename_short'
    )
    
    # Detection Rate 비교
    corvi_detection = (merged['corvi_pred'] == 'FAKE').mean() * 100
    rajan_detection = (merged['rajan_pred'] == 'FAKE').mean() * 100
    ours_detection = (merged['ours_pred'] == 'FAKE').mean() * 100
    
    print(f"\n📊 Detection Rate Comparison:")
    print(f"  • Corvi+:    {corvi_detection:.1f}%")
    print(f"  • Rajan+:    {rajan_detection:.1f}%")
    print(f"  • Ours Sync: {ours_detection:.1f}%")
    print(f"  • Max Difference: {max(corvi_detection, rajan_detection, ours_detection) - min(corvi_detection, rajan_detection, ours_detection):.1f}%")
    
    # Agreement 분석
    all_fake = ((merged['corvi_pred'] == 'FAKE') & 
                (merged['rajan_pred'] == 'FAKE') & 
                (merged['ours_pred'] == 'FAKE')).sum()
    all_real = ((merged['corvi_pred'] == 'REAL') & 
                (merged['rajan_pred'] == 'REAL') & 
                (merged['ours_pred'] == 'REAL')).sum()
    all_agree = all_fake + all_real
    
    print(f"\n🤝 Agreement Analysis (All Three Models):")
    print(f"  • All detect as FAKE: {all_fake}/{len(merged)} ({all_fake/len(merged)*100:.1f}%)")
    print(f"  • All detect as REAL: {all_real}/{len(merged)} ({all_real/len(merged)*100:.1f}%)")
    print(f"  • All agree: {all_agree}/{len(merged)} ({all_agree/len(merged)*100:.1f}%)")
    
    # Pairwise Agreement
    corvi_rajan_agree = (merged['corvi_pred'] == merged['rajan_pred']).sum()
    corvi_ours_agree = (merged['corvi_pred'] == merged['ours_pred']).sum()
    rajan_ours_agree = (merged['rajan_pred'] == merged['ours_pred']).sum()
    
    print(f"\n🔗 Pairwise Agreement:")
    print(f"  • Corvi+ & Rajan+:    {corvi_rajan_agree}/{len(merged)} ({corvi_rajan_agree/len(merged)*100:.1f}%)")
    print(f"  • Corvi+ & Ours Sync: {corvi_ours_agree}/{len(merged)} ({corvi_ours_agree/len(merged)*100:.1f}%)")
    print(f"  • Rajan+ & Ours Sync: {rajan_ours_agree}/{len(merged)} ({rajan_ours_agree/len(merged)*100:.1f}%)")
    
    # Disagreement 분석
    disagree_df = merged[~((merged['corvi_pred'] == merged['rajan_pred']) & 
                           (merged['rajan_pred'] == merged['ours_pred']))]
    
    if len(disagree_df) > 0:
        print(f"\n🔍 Disagreement Details ({len(disagree_df)} images):")
        for idx, row in disagree_df.head(10).iterrows():
            print(f"  {row['filename_short']:25s} | C: {row['corvi_prob']:.3f} ({row['corvi_pred'][0]}) | "
                  f"R: {row['rajan_prob']:.3f} ({row['rajan_pred'][0]}) | "
                  f"O: {row['ours_prob']:.3f} ({row['ours_pred'][0]})")
        if len(disagree_df) > 10:
            print(f"  ... and {len(disagree_df)-10} more disagreements")
    
    # 상관관계
    print(f"\n📈 Probability Correlations:")
    corr_cr = merged['corvi_prob'].corr(merged['rajan_prob'])
    corr_co = merged['corvi_prob'].corr(merged['ours_prob'])
    corr_ro = merged['rajan_prob'].corr(merged['ours_prob'])
    print(f"  • Corvi+ & Rajan+:    {corr_cr:.4f}")
    print(f"  • Corvi+ & Ours Sync: {corr_co:.4f}")
    print(f"  • Rajan+ & Ours Sync: {corr_ro:.4f}")
    
    # Voting Analysis
    merged['vote_fake'] = (merged['corvi_pred'] == 'FAKE').astype(int) + \
                          (merged['rajan_pred'] == 'FAKE').astype(int) + \
                          (merged['ours_pred'] == 'FAKE').astype(int)
    
    print(f"\n🗳️ Majority Voting Analysis:")
    for votes in [0, 1, 2, 3]:
        count = (merged['vote_fake'] == votes).sum()
        print(f"  • {votes}/3 models vote FAKE: {count} images ({count/len(merged)*100:.1f}%)")
    
    return merged

def save_results_csv(merged_df, output_dir):
    """CSV로 결과 저장"""
    
    # 전체 결과 저장
    full_path = f"{output_dir}/gemini_full_results_3models.csv"
    merged_df.to_csv(full_path, index=False)
    
    # 요약 통계 생성 및 저장
    summary = pd.DataFrame({
        'Metric': [
            'Total Images',
            'Detection Rate (%)', 
            'Mean Probability', 
            'Std Deviation', 
            'Min Probability', 
            'Max Probability',
            'Images Detected as Fake',
            'Images Detected as Real'
        ],
        'Corvi+': [
            len(merged_df),
            round((merged_df['corvi_pred'] == 'FAKE').mean() * 100, 2),
            round(merged_df['corvi_prob'].mean(), 4),
            round(merged_df['corvi_prob'].std(), 4),
            round(merged_df['corvi_prob'].min(), 4),
            round(merged_df['corvi_prob'].max(), 4),
            (merged_df['corvi_pred'] == 'FAKE').sum(),
            (merged_df['corvi_pred'] == 'REAL').sum()
        ],
        'Rajan+': [
            len(merged_df),
            round((merged_df['rajan_pred'] == 'FAKE').mean() * 100, 2),
            round(merged_df['rajan_prob'].mean(), 4),
            round(merged_df['rajan_prob'].std(), 4),
            round(merged_df['rajan_prob'].min(), 4),
            round(merged_df['rajan_prob'].max(), 4),
            (merged_df['rajan_pred'] == 'FAKE').sum(),
            (merged_df['rajan_pred'] == 'REAL').sum()
        ],
        'Ours_Sync': [
            len(merged_df),
            round((merged_df['ours_pred'] == 'FAKE').mean() * 100, 2),
            round(merged_df['ours_prob'].mean(), 4),
            round(merged_df['ours_prob'].std(), 4),
            round(merged_df['ours_prob'].min(), 4),
            round(merged_df['ours_prob'].max(), 4),
            (merged_df['ours_pred'] == 'FAKE').sum(),
            (merged_df['ours_pred'] == 'REAL').sum()
        ]
    })
    
    summary_path = f"{output_dir}/gemini_summary_3models.csv"
    summary.to_csv(summary_path, index=False)
    
    print(f"\n📊 Final Summary:")
    print(summary.to_string(index=False))
    
    # Voting 결과 저장
    voting_summary = merged_df['vote_fake'].value_counts().sort_index()
    voting_path = f"{output_dir}/gemini_voting_results.csv"
    voting_df = pd.DataFrame({
        'Votes_for_Fake': voting_summary.index,
        'Number_of_Images': voting_summary.values,
        'Percentage': [f"{v/len(merged_df)*100:.1f}%" for v in voting_summary.values]
    })
    voting_df.to_csv(voting_path, index=False)
    
    print(f"\n💾 Results saved to:")
    print(f"  • Full results: {full_path}")
    print(f"  • Summary: {summary_path}")
    print(f"  • Voting results: {voting_path}")

def main():
    # 파일 경로
    corvi_csv = "./results_20251010_184320/fake_toy_gemini/fake_toy_gemini_corvi_plus_scores.csv"
    rajan_csv = "./results_20251010_184320/fake_toy_gemini/fake_toy_gemini_rajan_plus_scores.csv"
    ours_csv = "./results_20251010_184320/fake_toy_gemini/fake_toy_gemini_ours_sync_scores.csv"
    
    print("="*60)
    print(" GEMINI FAKE DATASET ANALYSIS (43 images)")
    print(" Comparing 3 Models: Corvi+, Rajan+, Ours Sync")
    print("="*60)
    
    # 각 모델 분석
    corvi_results = analyze_model_results(corvi_csv, 'corvi_plus', 'CORVI+')
    rajan_results = analyze_model_results(rajan_csv, 'rajan_plus', 'RAJAN+')
    ours_results = analyze_model_results(ours_csv, 'ours-sync', 'OURS SYNC')
    
    # 세 모델 비교
    merged_results = compare_three_models(corvi_results, rajan_results, ours_results)
    
    # 결과 저장 (CSV만)
    output_dir = "./results_20251010_184320/fake_toy_gemini"
    save_results_csv(merged_results, output_dir)
    
    print(f"\n✅ Analysis complete for 3 models!")

if __name__ == "__main__":
    main()