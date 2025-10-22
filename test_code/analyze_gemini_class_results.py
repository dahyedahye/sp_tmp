# analyze_gemini_class_results.py
import pandas as pd
import torch
import torch.nn.functional as F
import numpy as np
import os
import matplotlib.pyplot as plt

def analyze_class_results(base_dir, class_name, models=['corvi_plus', 'rajan_plus', 'ours_sync']):
    """특정 클래스 결과 분석"""
    
    results = {}
    
    for model in models:
        csv_file = f"{base_dir}/gemini_class_{class_name}_{model}_scores.csv"
        if not os.path.exists(csv_file):
            continue
        
        df = pd.read_csv(csv_file)
        logits = df[model].values
        probs = F.sigmoid(torch.tensor(logits)).numpy()
        
        results[model] = {
            'count': len(probs),
            'mean_prob': probs.mean(),
            'std_prob': probs.std(),
            'detection_rate': (probs >= 0.5).mean() * 100,
            'detected': (probs >= 0.5).sum(),
            'min_prob': probs.min(),
            'max_prob': probs.max(),
            'probs': probs
        }
    
    return results

def analyze_all_classes():
    """모든 클래스 분석"""
    
    base_dir = "./results_20251015/fake_toy_gemini_class"
    classes = ['full_body', 'graphics', 'illustration', 'nature', 'portrait', 'scene', 'all_classes']
    models = ['corvi_plus', 'rajan_plus', 'ours_sync']
    
    print("="*70)
    print(" GEMINI CLASS DATASET ANALYSIS")
    print("="*70)
    
    all_results = {}
    
    # 각 클래스별 분석
    for cls in classes:
        print(f"\n{'='*50}")
        print(f" Class: {cls.upper()}")
        print('='*50)
        
        class_results = analyze_class_results(base_dir, cls, models)
        all_results[cls] = class_results
        
        # 모델별 결과 출력
        for model in models:
            if model in class_results:
                r = class_results[model]
                print(f"\n{model.upper()}:")
                print(f"  • Images: {r['count']}")
                print(f"  • Detection Rate: {r['detected']}/{r['count']} ({r['detection_rate']:.1f}%)")
                print(f"  • Mean Probability: {r['mean_prob']:.4f}")
                print(f"  • Std Deviation: {r['std_prob']:.4f}")
                print(f"  • Range: [{r['min_prob']:.4f}, {r['max_prob']:.4f}]")
    
    # 전체 요약 테이블
    print("\n" + "="*70)
    print(" SUMMARY TABLE")
    print("="*70)
    
    # 각 모델별 요약
    for model in models:
        print(f"\n{model.upper()} - Detection Rates by Class:")
        print(f"{'Class':<15} {'Images':<10} {'Detection Rate':<20} {'Mean Prob':<12}")
        print("-"*60)
        
        for cls in classes:
            if cls in all_results and model in all_results[cls]:
                r = all_results[cls][model]
                print(f"{cls:<15} {r['count']:<10} {r['detection_rate']:>6.1f}%"
                      f"              {r['mean_prob']:.4f}")
    
    # 비교 분석
    print("\n" + "="*70)
    print(" MODEL COMPARISON")
    print("="*70)
    
    # All classes 결과로 전체 비교
    if 'all_classes' in all_results:
        all_class = all_results['all_classes']
        
        print(f"\nOverall Performance (All Classes Combined):")
        print(f"{'Model':<15} {'Detection Rate':<20} {'Mean Prob':<15}")
        print("-"*50)
        
        for model in models:
            if model in all_class:
                r = all_class[model]
                print(f"{model:<15} {r['detection_rate']:>6.1f}%"
                      f"              {r['mean_prob']:.4f}")
        
        # 모델 간 상관관계 (all_classes 데이터 사용)
        if len([m for m in models if m in all_class]) >= 2:
            print("\n📈 Model Correlations (All Classes):")
            
            # 상관관계 계산을 위해 확률값들을 DataFrame으로
            prob_data = {}
            for model in models:
                if model in all_class:
                    prob_data[model] = all_class[model]['probs']
            
            if len(prob_data) >= 2:
                prob_df = pd.DataFrame(prob_data)
                corr_matrix = prob_df.corr()
                
                for i, model1 in enumerate(prob_df.columns):
                    for j, model2 in enumerate(prob_df.columns):
                        if i < j:  # 상삼각 행렬만
                            print(f"  • {model1} vs {model2}: {corr_matrix.loc[model1, model2]:.4f}")
    
    # 결과 저장
    save_class_summary(all_results, base_dir)
    
    return all_results

def save_class_summary(all_results, output_dir):
    """클래스별 결과 요약 저장"""
    
    summary_data = []
    
    for cls in all_results:
        for model in all_results[cls]:
            row = {
                'class': cls,
                'model': model,
                **{k: v for k, v in all_results[cls][model].items() if k != 'probs'}
            }
            summary_data.append(row)
    
    df = pd.DataFrame(summary_data)
    summary_path = f"{output_dir}/gemini_class_analysis_summary.csv"
    df.to_csv(summary_path, index=False)
    
    print(f"\n💾 Summary saved to: {summary_path}")

def create_visualization(all_results, output_dir):
    """결과 시각화"""
    
    # 클래스별 detection rate 비교 플롯
    classes = ['full_body', 'graphics', 'illustration', 'nature', 'portrait', 'scene']
    models = ['corvi_plus', 'rajan_plus', 'ours_sync']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Detection Rate 막대 그래프
    ax = axes[0, 0]
    x = np.arange(len(classes))
    width = 0.25
    
    for i, model in enumerate(models):
        rates = []
        for cls in classes:
            if cls in all_results and model in all_results[cls]:
                rates.append(all_results[cls][model]['detection_rate'])
            else:
                rates.append(0)
        
        ax.bar(x + i*width - width, rates, width, label=model.replace('_', ' ').title())
    
    ax.set_xlabel('Class')
    ax.set_ylabel('Detection Rate (%)')
    ax.set_title('Detection Rate by Class and Model')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Mean Probability 라인 그래프
    ax = axes[0, 1]
    
    for model in models:
        means = []
        for cls in classes:
            if cls in all_results and model in all_results[cls]:
                means.append(all_results[cls][model]['mean_prob'])
            else:
                means.append(None)
        
        ax.plot(classes, means, 'o-', label=model.replace('_', ' ').title(), markersize=8)
    
    ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.3, label='Threshold')
    ax.set_xlabel('Class')
    ax.set_ylabel('Mean Probability')
    ax.set_title('Mean Fake Probability by Class')
    ax.set_xticklabels(classes, rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 이미지 수 분포
    ax = axes[1, 0]
    if 'full_body' in all_results and 'corvi_plus' in all_results['full_body']:
        counts = [all_results[cls]['corvi_plus']['count'] if cls in all_results and 'corvi_plus' in all_results[cls] else 0 
                  for cls in classes]
        ax.pie(counts, labels=classes, autopct='%1.1f%%')
        ax.set_title('Image Distribution by Class')
    
    # 전체 성능 비교
    ax = axes[1, 1]
    if 'all_classes' in all_results:
        model_rates = []
        model_names = []
        
        for model in models:
            if model in all_results['all_classes']:
                model_rates.append(all_results['all_classes'][model]['detection_rate'])
                model_names.append(model.replace('_', ' ').title())
        
        bars = ax.bar(model_names, model_rates, color=['blue', 'green', 'orange'])
        ax.set_ylabel('Detection Rate (%)')
        ax.set_title('Overall Detection Performance')
        ax.set_ylim([0, 100])
        
        # 값 표시
        for bar, rate in zip(bars, model_rates):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   f'{rate:.1f}%', ha='center')
    
    plt.suptitle('Gemini Class Dataset Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/gemini_class_analysis.png', dpi=150, bbox_inches='tight')
    print(f"📊 Visualization saved to: {output_dir}/gemini_class_analysis.png")

def main():
    # Gemini Class 분석
    all_results = analyze_all_classes()
    
    # 시각화
    output_dir = "./results_20251015/fake_toy_gemini_class"
    create_visualization(all_results, output_dir)
    
    print("\n✅ Gemini Class Analysis complete!")

if __name__ == "__main__":
    main()