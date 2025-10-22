# # visualize_gemini.py
# import pandas as pd
# import torch
# import torch.nn.functional as F
# import matplotlib.pyplot as plt
# import numpy as np

# # 데이터 로드
# corvi_df = pd.read_csv("./results_20251010_184320/fake_toy_gemini/fake_toy_gemini_corvi_plus_scores.csv")
# rajan_df = pd.read_csv("./results_20251010_184320/fake_toy_gemini/fake_toy_gemini_rajan_plus_scores.csv")

# corvi_probs = F.sigmoid(torch.tensor(corvi_df['corvi_plus'].values)).numpy()
# rajan_probs = F.sigmoid(torch.tensor(rajan_df['rajan_plus'].values)).numpy()

# # 시각화
# fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# # Corvi+ 히스토그램
# axes[0, 0].hist(corvi_probs, bins=15, edgecolor='black', alpha=0.7, color='blue')
# axes[0, 0].axvline(0.5, color='red', linestyle='--', label='Threshold')
# axes[0, 0].set_title(f'Corvi+ Probability Distribution\nDetection: {(corvi_probs >= 0.5).sum()}/43')
# axes[0, 0].set_xlabel('Fake Probability')
# axes[0, 0].set_ylabel('Count')
# axes[0, 0].legend()

# # Rajan+ 히스토그램
# axes[0, 1].hist(rajan_probs, bins=15, edgecolor='black', alpha=0.7, color='green')
# axes[0, 1].axvline(0.5, color='red', linestyle='--', label='Threshold')
# axes[0, 1].set_title(f'Rajan+ Probability Distribution\nDetection: {(rajan_probs >= 0.5).sum()}/43')
# axes[0, 1].set_xlabel('Fake Probability')
# axes[0, 1].set_ylabel('Count')
# axes[0, 1].legend()

# # 산점도 비교
# axes[1, 0].scatter(corvi_probs, rajan_probs, alpha=0.6)
# axes[1, 0].plot([0, 1], [0, 1], 'k--', alpha=0.3)
# axes[1, 0].axvline(0.5, color='red', linestyle='--', alpha=0.3)
# axes[1, 0].axhline(0.5, color='red', linestyle='--', alpha=0.3)
# axes[1, 0].set_xlabel('Corvi+ Probability')
# axes[1, 0].set_ylabel('Rajan+ Probability')
# axes[1, 0].set_title('Model Agreement')

# # 이미지별 점수
# x = range(len(corvi_probs))
# axes[1, 1].plot(x, corvi_probs, 'b-', label='Corvi+', alpha=0.7)
# axes[1, 1].plot(x, rajan_probs, 'g-', label='Rajan+', alpha=0.7)
# axes[1, 1].axhline(0.5, color='red', linestyle='--', alpha=0.3)
# axes[1, 1].set_xlabel('Image Index')
# axes[1, 1].set_ylabel('Fake Probability')
# axes[1, 1].set_title('Per-Image Scores')
# axes[1, 1].legend()

# plt.tight_layout()
# plt.savefig('./results_20251010_184320/fake_toy_gemini/gemini_visualization.png', dpi=150)
# plt.show()
# visualize_gemini_3models.py
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# 데이터 로드
corvi_df = pd.read_csv("./results_20251010_184320/fake_toy_gemini/fake_toy_gemini_corvi_plus_scores.csv")
rajan_df = pd.read_csv("./results_20251010_184320/fake_toy_gemini/fake_toy_gemini_rajan_plus_scores.csv")
ours_df = pd.read_csv("./results_20251010_184320/fake_toy_gemini/fake_toy_gemini_ours_sync_scores.csv")

# 확률 계산
corvi_probs = F.sigmoid(torch.tensor(corvi_df['corvi_plus'].values)).numpy()
rajan_probs = F.sigmoid(torch.tensor(rajan_df['rajan_plus'].values)).numpy()
ours_probs = F.sigmoid(torch.tensor(ours_df['ours-sync'].values)).numpy()

# 색상 설정
colors = {'corvi': '#2E86AB', 'rajan': '#A23B72', 'ours': '#F18F01'}

# Figure 1: 히스토그램과 산점도
fig1, axes = plt.subplots(3, 3, figsize=(15, 12))

# 1행: 각 모델의 히스토그램
models_data = [
    (corvi_probs, 'Corvi+', colors['corvi']),
    (rajan_probs, 'Rajan+', colors['rajan']),
    (ours_probs, 'Ours Sync', colors['ours'])
]

for idx, (probs, name, color) in enumerate(models_data):
    ax = axes[0, idx]
    ax.hist(probs, bins=15, edgecolor='black', alpha=0.7, color=color)
    ax.axvline(0.5, color='red', linestyle='--', linewidth=2, label='Threshold')
    ax.set_title(f'{name} Probability Distribution\nDetection: {(probs >= 0.5).sum()}/43 ({(probs >= 0.5).sum()/43*100:.1f}%)')
    ax.set_xlabel('Fake Probability')
    ax.set_ylabel('Count')
    ax.legend()
    ax.grid(True, alpha=0.3)

# 2행: Pairwise 산점도
scatter_pairs = [
    (corvi_probs, rajan_probs, 'Corvi+', 'Rajan+'),
    (corvi_probs, ours_probs, 'Corvi+', 'Ours Sync'),
    (rajan_probs, ours_probs, 'Rajan+', 'Ours Sync')
]

for idx, (x_probs, y_probs, x_name, y_name) in enumerate(scatter_pairs):
    ax = axes[1, idx]
    
    # 색상 코딩: 둘 다 FAKE, 둘 다 REAL, 불일치
    both_fake = (x_probs >= 0.5) & (y_probs >= 0.5)
    both_real = (x_probs < 0.5) & (y_probs < 0.5)
    disagree = ~(both_fake | both_real)
    
    ax.scatter(x_probs[both_fake], y_probs[both_fake], alpha=0.6, color='red', label='Both FAKE', s=50)
    ax.scatter(x_probs[both_real], y_probs[both_real], alpha=0.6, color='blue', label='Both REAL', s=50)
    ax.scatter(x_probs[disagree], y_probs[disagree], alpha=0.6, color='orange', label='Disagree', s=50)
    
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
    ax.axvline(0.5, color='gray', linestyle='--', alpha=0.3)
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.3)
    ax.set_xlabel(f'{x_name} Probability')
    ax.set_ylabel(f'{y_name} Probability')
    
    # 상관계수 추가
    correlation = np.corrcoef(x_probs, y_probs)[0, 1]
    ax.set_title(f'{x_name} vs {y_name}\nCorrelation: {correlation:.3f}')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)

# 3행: 결합 분석
# 3-1: 모든 모델 히스토그램 오버레이
ax = axes[2, 0]
ax.hist(corvi_probs, bins=15, alpha=0.5, label='Corvi+', color=colors['corvi'])
ax.hist(rajan_probs, bins=15, alpha=0.5, label='Rajan+', color=colors['rajan'])
ax.hist(ours_probs, bins=15, alpha=0.5, label='Ours Sync', color=colors['ours'])
ax.axvline(0.5, color='red', linestyle='--', linewidth=2)
ax.set_xlabel('Fake Probability')
ax.set_ylabel('Count')
ax.set_title('All Models Distribution Overlay')
ax.legend()
ax.grid(True, alpha=0.3)

# 3-2: Voting 분석
ax = axes[2, 1]
voting_results = []
for i in range(len(corvi_probs)):
    votes = sum([corvi_probs[i] >= 0.5, rajan_probs[i] >= 0.5, ours_probs[i] >= 0.5])
    voting_results.append(votes)

vote_counts = [voting_results.count(i) for i in range(4)]
bars = ax.bar(range(4), vote_counts, color=['green', 'yellow', 'orange', 'red'])
ax.set_xlabel('Number of Models Voting FAKE')
ax.set_ylabel('Number of Images')
ax.set_title('Majority Voting Analysis')
ax.set_xticks(range(4))
ax.set_xticklabels(['0/3', '1/3', '2/3', '3/3'])

# 막대 위에 숫자 표시
for bar, count in zip(bars, vote_counts):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{count}\n({count/43*100:.1f}%)',
            ha='center', va='bottom')
ax.grid(True, alpha=0.3, axis='y')

# 3-3: 평균 확률 비교
ax = axes[2, 2]
mean_probs = [corvi_probs.mean(), rajan_probs.mean(), ours_probs.mean()]
std_probs = [corvi_probs.std(), rajan_probs.std(), ours_probs.std()]
x_pos = np.arange(len(mean_probs))

bars = ax.bar(x_pos, mean_probs, yerr=std_probs, capsize=5, 
               color=[colors['corvi'], colors['rajan'], colors['ours']], alpha=0.7)
ax.axhline(0.5, color='red', linestyle='--', alpha=0.5, label='Threshold')
ax.set_ylabel('Mean Probability')
ax.set_title('Model Statistics Comparison')
ax.set_xticks(x_pos)
ax.set_xticklabels(['Corvi+', 'Rajan+', 'Ours Sync'])

# 막대 위에 값 표시
for bar, mean, std in zip(bars, mean_probs, std_probs):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{mean:.3f}\n±{std:.3f}',
            ha='center', va='bottom')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('./results_20251010_184320/fake_toy_gemini/gemini_visualization_3models.png', dpi=150, bbox_inches='tight')
plt.show()

# Figure 2: 시계열 비교와 상세 분석
fig2, axes = plt.subplots(2, 2, figsize=(14, 10))

# 2-1: 이미지별 점수 (시계열)
ax = axes[0, 0]
x = range(len(corvi_probs))
ax.plot(x, corvi_probs, '-', label='Corvi+', alpha=0.7, color=colors['corvi'], linewidth=2)
ax.plot(x, rajan_probs, '-', label='Rajan+', alpha=0.7, color=colors['rajan'], linewidth=2)
ax.plot(x, ours_probs, '-', label='Ours Sync', alpha=0.7, color=colors['ours'], linewidth=2)
ax.axhline(0.5, color='red', linestyle='--', alpha=0.5, linewidth=2)
ax.fill_between(x, 0.5, 1, alpha=0.1, color='red')
ax.set_xlabel('Image Index')
ax.set_ylabel('Fake Probability')
ax.set_title('Per-Image Scores Comparison')
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)

# 2-2: Box plot 비교
ax = axes[0, 1]
box_data = [corvi_probs, rajan_probs, ours_probs]
bp = ax.boxplot(box_data, labels=['Corvi+', 'Rajan+', 'Ours Sync'], 
                 patch_artist=True, notch=True)

for patch, color in zip(bp['boxes'], [colors['corvi'], colors['rajan'], colors['ours']]):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)

ax.axhline(0.5, color='red', linestyle='--', alpha=0.5, linewidth=2)
ax.set_ylabel('Fake Probability')
ax.set_title('Distribution Comparison (Box Plot)')
ax.grid(True, alpha=0.3, axis='y')

# 2-3: 차이 분석 (Difference from mean)
ax = axes[1, 0]
mean_all = (corvi_probs + rajan_probs + ours_probs) / 3
diff_corvi = corvi_probs - mean_all
diff_rajan = rajan_probs - mean_all
diff_ours = ours_probs - mean_all

ax.bar(x, diff_corvi, alpha=0.5, label='Corvi+ - Mean', color=colors['corvi'])
ax.bar(x, diff_rajan, alpha=0.5, label='Rajan+ - Mean', color=colors['rajan'])
ax.bar(x, diff_ours, alpha=0.5, label='Ours Sync - Mean', color=colors['ours'])
ax.set_xlabel('Image Index')
ax.set_ylabel('Difference from Mean')
ax.set_title('Model Deviation from Mean Prediction')
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)

# 2-4: Agreement Heatmap
ax = axes[1, 1]
agreement_matrix = np.array([
    [1.0, 
     np.corrcoef(corvi_probs, rajan_probs)[0, 1],
     np.corrcoef(corvi_probs, ours_probs)[0, 1]],
    [np.corrcoef(rajan_probs, corvi_probs)[0, 1],
     1.0,
     np.corrcoef(rajan_probs, ours_probs)[0, 1]],
    [np.corrcoef(ours_probs, corvi_probs)[0, 1],
     np.corrcoef(ours_probs, rajan_probs)[0, 1],
     1.0]
])

im = ax.imshow(agreement_matrix, cmap='RdYlGn', vmin=0, vmax=1)
ax.set_xticks(np.arange(3))
ax.set_yticks(np.arange(3))
ax.set_xticklabels(['Corvi+', 'Rajan+', 'Ours Sync'])
ax.set_yticklabels(['Corvi+', 'Rajan+', 'Ours Sync'])

# 값 표시
for i in range(3):
    for j in range(3):
        text = ax.text(j, i, f'{agreement_matrix[i, j]:.3f}',
                      ha="center", va="center", color="black", fontsize=12)

ax.set_title('Correlation Matrix')
plt.colorbar(im, ax=ax)

plt.tight_layout()
plt.savefig('./results_20251010_184320/fake_toy_gemini/gemini_detailed_analysis_3models.png', dpi=150, bbox_inches='tight')
plt.show()

# 통계 요약 출력
print("="*60)
print("Model Performance Summary")
print("="*60)
print(f"Corvi+:    Detection Rate: {(corvi_probs >= 0.5).sum()/43*100:.1f}%, Mean: {corvi_probs.mean():.3f}, Std: {corvi_probs.std():.3f}")
print(f"Rajan+:    Detection Rate: {(rajan_probs >= 0.5).sum()/43*100:.1f}%, Mean: {rajan_probs.mean():.3f}, Std: {rajan_probs.std():.3f}")
print(f"Ours Sync: Detection Rate: {(ours_probs >= 0.5).sum()/43*100:.1f}%, Mean: {ours_probs.mean():.3f}, Std: {ours_probs.std():.3f}")
print("="*60)