import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set_style("whitegrid")

# Literature comparison data
models = ['BERT-base\n(Published)', 'ELECTRA-base\n(Published)', 
          'ELECTRA-small\n(Published)', 'My Custom Model\n(ELECTRA-small)']
em_scores = [84.1, 88.7, 75.0, 73.8]
f1_scores = [90.9, 93.2, 82.5, 81.2]
params = ['110M', '110M', '14M', '14M']

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# EM comparison
x = np.arange(len(models))
width = 0.35

bars1 = axes[0].bar(x, em_scores, width, color=['#3498db', '#2ecc71', '#e67e22', '#e74c3c'],
                    edgecolor='black', linewidth=1.2)
axes[0].set_ylabel('Exact Match (%)', fontsize=13)
axes[0].set_title('(A) Exact Match Comparison', fontsize=14, fontweight='bold')
axes[0].set_xticks(x)
axes[0].set_xticklabels(models, fontsize=10)
axes[0].set_ylim([70, 95])
axes[0].grid(axis='y', alpha=0.3)

# Add parameter labels
for i, (bar, param) in enumerate(zip(bars1, params)):
    height = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}%\n({param})', ha='center', va='bottom', fontsize=9)

# F1 comparison
bars2 = axes[1].bar(x, f1_scores, width, color=['#3498db', '#2ecc71', '#e67e22', '#e74c3c'],
                    edgecolor='black', linewidth=1.2)
axes[1].set_ylabel('F1 Score (%)', fontsize=13)
axes[1].set_title('(B) F1 Score Comparison', fontsize=14, fontweight='bold')
axes[1].set_xticks(x)
axes[1].set_xticklabels(models, fontsize=10)
axes[1].set_ylim([78, 95])
axes[1].grid(axis='y', alpha=0.3)

for i, (bar, param) in enumerate(zip(bars2, params)):
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

plt.suptitle('Performance Comparison: Your Model vs Published Results', 
            fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig("figures/literature_comparison.png", dpi=300, bbox_inches='tight')
print("✓ Figure saved: figures/literature_comparison.png")
plt.show()