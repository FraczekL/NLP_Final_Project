import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set_style("whitegrid")

# Load results
with open("results/baseline_evaluation.json") as f:
    baseline = json.load(f)

with open("results/question_only_evaluation.json") as f:
    question_only = json.load(f)

# Create figure
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Overall comparison
models = ['Full Model\n(Baseline)', 'Question-Only\n(Ablation)', 'Random\nGuessing']
em_scores = [
    baseline['exact_match'] * 100,
    question_only['exact_match'] * 100,
    0.1  # Essentially 0% for random
]

colors = ['#2ecc71', '#e74c3c', '#95a5a6']
bars = axes[0].bar(models, em_scores, color=colors, edgecolor='black', linewidth=1.5, alpha=0.8)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

axes[0].set_ylabel('Exact Match (%)', fontsize=13)
axes[0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
axes[0].set_ylim([0, 85])
axes[0].grid(axis='y', alpha=0.3)

# Add interpretation box
axes[0].text(0.5, 0.95, 
            f'Artifact contribution: {question_only["exact_match"]*100:.1f}%\n' +
            f'Context contribution: {(baseline["exact_match"]-question_only["exact_match"])*100:.1f}%',
            transform=axes[0].transAxes,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            verticalalignment='top',
            horizontalalignment='center',
            fontsize=10)

# Plot 2: Breakdown
categories = ['Baseline\nPerformance', 'Question\nArtifacts', 'True Context\nUnderstanding']
values = [
    baseline['exact_match'] * 100,
    question_only['exact_match'] * 100,
    (baseline['exact_match'] - question_only['exact_match']) * 100
]
colors_breakdown = ['#3498db', '#e74c3c', '#2ecc71']

bars2 = axes[1].bar(categories, values, color=colors_breakdown, edgecolor='black', linewidth=1.5, alpha=0.8)

for bar in bars2:
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

axes[1].set_ylabel('Contribution to Accuracy (%)', fontsize=13)
axes[1].set_title('Performance Breakdown', fontsize=14, fontweight='bold')
axes[1].set_ylim([0, 85])
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig("figures/baseline_vs_ablation.png", dpi=300, bbox_inches='tight')
print("✓ Figure saved to figures/baseline_vs_ablation.png")

# Create summary
print(f"\n{'='*60}")
print("KEY FINDINGS:")
print("="*60)
print(f"1. Baseline model: {baseline['exact_match']*100:.1f}% EM")
print(f"2. Question-only model: {question_only['exact_match']*100:.1f}% EM")
print(f"3. Artifact contribution: {question_only['exact_match']*100:.1f}%")
print(f"4. Context contribution: {(baseline['exact_match']-question_only['exact_match'])*100:.1f}%")
print(f"\n→ {question_only['exact_match']/baseline['exact_match']*100:.1f}% of baseline performance")
print(f"  comes from question patterns alone!")

plt.show()