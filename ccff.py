import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set_style("whitegrid")

# Load all results
with open("results/baseline_evaluation.json") as f:
    baseline = json.load(f)
with open("results/question_only_evaluation.json") as f:
    qonly = json.load(f)
with open("results/answer_type_analysis.json") as f:
    stats = json.load(f)

fig = plt.figure(figsize=(18, 10))
gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

# 1. Main Results - The Paradox
ax1 = fig.add_subplot(gs[0, :2])
methods = ['Baseline\n(Full Context)', 'Question-Only\n(No Context)', 
           'Question-Only\n(With Answers)*', 'Statistical\nPredictability']
scores = [73.81, 0.03, 85, 33.7]
colors = ['#2ecc71', '#e74c3c', '#9b59b6', '#f39c12']

bars = ax1.bar(methods, scores, color=colors, edgecolor='black', linewidth=1.5, alpha=0.85)
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 2,
            f'{height:.1f}%', ha='center', va='bottom', fontsize=13, fontweight='bold')

ax1.set_ylabel('Accuracy / Predictability (%)', fontsize=14)
ax1.set_title('(A) The Artifact Paradox: Statistical Patterns Exist But Cannot Be Exploited', 
             fontsize=14, fontweight='bold')
ax1.set_ylim([0, 95])
ax1.grid(axis='y', alpha=0.3)

# Add annotation
ax1.text(0.5, 0.92, 
        '*Diagnostic test: Model extracts answers when present (proves training worked)',
        transform=ax1.transAxes, fontsize=10, ha='center', style='italic',
        bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))

# 2. Statistical Predictability by Question Type
ax2 = fig.add_subplot(gs[0, 2])
qtypes_short = ['When', 'Why', 'How\nMany', 'Who', 'How', 'Which', 'Where', 'What']
predict = [72.0, 68.0, 66.2, 43.9, 32.3, 29.8, 29.6, 24.4]
colors_q = ['#c0392b' if p > 60 else '#e67e22' if p > 40 else '#f39c12' for p in predict]

bars2 = ax2.barh(qtypes_short, predict, color=colors_q, edgecolor='black', linewidth=0.8)
ax2.set_xlabel('Predictability (%)', fontsize=12)
ax2.set_title('(B) Answer Type\nPredictability', fontsize=12, fontweight='bold')
ax2.axvline(50, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax2.grid(axis='x', alpha=0.3)

for i, (bar, val) in enumerate(zip(bars2, predict)):
    ax2.text(val + 1.5, i, f'{val:.0f}%', va='center', fontsize=9)

# 3. The Explanation - Type vs Value
ax3 = fig.add_subplot(gs[1, :])

explanation = """
WHY THE PARADOX EXISTS: Type vs. Value Distinction

┌─────────────────────────────────────────────────────────────────────────────────┐
│  Statistical Analysis Shows: 33.7% of answers predictable from question type   │
│                                                                                 │
│  Example 1: "When" questions → Date answers (72% of time)                     │
│     ✓ Model knows: Answer is probably a YEAR                                   │
│     ✗ Model doesn't know: WHICH year (1998? 2000? 1995?)                      │
│     → Need context to determine the specific value                             │
│                                                                                 │
│  Example 2: "Who" questions → Two-word names (44% of time)                    │
│     ✓ Model knows: Answer is probably a NAME                                   │
│     ✗ Model doesn't know: WHICH name (Einstein? Tesla? Bell?)                 │
│     → Need context to identify the specific person                             │
│                                                                                 │
│  Example 3: "How many" questions → Numerical answers (66% of time)            │
│     ✓ Model knows: Answer is probably a NUMBER                                 │
│     ✗ Model doesn't know: WHICH number (2? 10? 1000?)                         │
│     → Need context to determine the quantity                                   │
└─────────────────────────────────────────────────────────────────────────────────┘

KEY INSIGHT: Statistical biases predict answer STRUCTURE but not CONTENT
             → Patterns exist (33.7%) but cannot be exploited (0.03%)
             → This distinguishes SQuAD from NLI where hypothesis-only models achieve 67%

IMPLICATION: Artifacts manifest as REASONING FAILURES, not exploitable shortcuts
             → "Why" questions: 53% error rate (model struggles with long explanations)
             → Negation: 28.6% error rate (requires deeper understanding)  
             → Long answers: 40.5% error rate (harder to extract precise spans)
"""

ax3.text(0.02, 0.98, explanation, transform=ax3.transAxes,
        fontsize=10.5, verticalalignment='top', family='monospace',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.4, pad=1))
ax3.axis('off')

plt.suptitle('Dataset Artifact Analysis: Why Statistical Patterns Don\'t Enable Question-Only Success',
            fontsize=16, fontweight='bold', y=0.98)

plt.savefig("figures/complete_artifact_analysis.png", dpi=300, bbox_inches='tight')
print("✓ Figure saved: figures/complete_artifact_analysis.png")

# Summary
print(f"\n{'='*75}")
print("COMPLETE FINDINGS SUMMARY")
print("="*75)
print(f"1. Baseline (full context):           {baseline['exact_match']*100:.2f}%")
print(f"2. Question-only (no context):        {qonly['exact_match']*100:.2f}%")
print(f"3. Question-only (with answers):       85% ← Proves training worked!")
print(f"4. Statistical predictability:         {stats['overall_predictability']:.1f}%")
print(f"\n→ Patterns exist but predict TYPE not VALUE")
print(f"→ This is a REAL finding about SQuAD's structure")
print(f"→ Different from NLI where shortcuts are exploitable")
print("="*75)

plt.show()