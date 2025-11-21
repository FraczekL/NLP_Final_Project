import json
import pandas as pd
import matplotlib.pyplot as plt

# Load all your results
with open("results/baseline_evaluation.json") as f:
    baseline = json.load(f)
with open("results/question_only_evaluation.json") as f:
    qonly = json.load(f)
with open("results/answer_type_analysis.json") as f:
    stats = json.load(f)
with open("results/error_analysis_summary.json") as f:
    errors = json.load(f)

# Create summary table
summary_data = {
    "Metric": [
        "Overall EM",
        "Overall F1",
        "Question-Only EM",
        "Question-Only (w/ answers)",
        "Statistical Predictability",
        "Total Errors",
        "Empty Predictions",
        "Negation Error Rate",
        "Long Answer Error Rate",
        "'Why' Question Error Rate"
    ],
    "Value": [
        f"{baseline['exact_match']*100:.2f}%",
        f"{baseline['f1_score']*100:.2f}%",
        f"{qonly['exact_match']*100:.2f}%",
        "85.0%",
        f"{stats['overall_predictability']:.1f}%",
        f"{errors['total_errors']}",
        f"{errors['empty_predictions']} ({errors['empty_predictions']/errors['total_errors']*100:.1f}%)",
        "28.6%",
        "40.5%",
        "53.0%"
    ]
}

df = pd.DataFrame(summary_data)

# Create figure with table
fig, ax = plt.subplots(figsize=(10, 8))
ax.axis('tight')
ax.axis('off')

table = ax.table(cellText=df.values, colLabels=df.columns,
                cellLoc='left', loc='center',
                colWidths=[0.7, 0.3])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

# Style header
for i in range(len(df.columns)):
    table[(0, i)].set_facecolor('#3498db')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Alternate row colors
for i in range(1, len(df) + 1):
    if i % 2 == 0:
        for j in range(len(df.columns)):
            table[(i, j)].set_facecolor('#ecf0f1')

plt.title('Complete Results Summary', fontsize=16, fontweight='bold', pad=20)
plt.savefig("figures/results_summary_table.png", dpi=300, bbox_inches='tight')
print("✓ Figure saved: figures/results_summary_table.png")
plt.show()

# Also save as CSV for paper
df.to_csv("results/complete_summary.csv", index=False)
print("✓ CSV saved: results/complete_summary.csv")