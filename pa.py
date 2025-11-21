from datasets import load_dataset
import json
import matplotlib.pyplot as plt
import numpy as np

dataset = load_dataset("squad")
with open("results/baseline_predictions.json") as f:
    preds = json.load(f)

# Analyze where answers appear
positions = []
correct_positions = []
error_positions = []

for i, ex in enumerate(dataset["validation"]):
    answer_start = ex["answers"]["answer_start"][0]
    context_len = len(ex["context"])
    rel_pos = answer_start / context_len
    
    positions.append(rel_pos)
    if preds[i]["exact_match"] == 1:
        correct_positions.append(rel_pos)
    else:
        error_positions.append(rel_pos)

# Plot
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist([correct_positions, error_positions], bins=30, 
        label=['Correct', 'Errors'], color=['green', 'red'], alpha=0.6)
ax.set_xlabel('Answer Position in Context (0=start, 1=end)')
ax.set_ylabel('Frequency')
ax.set_title('Model Performance by Answer Position')
ax.legend()
plt.savefig("figures/position_analysis.png", dpi=300)
print("✓ Figure saved: figures/position_analysis.png")
plt.show()