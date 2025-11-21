import json
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set style
sns.set_style("whitegrid")

# Load FULL predictions (need to regenerate without [:100] limit)
print("Loading predictions...")
with open("results/baseline_predictions.json") as f:
    predictions = json.load(f)

# If file only has 100, we need to re-evaluate
if len(predictions) < 10000:
    print(f"⚠️  WARNING: Only {len(predictions)} predictions found!")
    print("Your results file was truncated. Need to save full predictions.")
    print("Re-run evaluation without [:100] limit.")
else:
    print(f"✓ Loaded {len(predictions)} predictions")

# Separate correct and incorrect
correct = [p for p in predictions if p["exact_match"] == 1]
errors = [p for p in predictions if p["exact_match"] == 0]

print(f"\n{'='*60}")
print("OVERALL STATISTICS")
print("="*60)
print(f"Total examples: {len(predictions)}")
print(f"Correct: {len(correct)} ({len(correct)/len(predictions)*100:.2f}%)")
print(f"Errors: {len(errors)} ({len(errors)/len(predictions)*100:.2f}%)")

# Question type analysis
def get_question_type(question):
    q_lower = question.lower().strip()
    if q_lower.startswith("what"): return "What"
    elif q_lower.startswith("who"): return "Who"
    elif q_lower.startswith("when"): return "When"
    elif q_lower.startswith("where"): return "Where"
    elif q_lower.startswith("why"): return "Why"
    elif q_lower.startswith("how"): return "How"
    elif q_lower.startswith("which"): return "Which"
    else: return "Other"

# Analyze by question type
error_by_type = defaultdict(list)
correct_by_type = defaultdict(list)
total_by_type = defaultdict(int)

for pred in predictions:
    qtype = get_question_type(pred["question"])
    total_by_type[qtype] += 1
    if pred["exact_match"] == 0:
        error_by_type[qtype].append(pred)
    else:
        correct_by_type[qtype].append(pred)

print(f"\n{'='*60}")
print("PERFORMANCE BY QUESTION TYPE")
print("="*60)
print(f"{'Type':<10} {'Correct':<8} {'Errors':<8} {'Total':<8} {'Accuracy':<10} {'Error Rate':<10}")
print("-"*60)

qtypes_sorted = sorted(total_by_type.keys(), key=lambda x: len(error_by_type[x])/total_by_type[x])

for qtype in qtypes_sorted:
    error_count = len(error_by_type[qtype])
    correct_count = len(correct_by_type[qtype])
    total = total_by_type[qtype]
    accuracy = correct_count / total * 100
    error_rate = error_count / total * 100
    print(f"{qtype:<10} {correct_count:<8} {error_count:<8} {total:<8} {accuracy:>6.1f}%     {error_rate:>6.1f}%")

# Error pattern analysis
print(f"\n{'='*60}")
print("ERROR PATTERN ANALYSIS")
print("="*60)

# 1. Empty predictions
empty_predictions = [e for e in errors if not e.get("pred_answer", "").strip()]
print(f"\n1. Empty Predictions: {len(empty_predictions)} ({len(empty_predictions)/len(errors)*100:.1f}% of errors)")
if empty_predictions:
    print("   Examples:")
    for i, ex in enumerate(empty_predictions[:3]):
        print(f"   {i+1}. Q: {ex['question']}")
        print(f"      True: {ex['ground_truths'][0]}")

# 2. Numerical answers
numerical_errors = [e for e in errors if any(c.isdigit() for c in e['ground_truths'][0])]
numerical_total = [p for p in predictions if any(c.isdigit() for c in p['ground_truths'][0])]
print(f"\n2. Numerical Answers: {len(numerical_errors)}/{len(numerical_total)} errors ({len(numerical_errors)/len(numerical_total)*100:.1f}% error rate)")
if numerical_errors:
    print("   Examples:")
    for i, ex in enumerate(numerical_errors[:3]):
        print(f"   {i+1}. Q: {ex['question']}")
        print(f"      True: {ex['ground_truths'][0]}")
        print(f"      Pred: {ex.get('pred_answer', '[empty]')}")

# 3. Negation in questions
negation_keywords = ["not", "n't", "never", "no", "none", "neither", "without"]
negation_errors = [e for e in errors if any(neg in e['question'].lower() for neg in negation_keywords)]
negation_total = [p for p in predictions if any(neg in p['question'].lower() for neg in negation_keywords)]
print(f"\n3. Questions with Negation: {len(negation_errors)}/{len(negation_total)} errors ({len(negation_errors)/len(negation_total)*100:.1f}% error rate)")
if negation_errors:
    print("   Examples:")
    for i, ex in enumerate(negation_errors[:3]):
        print(f"   {i+1}. Q: {ex['question']}")
        print(f"      True: {ex['ground_truths'][0]}")
        print(f"      Pred: {ex.get('pred_answer', '[empty]')}")

# 4. Answer length analysis
short_answer_errors = [e for e in errors if len(e['ground_truths'][0].split()) <= 2]
short_answer_total = [p for p in predictions if len(p['ground_truths'][0].split()) <= 2]
long_answer_errors = [e for e in errors if len(e['ground_truths'][0].split()) >= 5]
long_answer_total = [p for p in predictions if len(p['ground_truths'][0].split()) >= 5]

print(f"\n4. Answer Length:")
print(f"   Short answers (≤2 words): {len(short_answer_errors)}/{len(short_answer_total)} errors ({len(short_answer_errors)/len(short_answer_total)*100:.1f}% error rate)")
print(f"   Long answers (≥5 words): {len(long_answer_errors)}/{len(long_answer_total)} errors ({len(long_answer_errors)/len(long_answer_total)*100:.1f}% error rate)")

# 5. F1 score analysis
low_f1_errors = [e for e in errors if e.get('f1', 0) < 0.3]
medium_f1_errors = [e for e in errors if 0.3 <= e.get('f1', 0) < 0.7]
print(f"\n5. F1 Score Analysis (for errors):")
print(f"   Complete miss (F1 < 0.3): {len(low_f1_errors)} ({len(low_f1_errors)/len(errors)*100:.1f}%)")
print(f"   Partial match (0.3 ≤ F1 < 0.7): {len(medium_f1_errors)} ({len(medium_f1_errors)/len(errors)*100:.1f}%)")

# Save detailed error breakdown
error_summary = {
    "total_errors": len(errors),
    "empty_predictions": len(empty_predictions),
    "numerical_errors": len(numerical_errors),
    "negation_errors": len(negation_errors),
    "short_answer_errors": len(short_answer_errors),
    "long_answer_errors": len(long_answer_errors),
    "by_question_type": {
        qtype: {
            "total": total_by_type[qtype],
            "errors": len(error_by_type[qtype]),
            "error_rate": len(error_by_type[qtype]) / total_by_type[qtype]
        } for qtype in total_by_type
    }
}

with open("results/error_analysis_summary.json", "w") as f:
    json.dump(error_summary, f, indent=2)

print(f"\n✓ Error analysis saved to results/error_analysis_summary.json")

# Create visualization
if len(predictions) > 100:  # Only if we have full data
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Error rate by question type
    qtypes = list(total_by_type.keys())
    error_rates = [len(error_by_type[qt])/total_by_type[qt]*100 for qt in qtypes]
    
    axes[0, 0].barh(qtypes, error_rates, color='coral')
    axes[0, 0].set_xlabel("Error Rate (%)")
    axes[0, 0].set_title("Error Rate by Question Type", fontweight='bold')
    axes[0, 0].grid(axis='x', alpha=0.3)
    
    # 2. F1 score distribution
    f1_scores = [p.get('f1', 0) for p in predictions]
    axes[0, 1].hist(f1_scores, bins=50, edgecolor='black', color='skyblue')
    axes[0, 1].set_xlabel("F1 Score")
    axes[0, 1].set_ylabel("Frequency")
    axes[0, 1].set_title("F1 Score Distribution", fontweight='bold')
    axes[0, 1].axvline(np.mean(f1_scores), color='r', linestyle='--', 
                       label=f'Mean: {np.mean(f1_scores):.2f}')
    axes[0, 1].legend()
    
    # 3. Error categories
    categories = ['Empty\nPred', 'Numerical', 'Negation', 'Short\nAnswer', 'Long\nAnswer']
    counts = [
        len(empty_predictions),
        len(numerical_errors),
        len(negation_errors),
        len(short_answer_errors),
        len(long_answer_errors)
    ]
    
    axes[1, 0].bar(categories, counts, color='lightcoral', edgecolor='black')
    axes[1, 0].set_ylabel("Number of Errors")
    axes[1, 0].set_title("Error Categories", fontweight='bold')
    axes[1, 0].tick_params(axis='x', rotation=0)
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # 4. Correct vs incorrect by question type
    x = np.arange(len(qtypes))
    width = 0.35
    
    correct_counts = [len(correct_by_type[qt]) for qt in qtypes]
    error_counts = [len(error_by_type[qt]) for qt in qtypes]
    
    axes[1, 1].bar(x - width/2, correct_counts, width, label='Correct', color='lightgreen')
    axes[1, 1].bar(x + width/2, error_counts, width, label='Errors', color='lightcoral')
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].set_title("Correct vs Errors by Question Type", fontweight='bold')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(qtypes, rotation=45, ha='right')
    axes[1, 1].legend()
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("figures/error_analysis.png", dpi=300, bbox_inches='tight')
    print("✓ Visualization saved to figures/error_analysis.png")