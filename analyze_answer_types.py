from datasets import load_dataset
from collections import Counter, defaultdict
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set_style("whitegrid")

print("Loading SQuAD dataset...")
dataset = load_dataset("squad")
train_data = dataset["train"]

def get_question_type(question):
    q = question.lower().strip()
    if q.startswith("when"): return "When"
    elif q.startswith("where"): return "Where"  
    elif q.startswith("who"): return "Who"
    elif q.startswith("what"): return "What"
    elif q.startswith("why"): return "Why"
    elif q.startswith("which"): return "Which"
    elif q.startswith("how many") or q.startswith("how much"): return "How Many"
    elif q.startswith("how"): return "How"
    else: return "Other"

def get_answer_type(answer):
    answer = answer.strip()
    
    # Check for numbers/dates
    if any(c.isdigit() for c in answer):
        years = [str(y) for y in range(1000, 2100)]
        if any(year in answer for year in years):
            return "Year/Date"
        return "Numerical"
    
    # Check length
    word_count = len(answer.split())
    if word_count == 1:
        return "Single Word"
    elif word_count == 2:
        return "Two Words"
    elif word_count <= 4:
        return "Short (3-4 words)"
    else:
        return "Long (5+ words)"

# Analyze patterns
print("\nAnalyzing question-answer patterns...")
patterns = []

for ex in train_data:
    q_type = get_question_type(ex["question"])
    a_type = get_answer_type(ex["answers"]["text"][0])
    patterns.append((q_type, a_type))

# Group by question type
by_qtype = defaultdict(list)
for q_type, a_type in patterns:
    by_qtype[q_type].append(a_type)

print(f"\n{'='*70}")
print("QUESTION TYPE → ANSWER TYPE CORRELATIONS")
print("="*70)

results = {}
for q_type in sorted(by_qtype.keys()):
    answer_dist = Counter(by_qtype[q_type])
    total = len(by_qtype[q_type])
    results[q_type] = {}
    
    print(f"\n{q_type} ({total} questions):")
    for a_type, count in answer_dist.most_common(5):
        percentage = count / total * 100
        results[q_type][a_type] = percentage
        print(f"  → {a_type:<20} {count:<10} {percentage:>5.1f}%")

# Calculate predictability
print(f"\n{'='*70}")
print("PREDICTABILITY ANALYSIS")
print("="*70)
print("If we always guess the most common answer type for each question:")
print()

total_correct = 0
for q_type, answer_list in by_qtype.items():
    answer_dist = Counter(answer_list)
    most_common = answer_dist.most_common(1)[0]
    correct = most_common[1]
    total = len(answer_list)
    accuracy = correct / total * 100
    total_correct += correct
    print(f"{q_type:<15}: {accuracy:>5.1f}% accuracy (always guess '{most_common[0]}')")

overall_predictability = total_correct / len(train_data) * 100
print(f"\nOverall predictability: {overall_predictability:.1f}%")
print(f"\n→ This means {overall_predictability:.1f}% of answers follow")
print(f"  the most common pattern for their question type!")

# Save results
with open("results/answer_type_analysis.json", "w") as f:
    json.dump({
        "correlations": {k: dict(v) for k, v in results.items()},
        "overall_predictability": overall_predictability
    }, f, indent=2)

print(f"\n✓ Analysis saved to results/answer_type_analysis.json")