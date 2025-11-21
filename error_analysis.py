import json
from collections import defaultdict

# Load predictions
with open("results/baseline_predictions.json") as f:
    predictions = json.load(f)

# Separate correct and incorrect
correct = [p for p in predictions if p["exact_match"] == 1]
errors = [p for p in predictions if p["exact_match"] == 0]

print(f"Total: {len(predictions)}")
print(f"Correct: {len(correct)} ({len(correct)/len(predictions)*100:.1f}%)")
print(f"Errors: {len(errors)} ({len(errors)/len(predictions)*100:.1f}%)")

# Analyze question types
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

# Error breakdown by question type
error_by_type = defaultdict(list)
total_by_type = defaultdict(int)

for pred in predictions:
    qtype = get_question_type(pred["question"])
    total_by_type[qtype] += 1
    if pred["exact_match"] == 0:
        error_by_type[qtype].append(pred)

print("\nError rates by question type:")
for qtype in sorted(total_by_type.keys()):
    error_count = len(error_by_type[qtype])
    total = total_by_type[qtype]
    rate = error_count / total * 100
    print(f"{qtype:8s}: {error_count:4d}/{total:4d} ({rate:5.1f}% error rate)")

# Find interesting error patterns
print("\n" + "="*50)
print("INTERESTING ERROR EXAMPLES:")
print("="*50)

# Errors where prediction is empty
empty_predictions = [e for e in errors if not e["pred_answer"].strip()]
print(f"\n1. Empty predictions: {len(empty_predictions)}")
if empty_predictions:
    ex = empty_predictions[0]
    print(f"   Q: {ex['question']}")
    print(f"   True: {ex['ground_truths'][0]}")
    print(f"   Pred: [empty]")

# Errors with numerical answers
numerical_errors = [e for e in errors if any(c.isdigit() for c in e['ground_truths'][0])]
print(f"\n2. Numerical answer errors: {len(numerical_errors)}")
if numerical_errors:
    ex = numerical_errors[0]
    print(f"   Q: {ex['question']}")
    print(f"   True: {ex['ground_truths'][0]}")
    print(f"   Pred: {ex['pred_answer']}")

# Errors with negation in question
negation_keywords = ["not", "n't", "never", "no", "none"]
negation_errors = [e for e in errors 
                   if any(neg in e['question'].lower() for neg in negation_keywords)]
print(f"\n3. Questions with negation errors: {len(negation_errors)}")
if negation_errors:
    ex = negation_errors[0]
    print(f"   Q: {ex['question']}")
    print(f"   True: {ex['ground_truths'][0]}")
    print(f"   Pred: {ex['pred_answer']}")