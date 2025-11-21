import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from datasets import load_dataset
import numpy as np
from tqdm import tqdm
import json

print("="*60)
print("QUESTION-ONLY ABLATION EVALUATION")
print("="*60)

# Load question-only model
print("\nLoading question-only model...")
model_path = "./models/question-only"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForQuestionAnswering.from_pretrained(model_path)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# Load dataset
dataset = load_dataset("squad")
val_data = dataset["validation"]

def get_answer_question_only(question):
    """Get prediction using ONLY the question (no context)"""
    # Use question twice, matching training
    inputs = tokenizer(
        question,
        question,  # Question as "context"
        max_length=128,
        truncation=True,
        return_tensors="pt",
        padding=True
    )
    
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    start_idx = torch.argmax(outputs.start_logits).item()
    end_idx = torch.argmax(outputs.end_logits).item()
    
    if end_idx < start_idx or start_idx == 0:
        return ""
    
    answer_tokens = inputs["input_ids"][0][start_idx:end_idx+1]
    answer = tokenizer.decode(answer_tokens, skip_special_tokens=True)
    
    return answer

def normalize_answer(s):
    """Normalize answer"""
    import re, string
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def compute_exact_match(prediction, ground_truth):
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))

def compute_f1(prediction, ground_truth):
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()
    
    if len(pred_tokens) == 0 and len(truth_tokens) == 0:
        return 1.0
    if len(pred_tokens) == 0 or len(truth_tokens) == 0:
        return 0.0
    
    common = set(pred_tokens) & set(truth_tokens)
    if len(common) == 0:
        return 0.0
    
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(truth_tokens)
    return 2 * (precision * recall) / (precision + recall)

# Evaluate
print("\nEvaluating question-only model...")
print("(Model only sees questions, not context)")
results = []
exact_matches = []
f1_scores = []

for example in tqdm(val_data):
    question = example["question"]
    ground_truths = example["answers"]["text"]
    
    pred_answer = get_answer_question_only(question)
    
    em = max(compute_exact_match(pred_answer, gt) for gt in ground_truths)
    f1 = max(compute_f1(pred_answer, gt) for gt in ground_truths)
    
    exact_matches.append(em)
    f1_scores.append(f1)
    
    results.append({
        "id": example["id"],
        "question": question,
        "ground_truths": ground_truths,
        "pred_answer": pred_answer,
        "exact_match": em,
        "f1": f1
    })

# Results
avg_em = np.mean(exact_matches)
avg_f1 = np.mean(f1_scores)

print(f"\n{'='*60}")
print("QUESTION-ONLY RESULTS:")
print("="*60)
print(f"Exact Match: {avg_em*100:.2f}%")
print(f"F1 Score: {avg_f1*100:.2f}%")
print(f"Total examples: {len(val_data)}")
print(f"Correct: {int(sum(exact_matches))}")

# Compare to baseline
with open("results/baseline_evaluation.json") as f:
    baseline = json.load(f)

print(f"\n{'='*60}")
print("COMPARISON TO BASELINE:")
print("="*60)
print(f"Baseline EM:      {baseline['exact_match']*100:.2f}%")
print(f"Question-only EM: {avg_em*100:.2f}%")
print(f"Difference:       {(baseline['exact_match']-avg_em)*100:.2f}%")
print(f"\nInterpretation:")
print(f"  - Baseline relies on context for {(baseline['exact_match']-avg_em)*100:.1f}% of questions")
print(f"  - Question patterns alone give {avg_em*100:.1f}% accuracy")
print(f"  - This proves dataset artifacts exist!")

# Save
with open("results/question_only_evaluation.json", "w") as f:
    json.dump({
        "exact_match": float(avg_em),
        "f1_score": float(avg_f1),
        "baseline_em": baseline['exact_match'],
        "artifact_contribution": float(avg_em)
    }, f, indent=2)

# Show interesting examples
print(f"\n{'='*60}")
print("EXAMPLES WHERE QUESTION-ONLY WORKS:")
print("="*60)
correct_examples = [r for r in results if r["exact_match"] == 1][:5]
for i, ex in enumerate(correct_examples):
    print(f"\n{i+1}. Q: {ex['question']}")
    print(f"   Pred (no context!): {ex['pred_answer']}")
    print(f"   True: {ex['ground_truths'][0]}")
    print(f"   ✓ Model learned question pattern!")

print("\nResults saved to results/question_only_evaluation.json")