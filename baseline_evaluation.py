import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from datasets import load_dataset
import numpy as np
from tqdm import tqdm
import json
from collections import defaultdict

print("Loading model and tokenizer...")
model_path = "./models/baseline-electra-small"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForQuestionAnswering.from_pretrained(model_path)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

print("Loading SQuAD validation set...")
dataset = load_dataset("squad")
val_data = dataset["validation"]

def get_answer_with_stride(context, question):
    """
    Get model prediction with proper stride handling
    (matches training preprocessing)
    """
    # Tokenize with stride like in training
    inputs = tokenizer(
        question,
        context,
        max_length=384,
        truncation="only_second",
        stride=128,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
        return_tensors="pt"
    )
    
    offset_mapping = inputs.pop("offset_mapping")
    sample_mapping = inputs.pop("overflow_to_sample_mapping")
    
    # Move to device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Get predictions for all chunks
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Find best answer across all chunks
    best_answer = ""
    best_score = -float('inf')
    
    for i in range(len(outputs.start_logits)):
        start_logits = outputs.start_logits[i]
        end_logits = outputs.end_logits[i]
        offsets = offset_mapping[i]
        
        # Get top prediction for this chunk
        start_idx = torch.argmax(start_logits).item()
        end_idx = torch.argmax(end_logits).item()
        
        # Calculate score
        start_score = start_logits[start_idx].item()
        end_score = end_logits[end_idx].item()
        score = start_score + end_score
        
        # Check if this is better than current best
        if score > best_score and end_idx >= start_idx:
            # Extract answer text
            if offsets[start_idx] is not None and offsets[end_idx] is not None:
                start_char = offsets[start_idx][0]
                end_char = offsets[end_idx][1]
                
                # Make sure we're in the context (not question)
                if start_char > 0 and end_char > 0:
                    answer = context[start_char:end_char]
                    if answer.strip():  # Non-empty answer
                        best_answer = answer
                        best_score = score
    
    return best_answer

def normalize_answer(s):
    """Normalize answer for comparison"""
    import re
    import string
    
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
    """Compute exact match with normalization"""
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))

def compute_f1(prediction, ground_truth):
    """Compute F1 score with normalization"""
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()
    
    if len(pred_tokens) == 0 and len(truth_tokens) == 0:
        return 1.0
    if len(pred_tokens) == 0 or len(truth_tokens) == 0:
        return 0.0
    
    common_tokens = set(pred_tokens) & set(truth_tokens)
    
    if len(common_tokens) == 0:
        return 0.0
    
    precision = len(common_tokens) / len(pred_tokens)
    recall = len(common_tokens) / len(truth_tokens)
    f1 = 2 * (precision * recall) / (precision + recall)
    
    return f1

# Evaluate
print("Evaluating on validation set...")
results = []
exact_matches = []
f1_scores = []

for example in tqdm(val_data):
    context = example["context"]
    question = example["question"]
    
    # SQuAD has multiple ground truth answers
    ground_truths = example["answers"]["text"]
    
    # Get prediction
    pred_answer = get_answer_with_stride(context, question)
    
    # Compute metrics against all ground truths, take max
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

# Compute final metrics
avg_em = np.mean(exact_matches)
avg_f1 = np.mean(f1_scores)

print(f"\n{'='*50}")
print("BASELINE EVALUATION RESULTS:")
print("="*50)
print(f"Exact Match: {avg_em*100:.2f}%")
print(f"F1 Score: {avg_f1*100:.2f}%")
print(f"Total examples: {len(val_data)}")
print(f"Correct: {int(sum(exact_matches))}")
print(f"Incorrect: {len(val_data) - int(sum(exact_matches))}")

# Save results
import os
os.makedirs("results", exist_ok=True)

with open("results/baseline_evaluation.json", "w") as f:
    json.dump({
        "exact_match": float(avg_em),
        "f1_score": float(avg_f1),
        "total_examples": len(val_data),
        "correct": int(sum(exact_matches)),
        "errors": len(val_data) - int(sum(exact_matches))
    }, f, indent=2)

with open("results/baseline_predictions.json", "w") as f:
    json.dump(results, f, indent=2)

# Print some examples
print(f"\n{'='*50}")
print("EXAMPLE PREDICTIONS:")
print("="*50)

for i, result in enumerate(results[:5]):
    print(f"\n{i+1}. Question: {result['question']}")
    print(f"   Ground truth: {result['ground_truths'][0]}")
    print(f"   Prediction: {result['pred_answer']}")
    print(f"   Correct: {'✓' if result['exact_match'] else '✗'}")

print(f"\nResults saved to results/")