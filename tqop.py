import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from datasets import load_dataset
import numpy as np
from tqdm import tqdm

print("Testing if question-only model learned anything...")

# Load model
model_path = "./models/question-only-v2"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForQuestionAnswering.from_pretrained(model_path)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

dataset = load_dataset("squad")
val_data = dataset["validation"].select(range(100))  # Just 100 for quick test

def test_with_answer_included(question, answer):
    """Test with question + answer (like training)"""
    fake_context = question + " " + answer
    inputs = tokenizer(question, fake_context, max_length=128, truncation=True,
                      return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    start_idx = torch.argmax(outputs.start_logits).item()
    end_idx = torch.argmax(outputs.end_logits).item()
    
    if end_idx >= start_idx and start_idx > 0:
        answer_tokens = inputs["input_ids"][0][start_idx:end_idx+1]
        pred = tokenizer.decode(answer_tokens, skip_special_tokens=True)
        return pred
    return ""

def test_without_answer(question):
    """Test with just question (current eval method)"""
    inputs = tokenizer(question, question, max_length=128, truncation=True,
                      return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    start_idx = torch.argmax(outputs.start_logits).item()
    end_idx = torch.argmax(outputs.end_logits).item()
    
    if end_idx >= start_idx and start_idx > 0:
        answer_tokens = inputs["input_ids"][0][start_idx:end_idx+1]
        pred = tokenizer.decode(answer_tokens, skip_special_tokens=True)
        return pred
    return ""

print("\nTest 1: WITH answer in input (matching training)")
correct_with_answer = 0
for ex in tqdm(val_data):
    question = ex["question"]
    true_answer = ex["answers"]["text"][0]
    pred = test_with_answer_included(question, true_answer)
    if pred.strip().lower() == true_answer.strip().lower():
        correct_with_answer += 1

print(f"Accuracy with answer included: {correct_with_answer}/100 ({correct_with_answer}%)")

print("\nTest 2: WITHOUT answer in input (current eval)")
correct_without_answer = 0
for ex in tqdm(val_data):
    question = ex["question"]
    true_answer = ex["answers"]["text"][0]
    pred = test_without_answer(question)
    if pred.strip().lower() == true_answer.strip().lower():
        correct_without_answer += 1

print(f"Accuracy without answer: {correct_without_answer}/100 ({correct_without_answer}%)")

print(f"\n{'='*60}")
print("DIAGNOSIS:")
print("="*60)
if correct_with_answer > 80:
    print("✓ Model CAN extract answers when they're present")
    print("✗ Model CANNOT predict answers from question patterns alone")
    print("→ This means: Your training worked, but the task is impossible")
    print("→ Real finding: SQuAD has strong context dependency")
elif correct_with_answer < 20:
    print("✗ Model didn't learn to extract answers even when present")
    print("→ Training issue - model didn't learn properly")
else:
    print("~ Model learned partially but not well")
    print("→ Training might need adjustment")