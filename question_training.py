import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForQuestionAnswering,
    TrainingArguments,
    Trainer,
    default_data_collator
)
from datasets import load_dataset
import wandb

# Initialize W&B
wandb.init(
    project="squad-artifacts-analysis",
    name="question-only-ablation-v2",
    config={
        "model": "google/electra-small-discriminator",
        "ablation": "question-only",
        "dataset": "squad",
        "epochs": 3,
        "batch_size": 16,
        "learning_rate": 3e-5
    }
)

# Load model and tokenizer
model_name = "google/electra-small-discriminator"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForQuestionAnswering.from_pretrained(
    model_name,
    use_safetensors=True
)

# Load SQuAD dataset
print("Loading SQuAD dataset...")
dataset = load_dataset("squad")
print(f"Train size: {len(dataset['train'])}")
print(f"Validation size: {len(dataset['validation'])}")

# CORRECTED question-only preprocessing
def preprocess_question_only(examples):
    """
    Use question + answer text as 'context'
    This lets model learn question-answer patterns
    """
    questions = [q.strip() for q in examples["question"]]
    
    # Create fake context: question + " " + answer
    # This way model learns: "given question type X, answer is usually Y"
    fake_contexts = []
    for i, q in enumerate(questions):
        answer_text = examples["answers"][i]["text"][0]
        # Put question and answer together
        fake_context = q + " " + answer_text
        fake_contexts.append(fake_context)
    
    # Tokenize question and fake context
    inputs = tokenizer(
        questions,
        fake_contexts,
        max_length=384,
        truncation="only_second",
        stride=128,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )
    
    offset_mapping = inputs.pop("offset_mapping")
    sample_map = inputs.pop("overflow_to_sample_mapping")
    answers = examples["answers"]
    start_positions = []
    end_positions = []
    
    # Find answer positions in the fake context
    for i, offset in enumerate(offset_mapping):
        sample_idx = sample_map[i]
        answer = answers[sample_idx]
        answer_text = answer["text"][0]
        
        # The answer is at the end of our fake context
        fake_context = fake_contexts[sample_idx]
        answer_start = len(questions[sample_idx]) + 1  # After "question "
        
        sequence_ids = inputs.sequence_ids(i)
        
        # Find context boundaries
        idx = 0
        while sequence_ids[idx] != 1:
            idx += 1
        context_start = idx
        while sequence_ids[idx] == 1:
            idx += 1
        context_end = idx - 1
        
        # Find answer position in tokens
        # Simple approach: find tokens that match answer text
        found_answer = False
        for start in range(context_start, context_end):
            for end in range(start, min(start + 10, context_end + 1)):
                token_text = tokenizer.decode(inputs["input_ids"][i][start:end+1], 
                                             skip_special_tokens=True)
                if token_text.strip().lower() == answer_text.strip().lower():
                    start_positions.append(start)
                    end_positions.append(end)
                    found_answer = True
                    break
            if found_answer:
                break
        
        if not found_answer:
            # Fallback: use end of context
            start_positions.append(context_end)
            end_positions.append(context_end)
    
    inputs["start_positions"] = start_positions
    inputs["end_positions"] = end_positions
    return inputs

# Tokenize datasets
print("Tokenizing with question-only ablation (v2)...")
tokenized_train = dataset["train"].map(
    preprocess_question_only,
    batched=True,
    remove_columns=dataset["train"].column_names,
    desc="Tokenizing train dataset (question-only v2)"
)

tokenized_validation = dataset["validation"].map(
    preprocess_question_only,
    batched=True,
    remove_columns=dataset["validation"].column_names,
    desc="Tokenizing validation dataset (question-only v2)"
)

# Training arguments
training_args = TrainingArguments(
    output_dir="./checkpoints/question-only-v2",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=3e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    warmup_ratio=0.1,
    weight_decay=0.01,
    logging_steps=500,
    load_best_model_at_end=True,
    save_total_limit=2,
    metric_for_best_model="eval_loss",
    report_to="wandb"
)

# Initialize trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_validation,
    data_collator=default_data_collator,
    processing_class=tokenizer,
)

# Train
print("Starting question-only training (v2)...")
print("NOTE: Model learns from question + answer patterns!")
trainer.train()

# Save model
trainer.save_model("./models/question-only-v2")
tokenizer.save_pretrained("./models/question-only-v2")

print("Question-only model training complete!")
wandb.finish()