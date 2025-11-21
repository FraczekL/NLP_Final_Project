import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForQuestionAnswering,
    TrainingArguments,
    Trainer,
    default_data_collator
)
from datasets import load_dataset
import numpy as np
import wandb
from collections import OrderedDict

# Initialize W&B
wandb.init(
    project="squad-artifacts-analysis",
    name="baseline-electra-small",
    config={
        "model": "google/electra-small-discriminator",
        "dataset": "squad",
        "epochs": 3,
        "batch_size": 16,
        "learning_rate": 3e-5
    }
)

# Load model and tokenizer
model_name = "google/electra-small-discriminator"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForQuestionAnswering.from_pretrained(model_name, use_safetensors=True)

# Load SQuAD dataset
print("Loading SQuAD dataset...")
dataset = load_dataset("squad")
# dataset['train'] = dataset['train'].select(range(1000))
# dataset['validation'] = dataset['validation'].select(range(500))
print(f"Train size: {len(dataset['train'])}")
print(f"Validation size: {len(dataset['validation'])}")

# Preprocessing function
def preprocess_function(examples):
    questions = [q.strip() for q in examples["question"]]
    inputs = tokenizer(
        questions,
        examples["context"],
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
    
    for i, offset in enumerate(offset_mapping):
        sample_idx = sample_map[i]
        answer = answers[sample_idx]
        start_char = answer["answer_start"][0]
        end_char = start_char + len(answer["text"][0])
        sequence_ids = inputs.sequence_ids(i)
        
        # Find start and end of context
        idx = 0
        while sequence_ids[idx] != 1:
            idx += 1
        context_start = idx
        while sequence_ids[idx] == 1:
            idx += 1
        context_end = idx - 1
        
        # Check if answer is in context
        if offset[context_start][0] > end_char or offset[context_end][1] < start_char:
            start_positions.append(0)
            end_positions.append(0)
        else:
            # Find start and end token positions
            idx = context_start
            while idx <= context_end and offset[idx][0] <= start_char:
                idx += 1
            start_positions.append(idx - 1)
            
            idx = context_end
            while idx >= context_start and offset[idx][1] >= end_char:
                idx -= 1
            end_positions.append(idx + 1)
    
    inputs["start_positions"] = start_positions
    inputs["end_positions"] = end_positions
    return inputs

# Tokenize datasets
print("Tokenizing datasets...")
tokenized_train = dataset["train"].map(
    preprocess_function,
    batched=True,
    remove_columns=dataset["train"].column_names,
    desc="Tokenizing train dataset"
)

tokenized_validation = dataset["validation"].map(
    preprocess_function,
    batched=True,
    remove_columns=dataset["validation"].column_names,
    desc="Tokenizing validation dataset"
)

# Training arguments
training_args = TrainingArguments(
    output_dir="./checkpoints/baseline",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=3e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    warmup_ratio=0.1,
    weight_decay=0.01,
    push_to_hub=False,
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
print("Starting training...")
trainer.train()

# Save model
trainer.save_model("./models/baseline-electra-small")
tokenizer.save_pretrained("./models/baseline-electra-small")

print("Training complete!")
wandb.finish()