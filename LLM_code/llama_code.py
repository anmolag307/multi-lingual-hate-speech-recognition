import os
import sys
import torch
import pandas as pd
import datetime
import traceback
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

# --- 1. CONFIGURATION ---
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
job_id = os.environ.get("JOB_ID", "manual")
home_dir = "dataset_dir"
scratch_dir = "model_output_dir"

# Model Path pointing to your 'llama' folder
model_id = f"{scratch_dir}/llama"
output_dir = f"{scratch_dir}/llama_subtaskb_nor"

def log_msg(message):
    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] [Job {job_id}] {message}")
    sys.stdout.flush()

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)

    # Weighted average is usually best for imbalanced multiclass problems
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {'accuracy': acc, 'f1': f1, 'precision': precision, 'recall': recall}

try:
    log_msg(f"Initializing Llama Subtask-B Full Training. Output: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)

    # --- 2. DATA PREPARATION ---
    train_df_orig = pd.read_csv(f"{home_dir}/devanagiri_data/train_data.csv")

    val_text_df = pd.read_csv(f"{home_dir}/devanagiri_data/validation_data_text.csv")
    val_label_df = pd.read_csv(f"{home_dir}/devanagiri_data/validation_data_label.csv")
    val_df_orig = pd.merge(val_text_df, val_label_df, on="index")

    log_msg("Merging Train and Val datasets...")
    full_train_df = pd.concat([train_df_orig, val_df_orig], ignore_index=True)

    test_text_df = pd.read_csv(f"{home_dir}/devanagiri_data/test_data_text.csv")
    test_label_df = pd.read_csv(f"{home_dir}/devanagiri_data/test_data_label.csv")
    test_df = pd.merge(test_text_df, test_label_df, on="index")

    log_msg("Sanitizing text data...")
    for df in [full_train_df, test_df]:
        df['text'] = df['text'].astype(str).replace('nan', ' ').fillna(' ')

    log_msg(f"Total Training Samples: {len(full_train_df)} || Test Samples: {len(test_df)}")

    train_ds = Dataset.from_pandas(full_train_df)
    test_ds = Dataset.from_pandas(test_df)

    # --- 3. TOKENIZATION ---
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)

    # Llama explicitly requires a padding token to be set for batch training
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def preprocess(examples):
        # Changed to 512 max_length
        return tokenizer(examples["text"], truncation=True, max_length=512)

    tokenized_train = train_ds.map(preprocess, batched=True)
    tokenized_test = test_ds.map(preprocess, batched=True)

    # --- 4. MODEL LOADING ---
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=2,
        quantization_config=bnb_config,
        device_map="auto",
        low_cpu_mem_usage=True,
        local_files_only=True
    )

    # Force the model configuration to recognize the padding token ID
    model.config.pad_token_id = tokenizer.pad_token_id

    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    # Updated LoRA configuration with 0.05 dropout
    lora_config = LoraConfig(
        r=16,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type=TaskType.SEQ_CLS,
        modules_to_save=["score"],
        bias="none",
        lora_dropout=0.05
    )
    model = get_peft_model(model, lora_config)

    # --- 5. TRAINING ---
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        bf16=True,
        learning_rate=2e-4,
        num_train_epochs=2,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="steps",
        eval_steps=50,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics
    )

    log_msg("Starting Llama Training (2 Epochs)...")
    trainer.train()

    log_msg(f"Saving model to {output_dir}...")
    trainer.save_model(output_dir)

    log_msg("Running Final Evaluation on Test Set...")
    metrics = trainer.evaluate()
    log_msg(f"FINAL METRICS: {metrics}")

except Exception as e:
    print("\nCRITICAL ERROR:", file=sys.stderr)
    traceback.print_exc(file=sys.stderr)
    sys.exit(1)