"""
Paso 5: fine-tuning con LoRA/QLoRA sobre Qwen2.5-3B-Instruct usando el
dataset de soporte de TiendaNova generado en 02_build_dataset.py.

Guarda el adapter LoRA entrenado en adapter/.
"""

# Unsloth debe importarse antes que trl/transformers/peft para que sus
# optimizaciones y parches se apliquen correctamente.
from unsloth import FastLanguageModel

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

MODEL_NAME = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
MAX_SEQ_LENGTH = 2048
OUTPUT_DIR = "outputs"
ADAPTER_DIR = "adapter"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
)

# LoRA: solo entrenamos matrices pequeñas nuevas, no el modelo completo.
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

dataset = load_dataset(
    "json",
    data_files={
        "train": "data/train.jsonl",
        "validation": "data/val.jsonl",
    },
)

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=8,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    warmup_steps=5,
    lr_scheduler_type="linear",
    logging_steps=5,
    eval_strategy="epoch",
    save_strategy="no",
    optim="adamw_8bit",
    bf16=True,
    fp16=False,
    seed=3407,
    max_length=MAX_SEQ_LENGTH,
    packing=False,
    report_to="none",
    eos_token=tokenizer.eos_token,
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    processing_class=tokenizer,
)

trainer.train()

model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)
print(f"\nAdapter LoRA guardado en {ADAPTER_DIR}/")
