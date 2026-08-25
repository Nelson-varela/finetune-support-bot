"""
Step 3: download the base model (Qwen2.5-3B-Instruct) in 4-bit and test
how it responds WITHOUT fine-tuning, to get a "before" baseline.

Note: the test questions are in Spanish because TiendaNova is a
Spanish-speaking business (see the dataset in 02_build_dataset.py).
"""

from unsloth import FastLanguageModel

MODEL_NAME = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
MAX_SEQ_LENGTH = 2048

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)

preguntas_de_prueba = [
    "Quiero devolver un producto que compre hace 10 dias, ¿que hago?",
    "¿Hacen envios a otros paises?",
    "Mi pedido llego roto, ¿me pueden devolver el dinero?",
]

for pregunta in preguntas_de_prueba:
    mensajes = [{"role": "user", "content": pregunta}]
    inputs = tokenizer.apply_chat_template(
        mensajes,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    output = model.generate(input_ids=inputs, max_new_tokens=150, use_cache=True)
    respuesta = tokenizer.decode(output[0][inputs.shape[1]:], skip_special_tokens=True)

    print("=" * 60)
    print(f"QUESTION: {pregunta}")
    print(f"RESPONSE (base model, no fine-tuning):\n{respuesta}")

print("=" * 60)
