"""
Paso 3: descarga el modelo base (Qwen2.5-3B-Instruct) en 4-bit y prueba
como responde SIN fine-tuning, para tener un punto de comparacion "antes".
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
    print(f"PREGUNTA: {pregunta}")
    print(f"RESPUESTA (modelo base, sin fine-tuning):\n{respuesta}")

print("=" * 60)
