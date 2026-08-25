"""
Paso 6: compara las respuestas del modelo ANTES (base) vs DESPUES
(fine-tuned con el adapter LoRA) sobre las mismas preguntas, mas un par
de preguntas nuevas para ver si generaliza (no estaban tal cual en el
dataset de entrenamiento).
"""

from unsloth import FastLanguageModel

MAX_SEQ_LENGTH = 2048

preguntas = [
    # Las mismas 3 de 01_test_base_model.py, para comparar antes/despues
    "Quiero devolver un producto que compre hace 10 dias, ¿que hago?",
    "¿Hacen envios a otros paises?",
    "Mi pedido llego roto, ¿me pueden devolver el dinero?",
    # Nuevas, con otra redaccion, para probar generalizacion
    "Llevo 40 dias con el producto y no funciona bien, ¿lo puedo devolver?",
    "¿Sabes contar chistes?",
]


def cargar_y_probar(model_name, etiqueta):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)

    respuestas = []
    for pregunta in preguntas:
        mensajes = [{"role": "user", "content": pregunta}]
        inputs = tokenizer.apply_chat_template(
            mensajes,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)

        output = model.generate(input_ids=inputs, max_new_tokens=150, use_cache=True)
        respuesta = tokenizer.decode(output[0][inputs.shape[1]:], skip_special_tokens=True)
        respuestas.append(respuesta)

    # Liberar memoria antes de cargar el otro modelo
    del model
    import torch
    torch.cuda.empty_cache()

    return respuestas


respuestas_base = cargar_y_probar("unsloth/Qwen2.5-3B-Instruct-bnb-4bit", "BASE")
respuestas_finetuned = cargar_y_probar("adapter", "FINE-TUNED")

for pregunta, r_base, r_ft in zip(preguntas, respuestas_base, respuestas_finetuned):
    print("=" * 70)
    print(f"PREGUNTA: {pregunta}")
    print(f"\n--- ANTES (base) ---\n{r_base}")
    print(f"\n--- DESPUES (fine-tuned TiendaNova) ---\n{r_ft}")

print("=" * 70)
