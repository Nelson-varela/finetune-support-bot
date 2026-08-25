"""
Step 7: interactive Gradio demo to chat with the fine-tuned TiendaNova
support assistant (LoRA adapter in adapter/).

Run with: .venv\\Scripts\\python.exe 05_demo.py
Then open the local URL it prints in your browser (usually
http://127.0.0.1:7860).

Note: the UI text below is in Spanish on purpose, since this is a demo
of a Spanish-speaking customer support bot.
"""

import gradio as gr
from unsloth import FastLanguageModel

MAX_SEQ_LENGTH = 2048

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="adapter",
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)


def responder(mensaje, historial):
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": mensaje}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    output = model.generate(input_ids=inputs, max_new_tokens=200, use_cache=True)
    respuesta = tokenizer.decode(output[0][inputs.shape[1]:], skip_special_tokens=True)
    return respuesta


demo = gr.ChatInterface(
    fn=responder,
    title="Asistente de soporte - TiendaNova",
    description=(
        "Bot de soporte al cliente afinado con LoRA/QLoRA sobre "
        "Qwen2.5-3B-Instruct. Pregunta sobre devoluciones, envios, "
        "garantia, pagos, etc. (Nota: entrenado solo para conversaciones "
        "de un turno, no recuerda mensajes anteriores)."
    ),
    examples=[
        "Quiero devolver un producto que compre hace 5 dias",
        "¿Hacen envios a otros paises?",
        "Mi pedido llego dañado",
        "¿Cuanto dura la garantia?",
    ],
)

if __name__ == "__main__":
    demo.launch()
