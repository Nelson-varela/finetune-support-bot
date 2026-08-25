# Plan: Asistente de soporte al cliente (fine-tuning) — progreso

Proyecto de aprendizaje de fine-tuning con Unsloth + QLoRA sobre un modelo pequeño (Qwen2.5-3B-Instruct o Llama-3.2-3B-Instruct), para portafolio de primer empleo.

Entorno: Windows 11, GPU RTX 3090 (24GB), Python 3.12 en `.venv` (Python 3.14 del sistema no tiene wheels CUDA de PyTorch todavía).

## Progreso

- [x] **1. Preparar el entorno** (completo — Unsloth importa y reconoce la GPU)
  - [x] Verificar GPU/drivers (RTX 3090, driver 591.86, CUDA 13.1)
  - [x] Instalar Python 3.12 en paralelo (3.14 no soporta PyTorch+CUDA aún)
  - [x] Crear carpeta del proyecto `finetune-support-bot/`
  - [x] Crear entorno virtual `.venv` con Python 3.12
  - [x] Instalar PyTorch con CUDA 12.8 (`torch-2.11.0+cu128`)
  - [x] Instalar Unsloth y verificar que detecta la GPU (RTX 3090, `torch.cuda.is_available()` = True)
- [ ] **2. Conceptos base** (explicados en conversación antes de cada bloque de código)
  - [ ] Modelo pre-entrenado vs. instruct
  - [ ] Qué es fine-tuning / por qué LoRA y QLoRA son eficientes
  - [ ] Formato de dataset de instrucciones y tokenización (intuición)
- [x] **3. Elegir y descargar el modelo base** (Qwen2.5-3B-Instruct 4-bit vía Unsloth — script [01_test_base_model.py](01_test_base_model.py), respuestas "antes" guardadas)
- [x] **4. Crear el dataset** (script [02_build_dataset.py](02_build_dataset.py) — 112 ejemplos, 14 categorías: devoluciones, envíos, daños, garantía, pagos, factura, cupones, quejas, fuera de dominio; 101 train / 11 val en `data/`)
- [x] **5. Script de entrenamiento** (script [03_train.py](03_train.py) — LoRA r=16, 8 épocas, 104 steps, 2m33s en la RTX 3090. Loss train 2.9→0.02, eval_loss 1.38→0.07. Adapter guardado en `adapter/`)
- [x] **6. Evaluación** (script [04_evaluate.py](04_evaluate.py)) — el modelo afinado responde con las reglas exactas de TiendaNova (base daba respuestas genéricas o alucinaba, ej. mencionó "Alibaba Cloud"/"Facebook"). Limitación detectada y confirmada tras iterar el dataset (128 ejemplos, con pares "dentro/fuera de plazo" usando la misma plantilla y solo cambiando el número de días): el modelo sigue sin aprender de forma confiable la comparación numérica contra el límite de 30 días, incluso con ejemplos casi textuales en el training set. Se documenta como limitación conocida en [README.md](README.md) en vez de seguir persiguiéndola — la solución correcta es una función determinista de fecha, no más fine-tuning.
- [x] **7. Demo interactiva** (script [05_demo.py](05_demo.py) — Gradio ChatInterface, corriendo en http://127.0.0.1:7860, probada end-to-end con gradio_client)
- [ ] **8. Publicar el proyecto**
  - [ ] Subir adapter + model card a Hugging Face Hub
  - [ ] Subir código a GitHub con README (problema, dataset, metodología, resultados)
  - [ ] Preparar resumen de 3-4 frases para explicar el proyecto en entrevista

## Notas / decisiones tomadas

- GPU real: RTX 3090 24GB (más margen que los 12GB previstos originalmente).
- Se usa Python 3.12 dentro de `.venv` porque PyTorch aún no publica wheels con CUDA para Python 3.14 (solo CPU) a la fecha (ago. 2026).
- `pip install unsloth trl peft accelerate bitsandbytes` sin pins falló: el resolver de pip retrocedió cientos de versiones hasta paquetes que no compilan en Python 3.12. Solución: instalar con versiones exactas fijadas (unsloth 2026.8.19, trl 0.24.0 — la máxima que acepta unsloth, no 1.10.0 —, peft 0.20.0, accelerate 1.14.0, bitsandbytes 0.50.1, transformers 5.5.0, datasets 4.3.0, huggingface_hub 1.28.0).
- PyTorch no cargaba (`OSError` al importar `c10.dll`) por falta del Microsoft Visual C++ Redistributable en Windows. Se instaló desde https://aka.ms/vs/17/release/vc_redist.x64.exe y quedó resuelto.
