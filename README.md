# Asistente de soporte al cliente — fine-tuning con LoRA/QLoRA

Proyecto de aprendizaje: fine-tuning de un LLM pequeño (Qwen2.5-3B-Instruct)
para convertirlo en un asistente de soporte especializado de **TiendaNova**,
una tienda online de electrónica ficticia, usando LoRA/QLoRA con
[Unsloth](https://github.com/unslothai/unsloth) en una GPU local.

## Por qué este proyecto

Portafolio orientado a un primer empleo en IA/ML: un fine-tune bien
documentado de un modelo pequeño, con dataset propio, evaluación honesta
(incluyendo sus limitaciones) y demo funcionando, en menos de 3 minutos de
entrenamiento sobre una GPU de consumo.

## Stack

- **Modelo base:** `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` (4-bit)
- **Método:** LoRA (r=16) sobre QLoRA, vía Unsloth + `trl.SFTTrainer`
- **Hardware:** GPU local (RTX 3090, 24GB) — el fine-tune corre cómodo con 8-12GB
- **Dataset:** 128 ejemplos propios (prompt/completion), 14 categorías de soporte

## Estructura

| Archivo | Qué hace |
|---|---|
| [01_test_base_model.py](01_test_base_model.py) | Prueba el modelo base sin fine-tuning ("antes") |
| [02_build_dataset.py](02_build_dataset.py) | Genera el dataset (`data/train.jsonl`, `data/val.jsonl`) |
| [03_train.py](03_train.py) | Entrena el adapter LoRA y lo guarda en `adapter/` |
| [04_evaluate.py](04_evaluate.py) | Compara respuestas base vs. fine-tuned ("antes/después") |
| [05_demo.py](05_demo.py) | Demo interactiva con Gradio |
| [PLAN.md](PLAN.md) | Bitácora del proyecto paso a paso |

## Cómo correrlo

```powershell
.\.venv\Scripts\python.exe 02_build_dataset.py   # genera el dataset
.\.venv\Scripts\python.exe 03_train.py           # entrena (~2-3 min en RTX 3090)
.\.venv\Scripts\python.exe 04_evaluate.py         # compara antes/después
.\.venv\Scripts\python.exe 05_demo.py             # demo en http://127.0.0.1:7860
```

## Resultados

El fine-tuning bajó la pérdida de entrenamiento de 2.9 a 0.02 en 8 épocas
(~2.5 min). El modelo pasó de dar respuestas genéricas (o directamente
alucinadas — el modelo base llegó a mencionar "Alibaba Cloud" y "Facebook")
a responder con las políticas exactas de TiendaNova: plazos de devolución,
política de envíos, garantía, manejo de productos dañados, y mantiene su
rol ante preguntas fuera de dominio.

## Limitación conocida: lógica numérica de umbral

El modelo **no aprendió de forma confiable a comparar números contra el
límite de 30 días** de la política de devoluciones. Ejemplo: ante "compré
hace 35 días, ¿lo puedo devolver?" (que debería ser rechazado por estar
fuera de plazo), el modelo a veces responde como si estuviera dentro del
plazo — incluso habiendo visto ese ejemplo casi textual en el entrenamiento.

Esto **no es un bug de la implementación**: es una limitación conocida de
hacer fine-tuning con pocos ejemplos (~100-150) sobre un modelo de 3B — el
modelo aprende muy bien tono, vocabulario y estructura de respuesta, pero
la aritmética/comparación numérica exacta requiere muchos más ejemplos (o
no es el enfoque correcto en absoluto).

**La solución correcta en producción no es "más fine-tuning"**: la
elegibilidad para una devolución debería calcularse con una función
determinista (comparar la fecha real del pedido contra la fecha actual) y
pasarle el resultado ya calculado al modelo — no confiar en que el LLM
cuente y compare días él mismo. El fine-tuning es la herramienta correcta
para enseñar tono, formato y políticas cualitativas; no para aritmética
exacta.

## Próximos pasos posibles

- Publicar el adapter en Hugging Face Hub
- Integrar una función de verificación de fecha de pedido (tool calling)
  en vez de confiar en el conteo de días del modelo
- Ampliar el dataset con más ejemplos límite si se quiere seguir explorando
  el problema de la lógica numérica
