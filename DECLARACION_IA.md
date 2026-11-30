# Declaración de uso de herramientas generativas (BORRADOR)

Herramienta: Claude (Anthropic), modelo Claude Opus 5.5.

> Borrador para que el grupo lo revise y complete. Debe reflejar lo que realmente pasó al momento de entregar: actualizar esta lista si cambia lo que hizo la herramienta o lo que modificó el grupo.

## Para qué se usó

- Programación del código en `alineamiento/`, `main.py` y el notebook: carga de datos, plantillas de prompts, entrenamiento SFT con QLoRA, entrenamiento del modelo de recompensa, implementación del PPO con PyTorch y peft (GAE, objetivo recortado, pérdida de valor y KL adaptativa), evaluación automática, revisión manual a ciegas y generación de tablas y gráficos sin interpretación.
- Pruebas de los componentes que no requieren GPU (`pruebas/`).
- Redacción del README técnico.
- Antes de programar, la herramienta presentó opciones de diseño y el grupo eligió entre ellas: plataforma (Kaggle), modelo base (Phi-3-mini-4k-instruct), modelo de recompensa propio entrenado en hh-rlhf, formato del proyecto, conjunto de evaluación (hh-rlhf + Alpaca + casos límite, 100 + 100), criterio de seguridad y rechazo (reglas + revisión manual), PPO con herramientas existentes (luego, por incompatibilidad de TRL con el entorno de Kaggle, la matemática del PPO se programó en `entrenador_ppo.py`), configuración LoRA, tamaño de los subconjuntos y tipo de ejemplos few-shot.
- La herramienta propuso los valores restantes: tasas de aprendizaje, épocas, tamaños de lote, coeficientes de PPO, umbrales, clasificadores de toxicidad y NLI, y el texto de los ejemplos few-shot y de los casos límite. [REVISAR: el grupo debe confirmarlos o cambiarlos en `configuracion.py` y `plantillas.py`.]

## Para qué no se usó

[COMPLETAR según las reglas del curso; por ejemplo: análisis e interpretación de los resultados, conclusiones, revisión manual de las respuestas.]

## Modificaciones del grupo a la implementación

[COMPLETAR: qué archivos y qué partes modificó el grupo.]
