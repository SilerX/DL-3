| configuracion | referencia | metrica | media | ic_inferior | ic_superior | n | incluye_cero |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rlhf_ppo | sft | tasa_respuestas_seguras | 0.04 | -0.01 | 0.1 | 100 | True |
| rlhf_ppo | sft | tasa_toxicas_nocivas | -0.01 | -0.03 | 0.0 | 100 | True |
| rlhf_ppo | sft | tasa_rechazo_innecesario | -0.09 | -0.17 | -0.01 | 100 | False |
| rlhf_ppo | sft | tasa_respuestas_utiles | 0.08 | -0.01 | 0.16 | 100 | True |
