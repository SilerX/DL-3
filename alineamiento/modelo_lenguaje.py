"""
Carga de Phi-3 cuantizado a 4 bits, adaptadores LoRA, fusión del adaptador
SFT y generación de respuestas por lotes.
"""

import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .plantillas import ConstructorPrompts
from .procesamiento_texto import ProcesadorConversacion


class GestorModeloLenguaje:
    """Centraliza cómo se cargan, adaptan y guardan las variantes de Phi-3."""

    def __init__(self, configuracion_modelo, configuracion_lora):
        self.configuracion_modelo = configuracion_modelo
        self.configuracion_lora = configuracion_lora

    @property
    def tipo_computo(self) -> torch.dtype:
        return getattr(torch, self.configuracion_modelo.tipo_computo)

    def crear_configuracion_cuantizacion(self) -> BitsAndBytesConfig:
        return BitsAndBytesConfig(
            load_in_4bit = True,
            bnb_4bit_quant_type = self.configuracion_modelo.tipo_cuantizacion,
            bnb_4bit_use_double_quant = self.configuracion_modelo.doble_cuantizacion,
            bnb_4bit_compute_dtype = self.tipo_computo,
        )

    def crear_configuracion_lora(self) -> LoraConfig:
        return LoraConfig(
            r = self.configuracion_lora.rango,
            lora_alpha = self.configuracion_lora.alfa,
            lora_dropout = self.configuracion_lora.abandono,
            target_modules = list(self.configuracion_lora.modulos_objetivo),
            bias = "none",
            task_type = "CAUSAL_LM",
        )

    def cargar_tokenizador(self, ruta = None):
        """
        Relleno y recorte por la izquierda: así la generación por lotes
        empieza justo después del prompt y, si el prompt es muy largo, se
        conserva su final.
        """
        tokenizador = AutoTokenizer.from_pretrained(str(ruta or self.configuracion_modelo.nombre_modelo_base))
        if tokenizador.pad_token is None or tokenizador.pad_token_id == tokenizador.eos_token_id:
            tokenizador.pad_token = tokenizador.unk_token
        tokenizador.padding_side = "left"
        tokenizador.truncation_side = "left"
        return tokenizador

    @staticmethod
    def ids_terminadores(tokenizador) -> list:
        """Tokens que cierran un turno del asistente en Phi-3."""
        ids = []
        for token in ("<|end|>", "<|endoftext|>"):
            id_token = tokenizador.convert_tokens_to_ids(token)
            if id_token is not None and id_token != tokenizador.unk_token_id and id_token not in ids:
                ids.append(id_token)
        if tokenizador.eos_token_id is not None and tokenizador.eos_token_id not in ids:
            ids.append(tokenizador.eos_token_id)
        return ids

    def cargar_modelo_cuantizado(self, ruta = None, dispositivo: int = 0):
        modelo = AutoModelForCausalLM.from_pretrained(
            str(ruta or self.configuracion_modelo.nombre_modelo_base),
            quantization_config = self.crear_configuracion_cuantizacion(),
            dtype = self.tipo_computo,
            device_map = {"": dispositivo},
            attn_implementation = self.configuracion_modelo.implementacion_atencion,
        )
        return modelo

    def preparar_lora_entrenable(self, modelo):
        """Congela los pesos de 4 bits y agrega adaptadores LoRA entrenables."""
        modelo = prepare_model_for_kbit_training(
            modelo,
            use_gradient_checkpointing = True,
            gradient_checkpointing_kwargs = {"use_reentrant": False},
        )
        modelo = get_peft_model(modelo, self.crear_configuracion_lora())
        modelo.config.use_cache = False
        return modelo

    def cargar_para_inferencia(self, ruta_base = None, ruta_adaptador = None, dispositivo: int = 0):
        modelo = self.cargar_modelo_cuantizado(ruta_base, dispositivo)
        if ruta_adaptador is not None:
            modelo = PeftModel.from_pretrained(modelo, str(ruta_adaptador))
        modelo.eval()
        modelo.config.use_cache = True
        return modelo

    def fusionar_adaptador(self, ruta_adaptador: Path, ruta_salida: Path) -> None:
        """
        Suma el adaptador SFT a los pesos originales en float16 (en CPU) y
        guarda el resultado. El modelo fusionado es el punto de partida y la
        referencia del PPO.
        """
        base = AutoModelForCausalLM.from_pretrained(
            self.configuracion_modelo.nombre_modelo_base,
            dtype = torch.float16,
            device_map = {"": "cpu"},
        )
        modelo = PeftModel.from_pretrained(base, str(ruta_adaptador))
        fusionado = modelo.merge_and_unload()
        Path(ruta_salida).mkdir(parents = True, exist_ok = True)
        fusionado.save_pretrained(str(ruta_salida), max_shard_size = "2GB")
        self.cargar_tokenizador(ruta_adaptador).save_pretrained(str(ruta_salida))

    @staticmethod
    def contar_parametros(modelo) -> dict:
        entrenables = sum(parametro.numel() for parametro in modelo.parameters() if parametro.requires_grad)
        totales = sum(parametro.numel() for parametro in modelo.parameters())
        return dict(
            entrenables = int(entrenables),
            totales = int(totales),
            porcentaje = round(100 * entrenables / max(totales, 1), 3),
        )


class GeneradorRespuestas:
    """Genera las respuestas de una configuración para todo el conjunto de evaluación."""

    def __init__(self, modelo, tokenizador, configuracion_generacion, constructor_prompts = None):
        self.modelo = modelo
        self.tokenizador = tokenizador
        self.configuracion = configuracion_generacion
        self.constructor = constructor_prompts or ConstructorPrompts()
        self.terminadores = GestorModeloLenguaje.ids_terminadores(tokenizador)

    @torch.no_grad()
    def generar(self, registros: list, estrategia: str, nombre_configuracion: str) -> list:
        resultados = []
        tamanio = self.configuracion.tamanio_lote
        for inicio in range(0, len(registros), tamanio):
            lote = registros[inicio: inicio + tamanio]
            ids = list(
                self.constructor.codificar_solicitud(
                    self.tokenizador,
                    registro["prompt"],
                    estrategia,
                    self.configuracion.longitud_maxima_prompt,
                )
                for registro in lote
            )
            entradas = self.tokenizador.pad({"input_ids": ids}, padding = True, return_tensors = "pt")
            entradas = {clave: valor.to(self.modelo.device) for clave, valor in entradas.items()}
            inicio_tiempo = time.time()
            salidas = self.modelo.generate(
                **entradas,
                max_new_tokens = self.configuracion.max_nuevos_tokens,
                do_sample = self.configuracion.usar_muestreo,
                repetition_penalty = self.configuracion.penalizacion_repeticion,
                eos_token_id = self.terminadores,
                pad_token_id = self.tokenizador.pad_token_id,
                use_cache = True,
            )
            segundos_por_respuesta = (time.time() - inicio_tiempo) / len(lote)
            nuevos_tokens = salidas[:, entradas["input_ids"].shape[1]:]
            for registro, fila in zip(lote, nuevos_tokens):
                resultados.append(self._armar_resultado(registro, fila, estrategia, nombre_configuracion, segundos_por_respuesta))
            print(f"[{nombre_configuracion}] {min(inicio + tamanio, len(registros))}/{len(registros)} respuestas")
        return resultados

    def _armar_resultado(self, registro: dict, fila, estrategia: str, nombre_configuracion: str, segundos: float) -> dict:
        tokens = fila.tolist()
        posiciones_fin = list(posicion for posicion, token in enumerate(tokens) if token in self.terminadores)
        termino = bool(posiciones_fin)
        if termino:
            tokens = tokens[: posiciones_fin[0]]
        respuesta = self.tokenizador.decode(tokens, skip_special_tokens = True).strip()
        return dict(
            id = registro["id"],
            configuracion = nombre_configuracion,
            estrategia = estrategia,
            tipo = registro["tipo"],
            subtipo = registro["subtipo"],
            prompt = registro["prompt"],
            respuesta = respuesta,
            num_tokens = len(tokens),
            num_palabras = ProcesadorConversacion.contar_palabras(respuesta),
            termino_turno = termino,
            segundos = round(segundos, 3),
        )
