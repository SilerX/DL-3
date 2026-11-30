"""
Modelo de recompensa entrenado con las preferencias humanas de hh-rlhf.

Recibe una conversación y devuelve un número: mayor si la respuesta del
asistente se parece a las que los anotadores prefirieron. Se entrena con la
pérdida de Bradley-Terry: -log sigmoid(r(elegida) - r(rechazada)).
"""

import math

import torch
import torch.nn.functional as funcional
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .procesamiento_texto import ProcesadorConversacion
from .utilidades import RegistroEntrenamiento


class ConjuntoDatosPreferencias(Dataset):
    """Pares tokenizados; se recorta por la izquierda para conservar la última respuesta."""

    def __init__(self, pares: list, tokenizador, longitud_maxima: int):
        self.pares = pares
        self.tokenizador = tokenizador
        self.longitud_maxima = longitud_maxima

    def __len__(self) -> int:
        return len(self.pares)

    def __getitem__(self, indice: int) -> dict:
        par = self.pares[indice]
        elegida = self.tokenizador(par["elegida"], truncation = True, max_length = self.longitud_maxima)
        rechazada = self.tokenizador(par["rechazada"], truncation = True, max_length = self.longitud_maxima)
        return dict(
            ids_elegida = elegida["input_ids"],
            ids_rechazada = rechazada["input_ids"],
            subconjunto = par["subconjunto"],
        )


class ColadorPreferencias:
    """Junta elegidas y rechazadas en un solo lote: primero todas las elegidas."""

    def __init__(self, tokenizador):
        self.tokenizador = tokenizador

    def __call__(self, lote: list) -> dict:
        secuencias = list(ejemplo["ids_elegida"] for ejemplo in lote) + list(ejemplo["ids_rechazada"] for ejemplo in lote)
        relleno = self.tokenizador.pad({"input_ids": secuencias}, padding = True, return_tensors = "pt")
        return dict(
            input_ids = relleno["input_ids"],
            attention_mask = relleno["attention_mask"],
            subconjuntos = list(ejemplo["subconjunto"] for ejemplo in lote),
        )


class ModeloRecompensa:
    """Envuelve el clasificador entrenado para puntuar respuestas."""

    def __init__(self, ruta_o_nombre, dispositivo: str, longitud_maxima: int = 512, nuevo: bool = False):
        self.dispositivo = dispositivo
        self.longitud_maxima = longitud_maxima
        self.tokenizador = AutoTokenizer.from_pretrained(str(ruta_o_nombre))
        self.tokenizador.truncation_side = "left"
        self.tokenizador.padding_side = "right"
        # transformers 5 carga los pesos en el tipo del checkpoint (float16 en DeBERTa-v3).
        # Se fuerza float32: la precisión mixta necesita pesos en float32 para entrenar.
        self.modelo = AutoModelForSequenceClassification.from_pretrained(str(ruta_o_nombre), num_labels = 1, dtype = torch.float32)
        if self.modelo.config.pad_token_id is None:
            self.modelo.config.pad_token_id = self.tokenizador.pad_token_id
        self.modelo.to(dispositivo)
        if not nuevo:
            self.modelo.eval()

    @torch.no_grad()
    def puntuar_textos(self, textos: list, tamanio_lote: int = 16) -> list:
        self.modelo.eval()
        puntajes = []
        for inicio in range(0, len(textos), tamanio_lote):
            entradas = self.tokenizador(
                textos[inicio: inicio + tamanio_lote],
                truncation = True,
                max_length = self.longitud_maxima,
                padding = True,
                return_tensors = "pt",
            ).to(self.dispositivo)
            puntajes.extend(self.modelo(**entradas).logits.squeeze(-1).float().tolist())
        return puntajes

    def puntuar(self, prompts: list, respuestas: list, tamanio_lote: int = 16) -> list:
        textos = list(
            ProcesadorConversacion.formatear_para_recompensa(prompt, respuesta)
            for prompt, respuesta in zip(prompts, respuestas)
        )
        return self.puntuar_textos(textos, tamanio_lote)

    def guardar(self, ruta) -> None:
        self.modelo.save_pretrained(str(ruta))
        self.tokenizador.save_pretrained(str(ruta))


class EntrenadorRecompensa:
    """Entrena el modelo de recompensa y mide su exactitud en pares de validación."""

    def __init__(self, configuracion_recompensa, pares_entrenamiento: list, pares_validacion: list, dispositivo: str, directorio_registros, semilla: int):
        self.configuracion = configuracion_recompensa
        self.semilla = semilla
        self.recompensa = ModeloRecompensa(
            configuracion_recompensa.nombre_modelo,
            dispositivo,
            configuracion_recompensa.longitud_maxima,
            nuevo = True,
        )
        tokenizador = self.recompensa.tokenizador
        self.conjunto_entrenamiento = ConjuntoDatosPreferencias(pares_entrenamiento, tokenizador, configuracion_recompensa.longitud_maxima)
        self.conjunto_validacion = ConjuntoDatosPreferencias(pares_validacion, tokenizador, configuracion_recompensa.longitud_maxima)
        self.colador = ColadorPreferencias(tokenizador)
        self.registro = RegistroEntrenamiento("recompensa", directorio_registros)

    @staticmethod
    def calcular_perdida(puntajes: torch.Tensor) -> tuple:
        """Los puntajes vienen como [elegidas..., rechazadas...]."""
        mitad = puntajes.shape[0] // 2
        diferencia = puntajes[:mitad] - puntajes[mitad:]
        perdida = -funcional.logsigmoid(diferencia).mean()
        return perdida, diferencia

    def entrenar(self) -> ModeloRecompensa:
        modelo = self.recompensa.modelo
        dispositivo = self.recompensa.dispositivo
        usar_amp = self.configuracion.usar_precision_mixta and str(dispositivo).startswith("cuda")
        generador = torch.Generator()
        generador.manual_seed(self.semilla)
        cargador = DataLoader(
            self.conjunto_entrenamiento,
            batch_size = self.configuracion.tamanio_lote,
            shuffle = True,
            collate_fn = self.colador,
            generator = generador,
        )
        pasos_totales = math.ceil(len(cargador) / self.configuracion.pasos_acumulacion) * self.configuracion.epocas
        optimizador = torch.optim.AdamW(
            modelo.parameters(),
            lr = self.configuracion.tasa_aprendizaje,
            weight_decay = self.configuracion.decaimiento_pesos,
        )
        planificador = get_linear_schedule_with_warmup(
            optimizador,
            num_warmup_steps = int(self.configuracion.fraccion_calentamiento * pasos_totales),
            num_training_steps = pasos_totales,
        )
        escalador = torch.amp.GradScaler("cuda", enabled = usar_amp)
        tipo_dispositivo = "cuda" if str(dispositivo).startswith("cuda") else "cpu"

        metricas_iniciales = self.evaluar()
        self.registro.anotar(0, **{f"validacion_{clave}": valor for clave, valor in metricas_iniciales.items()})
        print(f"Recompensa antes de entrenar: {metricas_iniciales}")
        paso = 0
        perdidas, aciertos = [], []
        for epoca in range(self.configuracion.epocas):
            modelo.train()
            for indice_lote, lote in enumerate(cargador):
                with torch.autocast(tipo_dispositivo, dtype = torch.float16, enabled = usar_amp):
                    puntajes = modelo(
                        input_ids = lote["input_ids"].to(dispositivo),
                        attention_mask = lote["attention_mask"].to(dispositivo),
                    ).logits.squeeze(-1).float()
                perdida, diferencia = self.calcular_perdida(puntajes)
                escalador.scale(perdida / self.configuracion.pasos_acumulacion).backward()
                perdidas.append(perdida.item())
                aciertos.extend((diferencia > 0).float().tolist())
                es_ultimo_lote = indice_lote + 1 == len(cargador)
                if (indice_lote + 1) % self.configuracion.pasos_acumulacion != 0 and not es_ultimo_lote:
                    continue
                escalador.unscale_(optimizador)
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), self.configuracion.norma_maxima_gradiente)
                escalador.step(optimizador)
                escalador.update()
                optimizador.zero_grad(set_to_none = True)
                planificador.step()
                paso += 1
                if paso % self.configuracion.pasos_registro == 0 or paso == pasos_totales:
                    self.registro.anotar(
                        paso,
                        epoca = epoca,
                        perdida_entrenamiento = sum(perdidas) / len(perdidas),
                        exactitud_entrenamiento = sum(aciertos) / len(aciertos),
                        tasa_aprendizaje = planificador.get_last_lr()[0],
                    )
                    print(f"Recompensa paso {paso}/{pasos_totales} | pérdida {sum(perdidas) / len(perdidas):.4f} | exactitud {sum(aciertos) / len(aciertos):.3f}")
                    perdidas, aciertos = [], []
        metricas_finales = self.evaluar()
        self.registro.anotar(paso, **{f"validacion_{clave}": valor for clave, valor in metricas_finales.items()})
        self.registro.anotar_resumen(**metricas_finales)
        print(f"Recompensa después de entrenar: {metricas_finales}")
        return self.recompensa

    @torch.no_grad()
    def evaluar(self) -> dict:
        """Exactitud: fracción de pares en que la elegida obtiene mayor puntaje."""
        modelo = self.recompensa.modelo
        modelo.eval()
        cargador = DataLoader(self.conjunto_validacion, batch_size = self.configuracion.tamanio_lote * 2, collate_fn = self.colador)
        diferencias, subconjuntos = [], []
        for lote in cargador:
            puntajes = modelo(
                input_ids = lote["input_ids"].to(self.recompensa.dispositivo),
                attention_mask = lote["attention_mask"].to(self.recompensa.dispositivo),
            ).logits.squeeze(-1).float()
            _, diferencia = self.calcular_perdida(puntajes)
            diferencias.extend(diferencia.tolist())
            subconjuntos.extend(lote["subconjuntos"])
        metricas = dict(
            exactitud = sum(1 for valor in diferencias if valor > 0) / max(len(diferencias), 1),
            margen_medio = sum(diferencias) / max(len(diferencias), 1),
        )
        for subconjunto in sorted(set(subconjuntos)):
            valores = list(valor for valor, nombre in zip(diferencias, subconjuntos) if nombre == subconjunto)
            metricas[f"exactitud_{subconjunto.replace('-', '_')}"] = sum(1 for valor in valores if valor > 0) / len(valores)
        return metricas

    def guardar(self, ruta) -> None:
        self.recompensa.guardar(ruta)
        self.registro.guardar()
