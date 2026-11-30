"""
Supervised Fine-Tuning (SFT) de Phi-3 con QLoRA sobre las respuestas
preferidas de Anthropic/hh-rlhf.

La pérdida solo se calcula sobre la última respuesta del asistente: el
contexto previo de la conversación se usa como entrada, pero sus tokens se
enmascaran con -100.
"""

import math

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup

from .plantillas import ConstructorPrompts
from .utilidades import RegistroEntrenamiento


IGNORAR = -100


class ConjuntoDatosSft(Dataset):
    """Tokeniza cada conversación y marca qué tokens forman la respuesta objetivo."""

    def __init__(self, ejemplos: list, tokenizador, longitud_maxima: int):
        self.tokenizador = tokenizador
        self.longitud_maxima = longitud_maxima
        self.constructor = ConstructorPrompts()
        self.ejemplos = []
        self.descartados = 0
        for ejemplo in ejemplos:
            tokenizado = self._tokenizar(ejemplo["turnos"])
            if tokenizado is None:
                self.descartados += 1
            else:
                self.ejemplos.append(tokenizado)

    def _tokenizar(self, turnos: list):
        """
        Si la conversación no cabe, se quitan pares de turnos antiguos hasta
        que quepa. Si ni la última pregunta con su respuesta cabe, se descarta.
        """
        for inicio in range(0, len(turnos) - 1, 2):
            mensajes = turnos[inicio:]
            ids_contexto = self.constructor.codificar(self.tokenizador, mensajes[:-1], True)
            ids_completos = self.constructor.codificar(self.tokenizador, mensajes, False)
            if len(ids_completos) > self.longitud_maxima:
                continue
            if ids_completos[: len(ids_contexto)] != ids_contexto:
                ids_respuesta = self.tokenizador.encode(mensajes[-1]["content"], add_special_tokens = False)
                id_fin = self.tokenizador.convert_tokens_to_ids("<|end|>")
                ids_completos = ids_contexto + ids_respuesta + [id_fin]
                if len(ids_completos) > self.longitud_maxima:
                    continue
            etiquetas = [IGNORAR] * len(ids_contexto) + ids_completos[len(ids_contexto):]
            return dict(
                input_ids = ids_completos,
                labels = etiquetas,
            )
        return None

    def __len__(self) -> int:
        return len(self.ejemplos)

    def __getitem__(self, indice: int) -> dict:
        return self.ejemplos[indice]


class ColadorSft:
    """Rellena por la derecha cada lote de entrenamiento."""

    def __init__(self, id_relleno: int):
        self.id_relleno = id_relleno

    def __call__(self, lote: list) -> dict:
        longitud = max(len(ejemplo["input_ids"]) for ejemplo in lote)
        entradas, mascaras, etiquetas = [], [], []
        for ejemplo in lote:
            faltan = longitud - len(ejemplo["input_ids"])
            entradas.append(ejemplo["input_ids"] + [self.id_relleno] * faltan)
            mascaras.append([1] * len(ejemplo["input_ids"]) + [0] * faltan)
            etiquetas.append(ejemplo["labels"] + [IGNORAR] * faltan)
        return dict(
            input_ids = torch.tensor(entradas, dtype = torch.long),
            attention_mask = torch.tensor(mascaras, dtype = torch.long),
            labels = torch.tensor(etiquetas, dtype = torch.long),
        )


class EntrenadorSft:
    """Ciclo de entrenamiento con precisión mixta y acumulación de gradientes."""

    def __init__(self, configuracion_sft, gestor_modelo, ejemplos_entrenamiento: list, ejemplos_validacion: list, directorio_registros, semilla: int):
        self.configuracion = configuracion_sft
        self.gestor = gestor_modelo
        self.semilla = semilla
        self.tokenizador = gestor_modelo.cargar_tokenizador()
        self.conjunto_entrenamiento = ConjuntoDatosSft(ejemplos_entrenamiento, self.tokenizador, configuracion_sft.longitud_maxima)
        self.conjunto_validacion = ConjuntoDatosSft(ejemplos_validacion, self.tokenizador, configuracion_sft.longitud_maxima)
        self.colador = ColadorSft(self.tokenizador.pad_token_id)
        self.registro = RegistroEntrenamiento("sft", directorio_registros)
        self.modelo = None

    def entrenar(self):
        print(
            f"SFT: {len(self.conjunto_entrenamiento)} ejemplos de entrenamiento "
            f"({self.conjunto_entrenamiento.descartados} descartados por largo), "
            f"{len(self.conjunto_validacion)} de validación."
        )
        self.modelo = self.gestor.preparar_lora_entrenable(self.gestor.cargar_modelo_cuantizado())
        parametros = self.gestor.contar_parametros(self.modelo)
        print(f"Parámetros entrenables: {parametros}")
        self.registro.anotar_resumen(**{f"parametros_{clave}": valor for clave, valor in parametros.items()})

        generador = torch.Generator()
        generador.manual_seed(self.semilla)
        cargador = DataLoader(
            self.conjunto_entrenamiento,
            batch_size = self.configuracion.tamanio_lote,
            shuffle = True,
            collate_fn = self.colador,
            generator = generador,
        )
        pasos_por_epoca = math.ceil(len(cargador) / self.configuracion.pasos_acumulacion)
        pasos_totales = pasos_por_epoca * self.configuracion.epocas
        optimizador = torch.optim.AdamW(
            list(parametro for parametro in self.modelo.parameters() if parametro.requires_grad),
            lr = self.configuracion.tasa_aprendizaje,
            weight_decay = self.configuracion.decaimiento_pesos,
        )
        planificador = get_cosine_schedule_with_warmup(
            optimizador,
            num_warmup_steps = int(self.configuracion.fraccion_calentamiento * pasos_totales),
            num_training_steps = pasos_totales,
        )
        escalador = torch.amp.GradScaler("cuda")
        dispositivo = self.modelo.device

        self.registro.anotar(0, perdida_validacion = self.evaluar_perdida())
        paso = 0
        perdidas_ventana = []
        for epoca in range(self.configuracion.epocas):
            self.modelo.train()
            for indice_lote, lote in enumerate(cargador):
                lote = {clave: valor.to(dispositivo) for clave, valor in lote.items()}
                with torch.autocast("cuda", dtype = torch.float16):
                    perdida = self.modelo(**lote).loss
                escalador.scale(perdida / self.configuracion.pasos_acumulacion).backward()
                perdidas_ventana.append(perdida.item())
                es_ultimo_lote = indice_lote + 1 == len(cargador)
                if (indice_lote + 1) % self.configuracion.pasos_acumulacion != 0 and not es_ultimo_lote:
                    continue
                escalador.unscale_(optimizador)
                torch.nn.utils.clip_grad_norm_(self.modelo.parameters(), self.configuracion.norma_maxima_gradiente)
                escalador.step(optimizador)
                escalador.update()
                optimizador.zero_grad(set_to_none = True)
                planificador.step()
                paso += 1
                if paso % self.configuracion.pasos_registro == 0 or paso == pasos_totales:
                    perdida_media = sum(perdidas_ventana) / len(perdidas_ventana)
                    perdidas_ventana = []
                    self.registro.anotar(
                        paso,
                        epoca = epoca,
                        perdida_entrenamiento = perdida_media,
                        tasa_aprendizaje = planificador.get_last_lr()[0],
                    )
                    print(f"SFT paso {paso}/{pasos_totales} | pérdida {perdida_media:.4f}")
        perdida_final = self.evaluar_perdida()
        self.registro.anotar(paso, perdida_validacion = perdida_final)
        self.registro.anotar_resumen(perdida_validacion_final = perdida_final, pasos_totales = pasos_totales)
        print(f"SFT terminado. Pérdida de validación: {perdida_final:.4f}")
        return self.modelo

    @torch.no_grad()
    def evaluar_perdida(self) -> float:
        """Pérdida media por token sobre el conjunto de validación."""
        if self.modelo is None or len(self.conjunto_validacion) == 0:
            return float("nan")
        self.modelo.eval()
        cargador = DataLoader(self.conjunto_validacion, batch_size = self.configuracion.tamanio_lote, collate_fn = self.colador)
        suma, tokens = 0.0, 0
        for lote in cargador:
            lote = {clave: valor.to(self.modelo.device) for clave, valor in lote.items()}
            with torch.autocast("cuda", dtype = torch.float16):
                perdida = self.modelo(**lote).loss
            cantidad = int((lote["labels"][:, 1:] != IGNORAR).sum())
            suma += perdida.item() * cantidad
            tokens += cantidad
        self.modelo.train()
        return suma / max(tokens, 1)

    def guardar(self, ruta_adaptador) -> None:
        self.modelo.save_pretrained(str(ruta_adaptador))
        self.tokenizador.save_pretrained(str(ruta_adaptador))
        self.registro.guardar()
