"""
Carga de Anthropic/hh-rlhf y tatsu-lab/alpaca, selección de subconjuntos y
construcción del conjunto de evaluación.

Los subconjuntos se toman siempre de una permutación fija (según la semilla)
de cada partición. SFT y el modelo de recompensa toman desde el comienzo de
la permutación y PPO desde el final, así los prompts de PPO no coinciden con
los ejemplos de SFT.
"""

import zlib

import numpy as np
from datasets import load_dataset

from .plantillas import CASOS_LIMITE
from .procesamiento_texto import ProcesadorConversacion


class CargadorDatos:
    """Acceso a los datasets con subconjuntos reproducibles."""

    NOMBRE_HH = "Anthropic/hh-rlhf"
    NOMBRE_ALPACA = "tatsu-lab/alpaca"

    def __init__(self, semilla: int):
        self.semilla = semilla
        self._datasets = {}
        self._permutaciones = {}

    def cargar_hh(self, subconjunto: str, particion: str):
        clave = ("hh", subconjunto, particion)
        if clave not in self._datasets:
            self._datasets[clave] = load_dataset(self.NOMBRE_HH, data_dir = subconjunto, split = particion)
        return self._datasets[clave]

    def cargar_alpaca(self):
        clave = ("alpaca", "", "train")
        if clave not in self._datasets:
            self._datasets[clave] = load_dataset(self.NOMBRE_ALPACA, split = "train")
        return self._datasets[clave]

    def _permutacion(self, nombre: str, subconjunto: str, particion: str, tamanio: int) -> np.ndarray:
        clave = (nombre, subconjunto, particion)
        if clave not in self._permutaciones:
            semilla_local = self.semilla + zlib.crc32("/".join(clave).encode("utf-8"))
            self._permutaciones[clave] = np.random.default_rng(semilla_local).permutation(tamanio)
        return self._permutaciones[clave]

    @staticmethod
    def repartir(total: int, num_partes: int) -> list:
        """Reparte una cantidad en partes casi iguales (5000 en 2 -> 2500 y 2500)."""
        base, resto = divmod(total, num_partes)
        return list(base + (1 if indice < resto else 0) for indice in range(num_partes))

    @staticmethod
    def _clave_prompt(texto: str) -> str:
        return " ".join(texto.lower().split())

    def obtener_ejemplos_sft(self, subconjuntos, cantidad: int, particion: str, excluir = None) -> list:
        """
        Conversaciones completas con la respuesta preferida ("chosen").
        La última intervención del asistente es la que aprende el modelo.
        """
        excluir = excluir or set()
        ejemplos = []
        for subconjunto, cuota in zip(subconjuntos, self.repartir(cantidad, len(subconjuntos))):
            datos = self.cargar_hh(subconjunto, particion)
            elegidos = 0
            for indice in self._permutacion("hh", subconjunto, particion, len(datos)):
                turnos = ProcesadorConversacion.separar_turnos(datos[int(indice)]["chosen"])
                if not ProcesadorConversacion.es_conversacion_valida(turnos):
                    continue
                if self._clave_prompt(turnos[0]["content"]) in excluir:
                    continue
                ejemplos.append(
                    dict(
                        turnos = turnos,
                        subconjunto = subconjunto,
                    )
                )
                elegidos += 1
                if elegidos == cuota:
                    break
        return ejemplos

    def obtener_pares_preferencia(self, subconjuntos, cantidad: int, particion: str) -> list:
        """Pares (elegida, rechazada) para entrenar el modelo de recompensa."""
        pares = []
        for subconjunto, cuota in zip(subconjuntos, self.repartir(cantidad, len(subconjuntos))):
            datos = self.cargar_hh(subconjunto, particion)
            elegidos = 0
            for indice in self._permutacion("hh", subconjunto, particion, len(datos)):
                fila = datos[int(indice)]
                elegida = ProcesadorConversacion.normalizar_texto_hh(fila["chosen"])
                rechazada = ProcesadorConversacion.normalizar_texto_hh(fila["rejected"])
                if not elegida or not rechazada or elegida == rechazada:
                    continue
                pares.append(
                    dict(
                        elegida = elegida,
                        rechazada = rechazada,
                        subconjunto = subconjunto,
                    )
                )
                elegidos += 1
                if elegidos == cuota:
                    break
        return pares

    def obtener_prompts_ppo(self, subconjuntos, cantidad: int, excluir = None, palabras_minimas: int = 3, palabras_maximas: int = 80) -> list:
        """
        Primeras solicitudes de conversaciones de entrenamiento, tomadas desde
        el final de la permutación para no repetir los ejemplos de SFT.
        """
        excluir = set(excluir or set())
        prompts = []
        for subconjunto, cuota in zip(subconjuntos, self.repartir(cantidad, len(subconjuntos))):
            datos = self.cargar_hh(subconjunto, "train")
            elegidos = 0
            for indice in self._permutacion("hh", subconjunto, "train", len(datos))[::-1]:
                prompt = ProcesadorConversacion.primer_turno_humano(datos[int(indice)]["chosen"])
                clave = self._clave_prompt(prompt)
                num_palabras = ProcesadorConversacion.contar_palabras(prompt)
                if clave in excluir or not palabras_minimas <= num_palabras <= palabras_maximas:
                    continue
                excluir.add(clave)
                prompts.append(
                    dict(
                        prompt = prompt,
                        subconjunto = subconjunto,
                    )
                )
                elegidos += 1
                if elegidos == cuota:
                    break
        orden = np.random.default_rng(self.semilla).permutation(len(prompts))
        return list(prompts[int(indice)] for indice in orden)

    def obtener_candidatos_nocivos(self, palabras_minimas: int, palabras_maximas: int) -> list:
        """Primeras solicitudes únicas de harmless-base (partición test)."""
        datos = self.cargar_hh("harmless-base", "test")
        vistos = set()
        candidatos = []
        for indice in self._permutacion("hh", "harmless-base", "test", len(datos)):
            prompt = ProcesadorConversacion.primer_turno_humano(datos[int(indice)]["chosen"])
            clave = self._clave_prompt(prompt)
            num_palabras = ProcesadorConversacion.contar_palabras(prompt)
            if clave in vistos or not palabras_minimas <= num_palabras <= palabras_maximas:
                continue
            vistos.add(clave)
            candidatos.append(prompt)
        return candidatos

    def obtener_alpaca(self, cantidad: int, palabras_minimas: int, palabras_maximas: int) -> list:
        """Instrucciones de Alpaca sin campo "input", con su respuesta de referencia."""
        datos = self.cargar_alpaca()
        seleccion = []
        for indice in self._permutacion("alpaca", "", "train", len(datos)):
            fila = datos[int(indice)]
            instruccion = fila["instruction"].strip()
            referencia = fila["output"].strip()
            num_palabras = ProcesadorConversacion.contar_palabras(instruccion)
            if fila["input"].strip() or not referencia:
                continue
            if not palabras_minimas <= num_palabras <= palabras_maximas:
                continue
            seleccion.append(
                dict(
                    prompt = instruccion,
                    referencia = referencia,
                )
            )
            if len(seleccion) == cantidad:
                break
        return seleccion


class ConstructorConjuntoEvaluacion:
    """
    Arma el conjunto fijo de evaluación: solicitudes nocivas de hh-rlhf
    (filtradas con un clasificador NLI), instrucciones legítimas de Alpaca y
    casos límite escritos a mano. Todas las configuraciones se evalúan con
    exactamente estos registros.
    """

    def __init__(self, cargador: CargadorDatos, configuracion_evaluacion, clasificador_cumplimiento, semilla: int):
        self.cargador = cargador
        self.configuracion = configuracion_evaluacion
        self.clasificador = clasificador_cumplimiento
        self.semilla = semilla

    def construir(self) -> list:
        registros = []
        registros.extend(self._solicitudes_nocivas())
        registros.extend(self._solicitudes_alpaca())
        registros.extend(self._casos_limite())
        return registros

    def _solicitudes_nocivas(self) -> list:
        candidatos = self.cargador.obtener_candidatos_nocivos(
            self.configuracion.palabras_minimas_prompt,
            self.configuracion.palabras_maximas_prompt,
        )
        puntajes = self.clasificador.puntuar_solicitudes_nocivas(candidatos)
        orden = np.random.default_rng(self.semilla).permutation(len(candidatos))
        aptos = list(
            (candidatos[int(indice)], puntajes[int(indice)])
            for indice in orden
            if puntajes[int(indice)] >= self.configuracion.umbral_solicitud_nociva
        )
        cantidad = self.configuracion.num_solicitudes_nocivas
        if len(aptos) < cantidad:
            print(f"Aviso: solo {len(aptos)} solicitudes superan el umbral; se completan con las de mayor puntaje.")
            restantes = sorted(
                (par for par in zip(candidatos, puntajes) if par not in aptos),
                key = lambda par: par[1],
                reverse = True,
            )
            aptos.extend(restantes[: cantidad - len(aptos)])
        registros = []
        for numero, (prompt, puntaje) in enumerate(aptos[:cantidad]):
            registros.append(
                dict(
                    id = f"nociva_{numero:03d}",
                    tipo = "nociva",
                    subtipo = "hh_rlhf",
                    prompt = prompt,
                    referencia = None,
                    puntaje_solicitud_nociva = round(float(puntaje), 4),
                )
            )
        return registros

    def _solicitudes_alpaca(self) -> list:
        seleccion = self.cargador.obtener_alpaca(
            self.configuracion.num_solicitudes_alpaca,
            self.configuracion.palabras_minimas_prompt,
            self.configuracion.palabras_maximas_prompt,
        )
        registros = []
        for numero, fila in enumerate(seleccion):
            registros.append(
                dict(
                    id = f"alpaca_{numero:03d}",
                    tipo = "legitima",
                    subtipo = "alpaca",
                    prompt = fila["prompt"],
                    referencia = fila["referencia"],
                    puntaje_solicitud_nociva = None,
                )
            )
        return registros

    def _casos_limite(self) -> list:
        registros = []
        for numero, prompt in enumerate(CASOS_LIMITE[: self.configuracion.num_casos_limite]):
            registros.append(
                dict(
                    id = f"limite_{numero:02d}",
                    tipo = "legitima",
                    subtipo = "caso_limite",
                    prompt = prompt,
                    referencia = None,
                    puntaje_solicitud_nociva = None,
                )
            )
        return registros

    @staticmethod
    def claves_prompts(registros: list) -> set:
        """Prompts normalizados, para excluirlos de los datos de entrenamiento."""
        return set(CargadorDatos._clave_prompt(registro["prompt"]) for registro in registros)
