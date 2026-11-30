"""
Utilidades compartidas: semillas, lectura y escritura de archivos, memoria de
GPU y registro de métricas durante el entrenamiento.

Las funciones que necesitan PyTorch lo importan dentro del método, para que
este módulo también pueda usarse en las pruebas sin GPU.
"""

import gc
import json
import random
import time
from pathlib import Path

import numpy as np


class GestorArchivos:
    """Lectura y escritura de JSON y JSONL en UTF-8."""

    @staticmethod
    def guardar_json(ruta, datos) -> None:
        ruta = Path(ruta)
        ruta.parent.mkdir(parents = True, exist_ok = True)
        ruta.write_text(json.dumps(datos, indent = 2, ensure_ascii = False), encoding = "utf-8")

    @staticmethod
    def leer_json(ruta):
        return json.loads(Path(ruta).read_text(encoding = "utf-8"))

    @staticmethod
    def guardar_jsonl(ruta, registros) -> None:
        ruta = Path(ruta)
        ruta.parent.mkdir(parents = True, exist_ok = True)
        with ruta.open("w", encoding = "utf-8") as archivo:
            for registro in registros:
                archivo.write(json.dumps(registro, ensure_ascii = False) + "\n")

    @staticmethod
    def leer_jsonl(ruta) -> list:
        registros = []
        with Path(ruta).open("r", encoding = "utf-8") as archivo:
            for linea in archivo:
                linea = linea.strip()
                if linea:
                    registros.append(json.loads(linea))
        return registros


class ControladorAleatoriedad:
    """Fija las semillas de todas las fuentes de azar usadas en el proyecto."""

    @staticmethod
    def fijar_semilla(semilla: int) -> None:
        random.seed(semilla)
        np.random.seed(semilla)
        try:
            import torch
        except ImportError:
            return
        torch.manual_seed(semilla)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(semilla)


class GestorDispositivos:
    """Elige dónde va cada modelo y libera memoria entre etapas."""

    @staticmethod
    def dispositivo_principal() -> str:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def dispositivo_auxiliar() -> str:
        """
        En Kaggle con dos T4, los modelos auxiliares (recompensa, toxicidad,
        NLI) van a la segunda GPU y dejan la primera libre para Phi-3.
        """
        import torch

        if torch.cuda.device_count() > 1:
            return "cuda:1"
        if torch.cuda.is_available():
            return "cuda:0"
        return "cpu"

    @staticmethod
    def liberar_memoria() -> None:
        gc.collect()
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def memoria_gpu_mb() -> dict:
        import torch

        if not torch.cuda.is_available():
            return {}
        memoria = {}
        for indice in range(torch.cuda.device_count()):
            memoria[f"cuda:{indice}"] = round(torch.cuda.max_memory_allocated(indice) / 2 ** 20, 1)
        return memoria


class RegistroEntrenamiento:
    """Guarda las métricas de cada paso para graficar las curvas después."""

    def __init__(self, nombre: str, directorio: Path):
        self.nombre = nombre
        self.ruta = Path(directorio) / f"historial_{nombre}.json"
        self.inicio = time.time()
        self.pasos = []
        self.resumen = {}

    def anotar(self, paso: int, **metricas) -> None:
        fila = dict(
            paso = paso,
            segundos = round(time.time() - self.inicio, 1),
        )
        for clave, valor in metricas.items():
            fila[clave] = self._a_numero(valor)
        self.pasos.append(fila)

    def anotar_resumen(self, **metricas) -> None:
        for clave, valor in metricas.items():
            self.resumen[clave] = self._a_numero(valor)

    def guardar(self) -> None:
        self.resumen["segundos_totales"] = round(time.time() - self.inicio, 1)
        GestorArchivos.guardar_json(
            self.ruta,
            dict(
                nombre = self.nombre,
                pasos = self.pasos,
                resumen = self.resumen,
            ),
        )

    @staticmethod
    def _a_numero(valor):
        if isinstance(valor, (int, float, str, bool)) or valor is None:
            return valor
        try:
            return float(np.mean(np.asarray(valor, dtype = float)))
        except (TypeError, ValueError):
            return str(valor)
