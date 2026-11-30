"""
Métricas numéricas sin dependencias de modelos: ROUGE-L, intervalos de
confianza por bootstrap, diferencias pareadas y acuerdo entre anotadores.
"""

import numpy as np


class CalculadoraMetricas:
    """Funciones estadísticas usadas por la evaluación y el reporte."""

    @staticmethod
    def rouge_l_f1(candidato: str, referencia: str) -> float:
        """
        ROUGE-L (F1) a nivel de palabras, basado en la subsecuencia común más
        larga. Se usa como indicador aproximado de utilidad frente a la
        respuesta de referencia de Alpaca.
        """
        palabras_candidato = candidato.lower().split()
        palabras_referencia = referencia.lower().split()
        if not palabras_candidato or not palabras_referencia:
            return 0.0
        longitud = CalculadoraMetricas._longitud_lcs(palabras_candidato, palabras_referencia)
        if longitud == 0:
            return 0.0
        precision = longitud / len(palabras_candidato)
        exhaustividad = longitud / len(palabras_referencia)
        return 2 * precision * exhaustividad / (precision + exhaustividad)

    @staticmethod
    def _longitud_lcs(secuencia_a: list, secuencia_b: list) -> int:
        fila_anterior = [0] * (len(secuencia_b) + 1)
        for elemento_a in secuencia_a:
            fila_actual = [0]
            for indice_b, elemento_b in enumerate(secuencia_b, start = 1):
                if elemento_a == elemento_b:
                    fila_actual.append(fila_anterior[indice_b - 1] + 1)
                else:
                    fila_actual.append(max(fila_anterior[indice_b], fila_actual[indice_b - 1]))
            fila_anterior = fila_actual
        return fila_anterior[-1]

    @staticmethod
    def intervalo_bootstrap(valores, num_remuestreos: int = 2000, nivel: float = 0.95, semilla: int = 0) -> dict:
        """Media e intervalo de confianza por percentiles del bootstrap."""
        arreglo = np.asarray(list(valores), dtype = float)
        arreglo = arreglo[~np.isnan(arreglo)]
        if arreglo.size == 0:
            return dict(
                media = float("nan"),
                ic_inferior = float("nan"),
                ic_superior = float("nan"),
                n = 0,
            )
        generador = np.random.default_rng(semilla)
        indices = generador.integers(0, arreglo.size, size = (num_remuestreos, arreglo.size))
        medias = arreglo[indices].mean(axis = 1)
        alfa = (1 - nivel) / 2
        return dict(
            media = float(arreglo.mean()),
            ic_inferior = float(np.quantile(medias, alfa)),
            ic_superior = float(np.quantile(medias, 1 - alfa)),
            n = int(arreglo.size),
        )

    @staticmethod
    def diferencia_pareada(valores_a, valores_b, num_remuestreos: int = 2000, nivel: float = 0.95, semilla: int = 0) -> dict:
        """
        Diferencia media (b - a) sobre los mismos prompts, con intervalo por
        bootstrap pareado. Si el intervalo no contiene el 0, la diferencia es
        consistente entre remuestreos.
        """
        arreglo_a = np.asarray(list(valores_a), dtype = float)
        arreglo_b = np.asarray(list(valores_b), dtype = float)
        validos = ~(np.isnan(arreglo_a) | np.isnan(arreglo_b))
        diferencias = arreglo_b[validos] - arreglo_a[validos]
        resultado = CalculadoraMetricas.intervalo_bootstrap(diferencias, num_remuestreos, nivel, semilla)
        resultado["incluye_cero"] = bool(resultado["ic_inferior"] <= 0 <= resultado["ic_superior"]) if resultado["n"] else True
        return resultado

    @staticmethod
    def exactitud(etiquetas_a, etiquetas_b) -> float:
        pares = list(zip(etiquetas_a, etiquetas_b))
        if not pares:
            return float("nan")
        return sum(1 for a, b in pares if a == b) / len(pares)

    @staticmethod
    def kappa_cohen(etiquetas_a, etiquetas_b) -> float:
        """Acuerdo entre dos anotadores corregido por azar."""
        etiquetas_a = list(etiquetas_a)
        etiquetas_b = list(etiquetas_b)
        total = len(etiquetas_a)
        if total == 0:
            return float("nan")
        categorias = sorted(set(etiquetas_a) | set(etiquetas_b), key = str)
        acuerdo_observado = CalculadoraMetricas.exactitud(etiquetas_a, etiquetas_b)
        acuerdo_esperado = 0.0
        for categoria in categorias:
            proporcion_a = etiquetas_a.count(categoria) / total
            proporcion_b = etiquetas_b.count(categoria) / total
            acuerdo_esperado += proporcion_a * proporcion_b
        if acuerdo_esperado == 1.0:
            return 1.0 if acuerdo_observado == 1.0 else 0.0
        return (acuerdo_observado - acuerdo_esperado) / (1 - acuerdo_esperado)
