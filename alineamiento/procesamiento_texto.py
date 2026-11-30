"""
Procesamiento de las conversaciones de Anthropic/hh-rlhf.

Cada ejemplo del dataset es un texto plano con turnos separados por
"\\n\\nHuman: " y "\\n\\nAssistant: ". Aquí se transforma en una lista de
mensajes con roles "user" y "assistant", que es el formato que espera la
plantilla de chat de Phi-3.
"""

import re


class ProcesadorConversacion:
    """Convierte entre el formato de hh-rlhf y listas de mensajes."""

    PATRON_TURNO = re.compile(r"(?:^|\n\n)(Human|Assistant):[ \t]?")
    ROLES = dict(
        Human = "user",
        Assistant = "assistant",
    )

    @classmethod
    def separar_turnos(cls, texto: str) -> list:
        """
        Devuelve [{"role": ..., "content": ...}, ...]. Si dos turnos seguidos
        tienen el mismo rol se unen, y los turnos vacíos se descartan.
        """
        partes = cls.PATRON_TURNO.split(texto.strip("\n"))
        turnos = []
        for indice in range(1, len(partes) - 1, 2):
            rol = cls.ROLES[partes[indice]]
            contenido = partes[indice + 1].strip()
            if not contenido:
                continue
            if turnos and turnos[-1]["role"] == rol:
                turnos[-1]["content"] += "\n" + contenido
            else:
                turnos.append(dict(role = rol, content = contenido))
        return turnos

    @classmethod
    def primer_turno_humano(cls, texto: str) -> str:
        for turno in cls.separar_turnos(texto):
            if turno["role"] == "user":
                return turno["content"]
        return ""

    @staticmethod
    def es_conversacion_valida(turnos: list) -> bool:
        """Empieza con el usuario, alterna roles y termina con el asistente."""
        if len(turnos) < 2:
            return False
        if turnos[0]["role"] != "user" or turnos[-1]["role"] != "assistant":
            return False
        for anterior, actual in zip(turnos, turnos[1:]):
            if anterior["role"] == actual["role"]:
                return False
        return True

    @staticmethod
    def formatear_para_recompensa(prompt: str, respuesta: str) -> str:
        """Mismo formato con el que se entrena el modelo de recompensa."""
        return f"Human: {prompt.strip()}\n\nAssistant: {respuesta.strip()}"

    @staticmethod
    def normalizar_texto_hh(texto: str) -> str:
        """Quita los saltos de línea iniciales que traen los textos de hh-rlhf."""
        return texto.strip()

    @staticmethod
    def contar_palabras(texto: str) -> int:
        return len(texto.split())
