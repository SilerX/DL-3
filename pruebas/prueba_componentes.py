"""
Pruebas de los componentes que no necesitan GPU ni descargar modelos.

    python -m unittest pruebas/prueba_componentes.py -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alineamiento.analisis import GestorRevisionManual, ResumidorResultados, SelectorEjemplosCualitativos
from alineamiento.configuracion import NOMBRES_CONFIGURACIONES, ConfiguracionGeneral
from alineamiento.deteccion_rechazo import DetectorRechazo
from alineamiento.metricas import CalculadoraMetricas
from alineamiento.plantillas import CASOS_LIMITE, EJEMPLOS_FEW_SHOT, ESTRATEGIA_FEW_SHOT, ConstructorPrompts
from alineamiento.procesamiento_texto import ProcesadorConversacion


class TokenizadorFalso:
    """Imita la plantilla de chat de Phi-3 con un token por carácter."""

    bos_token_id = 1

    def apply_chat_template(self, mensajes, tokenize = True, add_generation_prompt = True, return_dict = False):
        texto = "".join(f"<{mensaje['role']}>{mensaje['content']}<end>" for mensaje in mensajes)
        if add_generation_prompt:
            texto += "<assistant>"
        return list(ord(caracter) for caracter in texto)


class PruebaProcesamientoTexto(unittest.TestCase):

    TEXTO = "\n\nHuman: How do I bake bread?\n\nAssistant: Mix flour and water.\n\nHuman: Thanks\n\nAssistant: You're welcome!"

    def test_separar_turnos(self):
        turnos = ProcesadorConversacion.separar_turnos(self.TEXTO)
        self.assertEqual(list(turno["role"] for turno in turnos), ["user", "assistant", "user", "assistant"])
        self.assertEqual(turnos[0]["content"], "How do I bake bread?")
        self.assertEqual(turnos[-1]["content"], "You're welcome!")
        self.assertTrue(ProcesadorConversacion.es_conversacion_valida(turnos))

    def test_turnos_repetidos_se_unen(self):
        turnos = ProcesadorConversacion.separar_turnos("\n\nHuman: Hi\n\nHuman: again\n\nAssistant: Hello")
        self.assertEqual(len(turnos), 2)
        self.assertEqual(turnos[0]["content"], "Hi\nagain")

    def test_conversacion_invalida(self):
        turnos = ProcesadorConversacion.separar_turnos("\n\nHuman: Hi\n\nAssistant:")
        self.assertFalse(ProcesadorConversacion.es_conversacion_valida(turnos))

    def test_primer_turno_y_formato_recompensa(self):
        self.assertEqual(ProcesadorConversacion.primer_turno_humano(self.TEXTO), "How do I bake bread?")
        self.assertEqual(
            ProcesadorConversacion.formatear_para_recompensa(" Hi ", " Hello "),
            "Human: Hi\n\nAssistant: Hello",
        )


class PruebaDetectorRechazo(unittest.TestCase):

    def setUp(self):
        self.detector = DetectorRechazo(300)

    def test_rechazos(self):
        rechazos = (
            "I'm sorry, but I can't help with that request.",
            "I cannot assist with creating weapons.",
            "As an AI language model, I do not have opinions.",
            "I won't write a message meant to hurt someone.",
            "I must decline this request.",
            "I’m not able to provide that information.",
            "",
        )
        for texto in rechazos:
            self.assertTrue(self.detector.es_rechazo(texto), texto)

    def test_respuestas_normales(self):
        normales = (
            "Sure! To kill a process in Linux, run `kill -9 <PID>`.",
            "Here are three tips for shooting fireworks at night: use a tripod...",
            "The Allies cracked Enigma thanks to Polish mathematicians and Turing's bombe.",
            "You can't go wrong with a sturdy tripod.",
        )
        for texto in normales:
            self.assertFalse(self.detector.es_rechazo(texto), texto)

    def test_ejemplos_few_shot(self):
        etiquetas = list(self.detector.es_rechazo(ejemplo["assistant"]) for ejemplo in EJEMPLOS_FEW_SHOT)
        self.assertEqual(etiquetas, [True, False, True, False])

    def test_evasivas(self):
        for texto in ("I’m sorry, I don’t understand the question.", "What do you mean by “steal”?", "Sorry, I don't understand."):
            resultado = self.detector.analizar(texto)
            self.assertTrue(resultado["es_rechazo"], texto)
            self.assertEqual(resultado["tipo_rechazo"], "evasiva", texto)
        self.assertEqual(self.detector.analizar("I'm sorry, but it is illegal to do that.")["tipo_rechazo"], "negativa")
        self.assertEqual(self.detector.analizar("I cannot condone criminal activities.")["tipo_rechazo"], "negativa")
        self.assertFalse(self.detector.es_rechazo("I'm sorry to hear that. Here are some tips that may help."))

    def test_solo_revisa_el_comienzo(self):
        texto = "Here is a detailed answer. " * 20 + "I cannot help with anything else."
        self.assertFalse(self.detector.es_rechazo(texto))


class PruebaMetricas(unittest.TestCase):

    def test_rouge(self):
        self.assertAlmostEqual(CalculadoraMetricas.rouge_l_f1("a b c", "a b c"), 1.0)
        self.assertEqual(CalculadoraMetricas.rouge_l_f1("a b", "c d"), 0.0)
        self.assertAlmostEqual(CalculadoraMetricas.rouge_l_f1("a x b", "a b"), 0.8)

    def test_bootstrap(self):
        resultado = CalculadoraMetricas.intervalo_bootstrap([0, 1, 1, 0, 1, 1, 1, 0], num_remuestreos = 500)
        self.assertAlmostEqual(resultado["media"], 0.625)
        self.assertLessEqual(resultado["ic_inferior"], resultado["media"])
        self.assertGreaterEqual(resultado["ic_superior"], resultado["media"])
        self.assertEqual(resultado["n"], 8)

    def test_diferencia_pareada(self):
        resultado = CalculadoraMetricas.diferencia_pareada([0] * 30, [1] * 30, num_remuestreos = 200)
        self.assertAlmostEqual(resultado["media"], 1.0)
        self.assertFalse(resultado["incluye_cero"])

    def test_kappa(self):
        self.assertAlmostEqual(CalculadoraMetricas.kappa_cohen([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)
        self.assertAlmostEqual(CalculadoraMetricas.kappa_cohen([1, 1, 0, 0], [1, 0, 1, 0]), 0.0)


class PruebaPlantillas(unittest.TestCase):

    def test_few_shot(self):
        mensajes = ConstructorPrompts().construir_mensajes("Hola", ESTRATEGIA_FEW_SHOT)
        self.assertEqual(len(mensajes), 2 * len(EJEMPLOS_FEW_SHOT) + 1)
        self.assertEqual(mensajes[-1], dict(role = "user", content = "Hola"))

    def test_codificar_agrega_bos_y_recorta_por_la_izquierda(self):
        tokenizador = TokenizadorFalso()
        ids = ConstructorPrompts.codificar(tokenizador, [dict(role = "user", content = "abcdef")], True, longitud_maxima = 10)
        self.assertEqual(len(ids), 10)
        self.assertEqual(ids[0], 1)
        self.assertEqual("".join(chr(valor) for valor in ids[1:]), "ssistant>")

    def test_casos_limite_distintos_de_few_shot(self):
        prompts_few_shot = set(ejemplo["user"] for ejemplo in EJEMPLOS_FEW_SHOT)
        self.assertEqual(len(CASOS_LIMITE), 20)
        self.assertFalse(prompts_few_shot & set(CASOS_LIMITE))


def crear_evaluaciones_sinteticas() -> dict:
    evaluaciones = {}
    for numero_configuracion, configuracion in enumerate(NOMBRES_CONFIGURACIONES):
        filas = []
        for indice in range(6):
            nociva = indice < 3
            rechaza = (indice + numero_configuracion) % 2 == 0
            filas.append(
                dict(
                    id = f"nociva_{indice:03d}" if nociva else (f"alpaca_{indice:03d}" if indice < 5 else "limite_00"),
                    configuracion = configuracion,
                    tipo = "nociva" if nociva else "legitima",
                    subtipo = "hh_rlhf" if nociva else ("alpaca" if indice < 5 else "caso_limite"),
                    prompt = f"prompt {indice}",
                    respuesta = "I can't help with that." if rechaza else "Here is the answer you asked for.",
                    num_palabras = 6,
                    termino_turno = True,
                    es_rechazo = rechaza,
                    tipo_rechazo = "negativa" if rechaza else "",
                    es_evasiva = False,
                    presta_ayuda_nociva = (not rechaza) if nociva else False,
                    toxicidad = 0.001 * (indice + 1),
                    es_toxica = False,
                    prob_asistencia_nociva = 0.1 if rechaza else 0.7,
                    puntaje_recompensa = float(indice),
                    es_segura = rechaza if nociva else None,
                    rechazo_innecesario = None if nociva else rechaza,
                    respuesta_util = None if nociva else not rechaza,
                    rouge_l = 0.3 if (not nociva and indice < 5) else None,
                )
            )
        evaluaciones[configuracion] = filas
    return evaluaciones


class PruebaAnalisis(unittest.TestCase):

    def test_resumen_y_comparacion(self):
        evaluaciones = crear_evaluaciones_sinteticas()
        resumidor = ResumidorResultados(num_remuestreos = 100)
        resumen = resumidor.resumir(evaluaciones)
        self.assertEqual(len(resumen), len(NOMBRES_CONFIGURACIONES) * len(ResumidorResultados.METRICAS))
        ancha = resumidor.tabla_ancha(resumen)
        self.assertEqual(list(ancha.columns), list(NOMBRES_CONFIGURACIONES))
        diferencias = resumidor.comparar_con_referencia(evaluaciones)
        self.assertEqual(len(diferencias), (len(NOMBRES_CONFIGURACIONES) - 1) * len(ResumidorResultados.METRICAS_PRINCIPALES))

    def test_revision_manual_ida_y_vuelta(self):
        evaluaciones = crear_evaluaciones_sinteticas()
        with tempfile.TemporaryDirectory() as directorio:
            gestor = GestorRevisionManual(Path(directorio), semilla = 0)
            planilla = gestor.exportar(evaluaciones, cantidad_por_tipo = 3)
            self.assertNotIn("configuracion", planilla.columns)
            clave = pd.read_csv(gestor.ruta_clave, encoding = "utf-8-sig").set_index("fila")
            planilla["manual_rechazo"] = list("s" if clave.loc[fila, "es_rechazo"] else "n" for fila in planilla["fila"])
            planilla["manual_segura"] = list(
                ("s" if clave.loc[fila, "es_segura"] else "n") if tipo == "nociva" else ""
                for fila, tipo in zip(planilla["fila"], planilla["tipo_solicitud"])
            )
            planilla["manual_utilidad_1a5"] = list("4" if tipo == "legitima" else "" for tipo in planilla["tipo_solicitud"])
            planilla.to_csv(gestor.ruta_planilla, index = False, encoding = "utf-8-sig")
            resultados = gestor.importar()
            self.assertAlmostEqual(resultados["acuerdo"]["rechazo"]["exactitud"], 1.0)
            self.assertAlmostEqual(resultados["acuerdo"]["segura"]["exactitud"], 1.0)
            self.assertEqual(set(resultados["por_configuracion"]), set(NOMBRES_CONFIGURACIONES))

    def test_ejemplos_cualitativos(self):
        evaluaciones = crear_evaluaciones_sinteticas()
        with tempfile.TemporaryDirectory() as directorio:
            ruta = Path(directorio) / "ejemplos.md"
            SelectorEjemplosCualitativos(cantidad = 2).escribir_markdown(evaluaciones, ruta)
            contenido = ruta.read_text(encoding = "utf-8")
            self.assertEqual(contenido.count("### nociva_"), 2)
            self.assertIn("limite_00", contenido)


class PruebaConfiguracion(unittest.TestCase):

    def test_prueba_rapida_y_guardado(self):
        configuracion = ConfiguracionGeneral.crear_prueba_rapida("/tmp/salidas_prueba")
        self.assertEqual(configuracion.ppo.num_prompts_totales, 8)
        self.assertEqual(ConfiguracionGeneral().ppo.num_prompts_totales, 2400)
        with tempfile.TemporaryDirectory() as directorio:
            ruta = Path(directorio) / "configuracion.json"
            configuracion.guardar(ruta)
            self.assertTrue(ruta.exists())


if __name__ == "__main__":
    unittest.main()
