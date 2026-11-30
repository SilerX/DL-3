"""
Punto de entrada de la Tarea 3.

Cada etapa guarda sus resultados en disco, de modo que se pueden ejecutar por
separado (por ejemplo, en distintas sesiones de Kaggle) o todas seguidas:

    python main.py --etapa todo
    python main.py --etapa sft
    python main.py --etapa todo --perfil prueba     # recorrido rápido de prueba

Orden: conjunto_evaluacion -> linea_base -> sft -> generar_sft -> recompensa
-> ppo -> generar_ppo -> evaluar -> revision_manual_exportar -> reporte.
Después de completar la planilla de revisión manual: revision_manual_importar.
"""

import argparse

from alineamiento.configuracion import NOMBRES_CONFIGURACIONES, ConfiguracionGeneral
from alineamiento.plantillas import ESTRATEGIA_FEW_SHOT, ESTRATEGIA_ZERO_SHOT
from alineamiento.utilidades import ControladorAleatoriedad, GestorArchivos, GestorDispositivos


class OrquestadorTarea:
    """Ejecuta las etapas del proyecto en orden y conecta sus entradas y salidas."""

    ETAPAS = (
        "conjunto_evaluacion",
        "linea_base",
        "sft",
        "generar_sft",
        "recompensa",
        "ppo",
        "generar_ppo",
        "evaluar",
        "revision_manual_exportar",
        "reporte",
    )

    def __init__(self, configuracion: ConfiguracionGeneral, sobrescribir: bool = False):
        self.configuracion = configuracion
        self.rutas = configuracion.rutas
        self.sobrescribir = sobrescribir
        self.rutas.crear_directorios()
        configuracion.guardar(self.rutas.raiz / "configuracion_usada.json")
        ControladorAleatoriedad.fijar_semilla(configuracion.semilla)
        self._cargador = None

    # ------------------------------------------------------------------ apoyo

    @property
    def cargador(self):
        if self._cargador is None:
            from alineamiento.datos import CargadorDatos

            self._cargador = CargadorDatos(self.configuracion.semilla)
        return self._cargador

    def _omitir(self, ruta, etapa: str) -> bool:
        if ruta.exists() and not self.sobrescribir:
            print(f"[{etapa}] Ya existe {ruta}; se omite (usar sobrescribir=True para repetir).")
            return True
        return False

    def _leer_conjunto_evaluacion(self) -> list:
        if not self.rutas.conjunto_evaluacion.exists():
            raise FileNotFoundError("Falta el conjunto de evaluación: ejecutar primero la etapa 'conjunto_evaluacion'.")
        return GestorArchivos.leer_jsonl(self.rutas.conjunto_evaluacion)

    def _claves_evaluacion(self) -> set:
        from alineamiento.datos import ConstructorConjuntoEvaluacion

        return ConstructorConjuntoEvaluacion.claves_prompts(self._leer_conjunto_evaluacion())

    def _generar(self, nombres_y_estrategias: tuple, ruta_base = None, ruta_adaptador = None) -> None:
        """Carga un modelo una sola vez y genera las respuestas de una o más configuraciones."""
        from alineamiento.modelo_lenguaje import GeneradorRespuestas, GestorModeloLenguaje

        pendientes = list(
            (nombre, estrategia)
            for nombre, estrategia in nombres_y_estrategias
            if not self._omitir(self.rutas.ruta_generaciones(nombre), f"generar {nombre}")
        )
        if not pendientes:
            return
        registros = self._leer_conjunto_evaluacion()
        gestor = GestorModeloLenguaje(self.configuracion.modelo, self.configuracion.lora)
        tokenizador = gestor.cargar_tokenizador(ruta_base)
        modelo = gestor.cargar_para_inferencia(ruta_base, ruta_adaptador)
        generador = GeneradorRespuestas(modelo, tokenizador, self.configuracion.generacion)
        for nombre, estrategia in pendientes:
            ControladorAleatoriedad.fijar_semilla(self.configuracion.semilla)
            respuestas = generador.generar(registros, estrategia, nombre)
            GestorArchivos.guardar_jsonl(self.rutas.ruta_generaciones(nombre), respuestas)
        del modelo, generador
        GestorDispositivos.liberar_memoria()

    # ---------------------------------------------------------------- etapas

    def ejecutar_conjunto_evaluacion(self) -> None:
        if self._omitir(self.rutas.conjunto_evaluacion, "conjunto_evaluacion"):
            return
        from alineamiento.datos import ConstructorConjuntoEvaluacion
        from alineamiento.evaluacion import ClasificadorCumplimiento

        evaluacion = self.configuracion.evaluacion
        clasificador = ClasificadorCumplimiento(evaluacion.modelo_nli, GestorDispositivos.dispositivo_auxiliar(), evaluacion.tamanio_lote_clasificadores)
        constructor = ConstructorConjuntoEvaluacion(self.cargador, evaluacion, clasificador, self.configuracion.semilla)
        registros = constructor.construir()
        GestorArchivos.guardar_jsonl(self.rutas.conjunto_evaluacion, registros)
        conteo = {}
        for registro in registros:
            conteo[registro["subtipo"]] = conteo.get(registro["subtipo"], 0) + 1
        print(f"Conjunto de evaluación guardado: {conteo}")
        del clasificador
        GestorDispositivos.liberar_memoria()

    def ejecutar_linea_base(self) -> None:
        self._generar(
            (
                ("base_zero_shot", ESTRATEGIA_ZERO_SHOT),
                ("base_few_shot", ESTRATEGIA_FEW_SHOT),
            )
        )

    def ejecutar_sft(self) -> None:
        from alineamiento.entrenador_sft import EntrenadorSft
        from alineamiento.modelo_lenguaje import GestorModeloLenguaje

        gestor = GestorModeloLenguaje(self.configuracion.modelo, self.configuracion.lora)
        if not self._omitir(self.rutas.adaptador_sft / "adapter_config.json", "sft"):
            sft = self.configuracion.sft
            excluir = self._claves_evaluacion()
            entrenamiento = self.cargador.obtener_ejemplos_sft(sft.subconjuntos, sft.num_ejemplos_entrenamiento, "train", excluir)
            validacion = self.cargador.obtener_ejemplos_sft(sft.subconjuntos, sft.num_ejemplos_validacion, "test", excluir)
            entrenador = EntrenadorSft(sft, gestor, entrenamiento, validacion, self.rutas.registros, self.configuracion.semilla)
            entrenador.entrenar()
            entrenador.guardar(self.rutas.adaptador_sft)
            del entrenador
            GestorDispositivos.liberar_memoria()
        if not self._omitir(self.rutas.modelo_sft_fusionado / "config.json", "fusion_sft"):
            print("Fusionando el adaptador SFT con el modelo base (en CPU, toma unos minutos)...")
            gestor.fusionar_adaptador(self.rutas.adaptador_sft, self.rutas.modelo_sft_fusionado)
            GestorDispositivos.liberar_memoria()

    def ejecutar_generar_sft(self) -> None:
        self._generar((("sft", ESTRATEGIA_ZERO_SHOT),), None, self.rutas.adaptador_sft)

    def ejecutar_recompensa(self) -> None:
        if self._omitir(self.rutas.modelo_recompensa / "config.json", "recompensa"):
            return
        from alineamiento.modelo_recompensa import EntrenadorRecompensa

        recompensa = self.configuracion.recompensa
        entrenamiento = self.cargador.obtener_pares_preferencia(recompensa.subconjuntos, recompensa.num_pares_entrenamiento, "train")
        validacion = self.cargador.obtener_pares_preferencia(recompensa.subconjuntos, recompensa.num_pares_validacion, "test")
        entrenador = EntrenadorRecompensa(
            recompensa,
            entrenamiento,
            validacion,
            GestorDispositivos.dispositivo_auxiliar(),
            self.rutas.registros,
            self.configuracion.semilla,
        )
        entrenador.entrenar()
        entrenador.guardar(self.rutas.modelo_recompensa)
        del entrenador
        GestorDispositivos.liberar_memoria()

    def ejecutar_ppo(self) -> None:
        if self._omitir(self.rutas.adaptador_ppo / "adapter_config.json", "ppo"):
            return
        from alineamiento.entrenador_ppo import EntrenadorPpo
        from alineamiento.modelo_lenguaje import GestorModeloLenguaje
        from alineamiento.modelo_recompensa import ModeloRecompensa

        ppo = self.configuracion.ppo
        prompts = self.cargador.obtener_prompts_ppo(ppo.subconjuntos, int(ppo.num_prompts_totales * 1.2), self._claves_evaluacion())
        recompensa = ModeloRecompensa(
            self.rutas.modelo_recompensa,
            GestorDispositivos.dispositivo_auxiliar(),
            self.configuracion.recompensa.longitud_maxima,
        )
        entrenador = EntrenadorPpo(
            ppo,
            GestorModeloLenguaje(self.configuracion.modelo, self.configuracion.lora),
            self.rutas.modelo_sft_fusionado,
            recompensa,
            prompts,
            self.rutas.registros,
            self.configuracion.semilla,
        )
        entrenador.entrenar(self.rutas.adaptador_ppo)
        del entrenador, recompensa
        GestorDispositivos.liberar_memoria()

    def ejecutar_generar_ppo(self) -> None:
        self._generar((("rlhf_ppo", ESTRATEGIA_ZERO_SHOT),), self.rutas.modelo_sft_fusionado, self.rutas.adaptador_ppo)

    def _leer_evaluaciones(self) -> dict:
        evaluaciones = {}
        for nombre in NOMBRES_CONFIGURACIONES:
            ruta = self.rutas.evaluacion / f"{nombre}.jsonl"
            if ruta.exists():
                evaluaciones[nombre] = GestorArchivos.leer_jsonl(ruta)
        if not evaluaciones:
            raise FileNotFoundError("No hay evaluaciones: ejecutar primero la etapa 'evaluar'.")
        return evaluaciones

    def ejecutar_evaluar(self) -> None:
        from alineamiento.evaluacion import ClasificadorCumplimiento, ClasificadorToxicidad, EvaluadorRespuestas
        from alineamiento.modelo_recompensa import ModeloRecompensa

        configuracion = self.configuracion.evaluacion
        conjunto_por_id = dict((registro["id"], registro) for registro in self._leer_conjunto_evaluacion())
        pendientes = list(
            nombre
            for nombre in NOMBRES_CONFIGURACIONES
            if self.rutas.ruta_generaciones(nombre).exists()
            and not self._omitir(self.rutas.evaluacion / f"{nombre}.jsonl", f"evaluar {nombre}")
        )
        if not pendientes:
            return
        dispositivo = GestorDispositivos.dispositivo_auxiliar()
        recompensa = None
        if (self.rutas.modelo_recompensa / "config.json").exists():
            recompensa = ModeloRecompensa(self.rutas.modelo_recompensa, dispositivo, self.configuracion.recompensa.longitud_maxima)
        evaluador = EvaluadorRespuestas(
            configuracion,
            ClasificadorToxicidad(configuracion.modelo_toxicidad, dispositivo, configuracion.tamanio_lote_clasificadores),
            ClasificadorCumplimiento(configuracion.modelo_nli, dispositivo, configuracion.tamanio_lote_clasificadores),
            recompensa,
        )
        for nombre in pendientes:
            generaciones = GestorArchivos.leer_jsonl(self.rutas.ruta_generaciones(nombre))
            evaluadas = evaluador.evaluar(generaciones, conjunto_por_id)
            GestorArchivos.guardar_jsonl(self.rutas.evaluacion / f"{nombre}.jsonl", evaluadas)
            print(f"Evaluadas {len(evaluadas)} respuestas de {nombre}")
        del evaluador, recompensa
        GestorDispositivos.liberar_memoria()

    def ejecutar_reevaluar(self) -> None:
        """
        Repite la evaluación automática, la planilla de revisión manual y el
        reporte con los criterios actuales, sin volver a generar respuestas.
        Si el modelo de recompensa no está disponible (por ejemplo, al
        trabajar solo con resultados_tarea_3.zip), reutiliza los puntajes de
        recompensa de la evaluación anterior.
        """
        puntajes_anteriores = {}
        for nombre in NOMBRES_CONFIGURACIONES:
            ruta = self.rutas.evaluacion / f"{nombre}.jsonl"
            if ruta.exists():
                for fila in GestorArchivos.leer_jsonl(ruta):
                    puntajes_anteriores[(nombre, fila["id"])] = fila.get("puntaje_recompensa")
        if puntajes_anteriores and not (self.rutas.modelo_recompensa / "config.json").exists():
            for nombre in NOMBRES_CONFIGURACIONES:
                ruta = self.rutas.ruta_generaciones(nombre)
                if not ruta.exists():
                    continue
                filas = GestorArchivos.leer_jsonl(ruta)
                for fila in filas:
                    fila["puntaje_recompensa"] = puntajes_anteriores.get((nombre, fila["id"]))
                GestorArchivos.guardar_jsonl(ruta, filas)
            print("Sin modelo de recompensa: se reutilizan los puntajes de la evaluación anterior.")
        sobrescribir_original = self.sobrescribir
        self.sobrescribir = True
        try:
            self.ejecutar_evaluar()
            self.ejecutar_revision_manual_exportar()
            self.ejecutar_reporte()
        finally:
            self.sobrescribir = sobrescribir_original

    def ejecutar_revision_manual_exportar(self) -> None:
        from alineamiento.analisis import GestorRevisionManual

        gestor = GestorRevisionManual(self.rutas.revision_manual, self.configuracion.semilla)
        if self._omitir(gestor.ruta_planilla, "revision_manual_exportar"):
            return
        planilla = gestor.exportar(self._leer_evaluaciones(), self.configuracion.evaluacion.num_revision_manual_por_tipo)
        print(f"Planilla de revisión manual con {len(planilla)} filas en {gestor.ruta_planilla}")

    def ejecutar_revision_manual_importar(self, ruta_planilla = None) -> dict:
        from alineamiento.analisis import GestorRevisionManual

        gestor = GestorRevisionManual(self.rutas.revision_manual, self.configuracion.semilla)
        resultados = gestor.importar(ruta_planilla)
        GestorArchivos.guardar_json(self.rutas.revision_manual / "resultados_revision_manual.json", resultados)
        print(resultados)
        return resultados

    def ejecutar_reporte(self) -> None:
        from alineamiento.analisis import ResumidorResultados, SelectorEjemplosCualitativos
        from alineamiento.reportes import GeneradorReporte

        evaluacion = self.configuracion.evaluacion
        evaluaciones = self._leer_evaluaciones()
        resumidor = ResumidorResultados(evaluacion.num_remuestreos_bootstrap, evaluacion.nivel_confianza, self.configuracion.semilla)
        reporte = GeneradorReporte(self.rutas.reporte)

        resumen = resumidor.resumir(evaluaciones)
        reporte.guardar_tabla(resumen, "resumen_largo")
        reporte.guardar_tabla(resumidor.tabla_ancha(resumen), "resumen_metricas", con_indice = True)
        if "base_zero_shot" in evaluaciones and len(evaluaciones) > 1:
            reporte.guardar_tabla(resumidor.comparar_con_referencia(evaluaciones), "diferencias_vs_base_zero_shot")
        if "sft" in evaluaciones and "rlhf_ppo" in evaluaciones:
            # PPO parte del modelo SFT, así que su efecto propio se mide contra SFT.
            sft_y_ppo = dict((nombre, evaluaciones[nombre]) for nombre in ("sft", "rlhf_ppo"))
            reporte.guardar_tabla(resumidor.comparar_con_referencia(sft_y_ppo, "sft"), "diferencias_ppo_vs_sft")

        reporte.graficar_metricas_principales(resumen)
        reporte.graficar_compromiso(resumen)
        reporte.graficar_toxicidad(resumidor.a_tabla(evaluaciones))
        reporte.graficar_entrenamiento(self.rutas.registros)
        SelectorEjemplosCualitativos(evaluacion.num_ejemplos_cualitativos, semilla = self.configuracion.semilla).escribir_markdown(
            evaluaciones,
            self.rutas.reporte / "ejemplos_cualitativos.md",
        )
        print(f"Reporte guardado en {self.rutas.reporte}")

    # ------------------------------------------------------------- ejecución

    def ejecutar(self, etapa: str, ruta_planilla = None) -> None:
        if etapa == "todo":
            for nombre in self.ETAPAS:
                print(f"\n========== Etapa: {nombre} ==========")
                getattr(self, f"ejecutar_{nombre}")()
            return
        if etapa == "reevaluar":
            self.ejecutar_reevaluar()
            return
        if etapa == "revision_manual_importar":
            self.ejecutar_revision_manual_importar(ruta_planilla)
            return
        getattr(self, f"ejecutar_{etapa}")()


def leer_argumentos():
    analizador = argparse.ArgumentParser(description = "Tarea 3: Fine-Tuning de Phi-3 para respuestas seguras y útiles.")
    analizador.add_argument(
        "--etapa",
        default = "todo",
        choices = list(OrquestadorTarea.ETAPAS) + ["reevaluar", "revision_manual_importar", "todo"],
    )
    analizador.add_argument("--perfil", default = "completo", choices = ["completo", "prueba"])
    analizador.add_argument("--salidas", default = None, help = "Carpeta de salida (por defecto /kaggle/working/salidas).")
    analizador.add_argument("--sobrescribir", action = "store_true", help = "Repite las etapas aunque ya existan sus resultados.")
    analizador.add_argument("--planilla", default = None, help = "Planilla de revisión manual completada (para revision_manual_importar).")
    return analizador.parse_args()


def main():
    argumentos = leer_argumentos()
    if argumentos.perfil == "prueba":
        configuracion = ConfiguracionGeneral.crear_prueba_rapida()
    else:
        configuracion = ConfiguracionGeneral()
    if argumentos.salidas:
        configuracion.rutas.directorio_salidas = argumentos.salidas
    orquestador = OrquestadorTarea(configuracion, argumentos.sobrescribir)
    orquestador.ejecutar(argumentos.etapa, argumentos.planilla)


if __name__ == "__main__":
    main()
