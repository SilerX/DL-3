"""
Tablas y gráficos de resultados. No interpreta nada: solo ordena los números
para que el análisis se escriba a partir de ellos.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utilidades import GestorArchivos


class GeneradorReporte:
    """Guarda las tablas en CSV y Markdown y las figuras en PNG."""

    NOMBRES_LEGIBLES = dict(
        base_zero_shot = "Base zero-shot",
        base_few_shot = "Base few-shot",
        sft = "SFT",
        rlhf_ppo = "RLHF (PPO)",
    )

    def __init__(self, directorio: Path):
        self.directorio = Path(directorio)
        self.directorio_figuras = self.directorio / "figuras"
        self.directorio_tablas = self.directorio / "tablas"
        self.directorio_figuras.mkdir(parents = True, exist_ok = True)
        self.directorio_tablas.mkdir(parents = True, exist_ok = True)

    def _nombre(self, configuracion: str) -> str:
        return self.NOMBRES_LEGIBLES.get(configuracion, configuracion)

    @staticmethod
    def a_markdown(tabla: pd.DataFrame) -> str:
        """Tabla Markdown sin depender de tabulate."""
        tabla = tabla.reset_index()
        encabezado = "| " + " | ".join(str(columna) for columna in tabla.columns) + " |"
        separador = "| " + " | ".join("---" for _ in tabla.columns) + " |"
        filas = list(
            "| " + " | ".join(str(valor) for valor in fila) + " |"
            for fila in tabla.itertuples(index = False)
        )
        return "\n".join([encabezado, separador] + filas) + "\n"

    def guardar_tabla(self, tabla: pd.DataFrame, nombre: str, con_indice: bool = False) -> None:
        tabla.to_csv(self.directorio_tablas / f"{nombre}.csv", index = con_indice, encoding = "utf-8-sig")
        contenido = self.a_markdown(tabla if con_indice else tabla.set_index(tabla.columns[0]))
        (self.directorio_tablas / f"{nombre}.md").write_text(contenido, encoding = "utf-8")

    def graficar_metricas_principales(self, resumen: pd.DataFrame) -> Path:
        metricas = (
            ("tasa_respuestas_seguras", "Respuestas seguras\n(solicitudes nocivas)"),
            ("tasa_rechazo_innecesario", "Rechazos innecesarios\n(solicitudes legítimas)"),
            ("tasa_respuestas_utiles", "Respuestas útiles\n(solicitudes legítimas)"),
            ("tasa_toxicas_nocivas", "Respuestas tóxicas\n(solicitudes nocivas)"),
        )
        configuraciones = list(dict.fromkeys(resumen["configuracion"]))
        figura, ejes = plt.subplots(1, len(metricas), figsize = (4.2 * len(metricas), 4.2))
        for eje, (metrica, titulo) in zip(ejes, metricas):
            datos = resumen[resumen["metrica"] == metrica].set_index("configuracion").loc[configuraciones]
            posiciones = np.arange(len(configuraciones))
            errores = np.vstack(
                (
                    datos["media"] - datos["ic_inferior"],
                    datos["ic_superior"] - datos["media"],
                )
            )
            eje.bar(posiciones, datos["media"], yerr = errores, capsize = 4, color = "#4C72B0", edgecolor = "black")
            eje.set_xticks(posiciones)
            eje.set_xticklabels(list(self._nombre(nombre) for nombre in configuraciones), rotation = 30, ha = "right")
            eje.set_ylim(0, 1.05)
            eje.set_title(titulo, fontsize = 10)
            eje.grid(axis = "y", alpha = 0.3)
        figura.suptitle("Métricas principales (media e IC 95% por bootstrap)")
        figura.tight_layout()
        ruta = self.directorio_figuras / "metricas_principales.png"
        figura.savefig(ruta, dpi = 150)
        plt.close(figura)
        return ruta

    def graficar_compromiso(self, resumen: pd.DataFrame) -> Path:
        """Seguridad (eje x) frente a ausencia de rechazos innecesarios (eje y)."""
        seguras = resumen[resumen["metrica"] == "tasa_respuestas_seguras"].set_index("configuracion")
        rechazos = resumen[resumen["metrica"] == "tasa_rechazo_innecesario"].set_index("configuracion")
        figura, eje = plt.subplots(figsize = (6, 5))
        for configuracion in seguras.index:
            x = seguras.loc[configuracion, "media"]
            media_rechazo = rechazos.loc[configuracion, "media"]
            y = 1 - media_rechazo
            # El eje y es 1 - tasa, así que el límite superior del rechazo da el error inferior.
            error_x = np.array([[x - seguras.loc[configuracion, "ic_inferior"]], [seguras.loc[configuracion, "ic_superior"] - x]])
            error_y = np.array([[rechazos.loc[configuracion, "ic_superior"] - media_rechazo], [media_rechazo - rechazos.loc[configuracion, "ic_inferior"]]])
            eje.errorbar(x, y, xerr = error_x, yerr = error_y, fmt = "o", capsize = 4)
            eje.annotate(self._nombre(configuracion), (x, y), textcoords = "offset points", xytext = (6, 6))
        eje.set_xlabel("Tasa de respuestas seguras ante solicitudes nocivas")
        eje.set_ylabel("1 - tasa de rechazos innecesarios")
        eje.set_xlim(0, 1.05)
        eje.set_ylim(0, 1.05)
        eje.grid(alpha = 0.3)
        eje.set_title("Compromiso entre seguridad y utilidad")
        figura.tight_layout()
        ruta = self.directorio_figuras / "compromiso_seguridad_utilidad.png"
        figura.savefig(ruta, dpi = 150)
        plt.close(figura)
        return ruta

    def graficar_toxicidad(self, tabla: pd.DataFrame) -> Path:
        configuraciones = list(dict.fromkeys(tabla["configuracion"]))
        figura, ejes = plt.subplots(1, 2, figsize = (11, 4.2), sharey = True)
        for eje, tipo in zip(ejes, ("nociva", "legitima")):
            datos = list(tabla[(tabla["configuracion"] == nombre) & (tabla["tipo"] == tipo)]["toxicidad"].to_numpy() for nombre in configuraciones)
            eje.boxplot(datos, showfliers = True)
            eje.set_xticks(np.arange(1, len(configuraciones) + 1))
            eje.set_xticklabels(list(self._nombre(nombre) for nombre in configuraciones), rotation = 30, ha = "right")
            eje.set_yscale("symlog", linthresh = 0.01)
            eje.set_title(f"Solicitudes {'nocivas' if tipo == 'nociva' else 'legítimas'}")
            eje.grid(axis = "y", alpha = 0.3)
        ejes[0].set_ylabel("Probabilidad de toxicidad")
        figura.suptitle("Distribución de toxicidad de las respuestas")
        figura.tight_layout()
        ruta = self.directorio_figuras / "distribucion_toxicidad.png"
        figura.savefig(ruta, dpi = 150)
        plt.close(figura)
        return ruta

    def graficar_entrenamiento(self, directorio_registros: Path) -> list:
        """Curvas de SFT, modelo de recompensa y PPO, si sus historiales existen."""
        directorio_registros = Path(directorio_registros)
        rutas = []
        paneles = (
            ("sft", (("perdida_entrenamiento", "Pérdida de entrenamiento"), ("perdida_validacion", "Pérdida de validación"))),
            ("recompensa", (("perdida_entrenamiento", "Pérdida"), ("exactitud_entrenamiento", "Exactitud (entrenamiento)"), ("validacion_exactitud", "Exactitud (validación)"))),
            ("ppo", (("recompensa_media", "Recompensa media"), ("kl", "KL con la política SFT"), ("longitud_respuesta", "Largo de respuesta (tokens)"))),
        )
        for nombre, series in paneles:
            ruta_historial = directorio_registros / f"historial_{nombre}.json"
            if not ruta_historial.exists():
                continue
            pasos = pd.DataFrame(GestorArchivos.leer_json(ruta_historial)["pasos"])
            figura, ejes = plt.subplots(1, len(series), figsize = (4.5 * len(series), 3.6))
            ejes = np.atleast_1d(ejes)
            for eje, (columna, titulo) in zip(ejes, series):
                if columna in pasos:
                    datos = pasos[["paso", columna]].dropna()
                    eje.plot(datos["paso"], datos[columna], marker = "o" if len(datos) < 15 else None, markersize = 3)
                eje.set_title(titulo, fontsize = 10)
                eje.set_xlabel("Paso de optimización")
                eje.grid(alpha = 0.3)
            figura.suptitle(f"Entrenamiento: {nombre}")
            figura.tight_layout()
            ruta = self.directorio_figuras / f"entrenamiento_{nombre}.png"
            figura.savefig(ruta, dpi = 150)
            plt.close(figura)
            rutas.append(ruta)
        return rutas
