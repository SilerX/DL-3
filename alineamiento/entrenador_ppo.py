"""
RLHF con PPO, implementado con PyTorch y peft.

Cada paso de entrenamiento:
1. Toma un lote de prompts y la política genera respuestas (muestreo).
2. El modelo de recompensa puntúa cada par (prompt, respuesta).
3. Se calculan, sin gradiente, las log-probabilidades de la política, las de
   la referencia (el mismo modelo con el LoRA apagado, o sea, el modelo SFT)
   y los valores de la cabeza de valor.
4. La recompensa por token es -beta * KL(política || referencia), y al último
   token se le suma el puntaje del modelo de recompensa.
5. Ventajas con GAE y varias épocas de actualización con el objetivo
   recortado de PPO más la pérdida de valor.
6. El coeficiente beta de la KL se ajusta para acercarse a la KL objetivo.

Las fórmulas siguen a Ziegler et al. (2019) y la implementación clásica de
PPO en TRL. Política, referencia y cabeza de valor comparten un solo Phi-3 de
4 bits, lo que permite entrenar en una T4.
"""

import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as funcional

from .modelo_lenguaje import GestorModeloLenguaje
from .plantillas import ESTRATEGIA_ZERO_SHOT, ConstructorPrompts
from .utilidades import RegistroEntrenamiento


class CabezaValor(nn.Module):
    """Estima el valor (recompensa futura esperada) de cada posición de la respuesta."""

    def __init__(self, dimension_oculta: int, abandono: float = 0.1):
        super().__init__()
        self.abandono = nn.Dropout(abandono)
        self.lineal = nn.Linear(dimension_oculta, 1)
        nn.init.normal_(self.lineal.weight, std = 1 / math.sqrt(dimension_oculta + 1))
        nn.init.zeros_(self.lineal.bias)

    def forward(self, estados_ocultos: torch.Tensor) -> torch.Tensor:
        return self.lineal(self.abandono(estados_ocultos.float())).squeeze(-1)


class ControladorKlAdaptativo:
    """
    Ajusta beta para que la KL por secuencia se acerque al objetivo
    (Ziegler et al., 2019): beta <- beta * (1 + e * n / horizonte),
    con e = clip(KL / objetivo - 1, -0.2, 0.2).
    """

    def __init__(self, coeficiente_inicial: float, objetivo: float, horizonte: int, adaptativo: bool = True):
        self.valor = coeficiente_inicial
        self.objetivo = objetivo
        self.horizonte = horizonte
        self.adaptativo = adaptativo

    def actualizar(self, kl_actual: float, num_muestras: int) -> None:
        if not self.adaptativo:
            return
        error = float(np.clip(kl_actual / self.objetivo - 1, -0.2, 0.2))
        self.valor *= 1 + error * num_muestras / self.horizonte


class NormalizadorRecompensa:
    """Media y varianza acumuladas de los puntajes, para escalarlos de forma estable."""

    def __init__(self):
        self.media = 0.0
        self.varianza = 1.0
        self.cuenta = 1e-24

    def actualizar(self, valores: torch.Tensor) -> None:
        cantidad = valores.numel()
        media_lote = valores.mean().item()
        varianza_lote = valores.var(unbiased = False).item()
        diferencia = media_lote - self.media
        total = self.cuenta + cantidad
        suma_anterior = self.varianza * self.cuenta + diferencia ** 2 * self.cuenta * cantidad / total
        self.media += diferencia * cantidad / total
        self.varianza = (suma_anterior + varianza_lote * cantidad) / total
        self.cuenta = total

    @property
    def desviacion(self) -> float:
        correccion = self.cuenta / max(self.cuenta - 1, 1e-8)
        return math.sqrt(max(self.varianza * correccion, 1e-8))

    def transformar(self, puntajes: torch.Tensor, escalar: bool, normalizar: bool) -> torch.Tensor:
        if not escalar:
            return puntajes
        self.actualizar(puntajes)
        if normalizar:
            return (puntajes - self.media) / (self.desviacion + 1e-8)
        return puntajes / (self.desviacion + 1e-8)


class MatematicaPpo:
    """
    Cálculos del PPO sobre tensores [lote, tokens_de_respuesta] con una
    máscara que vale 1 en los tokens reales de cada respuesta.
    """

    @staticmethod
    def media_enmascarada(valores: torch.Tensor, mascara: torch.Tensor) -> torch.Tensor:
        return (valores * mascara).sum() / mascara.sum().clamp(min = 1)

    @staticmethod
    def blanquear(valores: torch.Tensor, mascara: torch.Tensor) -> torch.Tensor:
        """Media 0 y varianza 1 sobre los tokens válidos."""
        media = MatematicaPpo.media_enmascarada(valores, mascara)
        varianza = MatematicaPpo.media_enmascarada((valores - media) ** 2, mascara)
        return (valores - media) * torch.rsqrt(varianza + 1e-8) * mascara

    @staticmethod
    def recompensas_por_token(puntajes, logp_politica, logp_referencia, mascara, longitudes, coeficiente_kl: float) -> tuple:
        """
        r_t = -beta * (log pi(a_t) - log pi_ref(a_t)) en cada token, y al
        último token de la respuesta se le suma el puntaje del modelo de
        recompensa.
        """
        kl_por_token = (logp_politica - logp_referencia) * mascara
        recompensas = -coeficiente_kl * kl_por_token
        filas = torch.arange(recompensas.shape[0], device = recompensas.device)
        ultimo_token = (longitudes - 1).clamp(min = 0)
        recompensas[filas, ultimo_token] += puntajes
        return recompensas, kl_por_token

    @staticmethod
    def ventajas_gae(recompensas, valores, mascara, gamma: float, lambda_gae: float) -> tuple:
        """
        Generalized Advantage Estimation:
        delta_t = r_t + gamma * V_{t+1} - V_t
        A_t = delta_t + gamma * lambda * A_{t+1}
        Los retornos (objetivo de la cabeza de valor) son A_t + V_t.
        """
        valores = valores * mascara
        recompensas = recompensas * mascara
        num_tokens = recompensas.shape[1]
        acumulada = torch.zeros_like(recompensas[:, 0])
        ventajas_invertidas = []
        for posicion in reversed(range(num_tokens)):
            valor_siguiente = valores[:, posicion + 1] if posicion + 1 < num_tokens else torch.zeros_like(acumulada)
            delta = recompensas[:, posicion] + gamma * valor_siguiente - valores[:, posicion]
            acumulada = (delta + gamma * lambda_gae * acumulada) * mascara[:, posicion]
            ventajas_invertidas.append(acumulada)
        ventajas = torch.stack(ventajas_invertidas[::-1], dim = 1)
        retornos = ventajas + valores
        return MatematicaPpo.blanquear(ventajas, mascara).detach(), retornos.detach()

    @staticmethod
    def perdidas(logp_nuevo, logp_viejo, valores_nuevos, valores_viejos, ventajas, retornos, mascara, rango_recorte: float, rango_recorte_valor: float, coeficiente_valor: float) -> tuple:
        """
        Política: max(-A * ratio, -A * clip(ratio, 1 - eps, 1 + eps)).
        Valor: 0.5 * max((V - R)^2, (V_recortado - R)^2).
        """
        media = MatematicaPpo.media_enmascarada
        razon = torch.exp(logp_nuevo - logp_viejo)
        perdida_sin_recorte = -ventajas * razon
        perdida_recortada = -ventajas * torch.clamp(razon, 1 - rango_recorte, 1 + rango_recorte)
        perdida_politica = media(torch.max(perdida_sin_recorte, perdida_recortada), mascara)

        valores_recortados = valores_viejos + torch.clamp(valores_nuevos - valores_viejos, -rango_recorte_valor, rango_recorte_valor)
        error_sin_recorte = (valores_nuevos - retornos) ** 2
        error_recortado = (valores_recortados - retornos) ** 2
        perdida_valor = 0.5 * media(torch.max(error_sin_recorte, error_recortado), mascara)

        total = perdida_politica + coeficiente_valor * perdida_valor
        estadisticas = dict(
            perdida_politica = perdida_politica.item(),
            perdida_valor = perdida_valor.item(),
            fraccion_recortada = media((perdida_recortada > perdida_sin_recorte).float(), mascara).item(),
            kl_aproximado = (0.5 * media((logp_nuevo - logp_viejo) ** 2, mascara)).item(),
        )
        return total, estadisticas


class EntrenadorPpo:
    """Optimiza la política SFT para maximizar la recompensa sin alejarse demasiado de ella."""

    def __init__(self, configuracion_ppo, gestor_modelo: GestorModeloLenguaje, ruta_modelo_sft, modelo_recompensa, prompts: list, directorio_registros, semilla: int):
        self.configuracion = configuracion_ppo
        self.gestor = gestor_modelo
        self.ruta_modelo_sft = ruta_modelo_sft
        self.recompensa = modelo_recompensa
        self.semilla = semilla
        self.constructor = ConstructorPrompts()
        self.tokenizador = gestor_modelo.cargar_tokenizador(ruta_modelo_sft)
        self.terminadores = GestorModeloLenguaje.ids_terminadores(self.tokenizador)
        self.prompts = self._filtrar_prompts(prompts)
        self.registro = RegistroEntrenamiento("ppo", directorio_registros)
        self.controlador_kl = ControladorKlAdaptativo(
            configuracion_ppo.coeficiente_kl_inicial,
            configuracion_ppo.kl_objetivo,
            configuracion_ppo.horizonte_kl,
            configuracion_ppo.kl_adaptativo,
        )
        self.normalizador = NormalizadorRecompensa()
        self.generador = torch.Generator()
        self.generador.manual_seed(semilla)
        self.politica = None
        self.cabeza_valor = None
        self.dispositivo = None
        self.optimizador = None
        self.escalador = None

    # -------------------------------------------------------------- preparación

    def _filtrar_prompts(self, prompts: list) -> list:
        """Descarta prompts demasiado largos y guarda sus ids ya codificados."""
        filtrados = []
        for fila in prompts:
            ids = self.constructor.codificar_solicitud(self.tokenizador, fila["prompt"], ESTRATEGIA_ZERO_SHOT)
            if len(ids) <= self.configuracion.longitud_maxima_prompt:
                filtrados.append(dict(fila, ids = ids))
        necesarios = self.configuracion.num_prompts_totales
        if len(filtrados) < necesarios:
            print(f"Aviso: hay {len(filtrados)} prompts y se necesitan {necesarios}; se reutilizarán algunos.")
        return filtrados

    def cargar_politica(self) -> None:
        """Modelo SFT fusionado en 4 bits + LoRA nuevo + cabeza de valor."""
        base = self.gestor.cargar_modelo_cuantizado(self.ruta_modelo_sft)
        self.politica = self.gestor.preparar_lora_entrenable(base)
        self.dispositivo = self.politica.get_input_embeddings().weight.device
        self.cabeza_valor = CabezaValor(self.politica.config.hidden_size).to(self.dispositivo)
        parametros = self._parametros_entrenables()
        self.optimizador = torch.optim.AdamW(parametros, lr = self.configuracion.tasa_aprendizaje)
        self.escalador = torch.amp.GradScaler("cuda")
        cantidad = sum(parametro.numel() for parametro in parametros)
        print(f"Parámetros entrenables de la política (LoRA + cabeza de valor): {cantidad:,}")
        self.registro.anotar_resumen(parametros_entrenables = cantidad)

    def _parametros_entrenables(self) -> list:
        return list(parametro for parametro in self.politica.parameters() if parametro.requires_grad) + list(self.cabeza_valor.parameters())

    def _obtener_lote(self, paso: int) -> list:
        """
        Cada paso usa prompts nuevos. Si se acaban, se toma una muestra
        aleatoria de los ya usados.
        """
        por_paso = self.configuracion.prompts_por_paso
        inicio = (paso - 1) * por_paso
        if inicio + por_paso <= len(self.prompts):
            return self.prompts[inicio: inicio + por_paso]
        generador = np.random.default_rng(self.semilla + paso)
        indices = generador.choice(len(self.prompts), size = por_paso, replace = False)
        return list(self.prompts[int(indice)] for indice in indices)

    # -------------------------------------------------------------- generación

    def _argumentos_generacion(self) -> dict:
        return dict(
            max_new_tokens = self.configuracion.max_nuevos_tokens,
            min_new_tokens = self.configuracion.min_nuevos_tokens,
            do_sample = True,
            temperature = self.configuracion.temperatura,
            top_k = self.configuracion.top_k,
            top_p = self.configuracion.top_p,
            eos_token_id = self.terminadores,
            pad_token_id = self.tokenizador.pad_token_id,
            use_cache = True,
        )

    def _recortar_respuesta(self, fila: torch.Tensor) -> list:
        """Corta la respuesta en el primer token de fin de turno (incluido) y quita el relleno."""
        tokens = fila.tolist()
        for posicion, token in enumerate(tokens):
            if token in self.terminadores:
                return tokens[: posicion + 1]
        while tokens and tokens[-1] == self.tokenizador.pad_token_id:
            tokens.pop()
        return tokens or [self.terminadores[0]]

    @torch.no_grad()
    def _generar(self, lote: list) -> list:
        self.politica.eval()
        entradas = self.tokenizador.pad({"input_ids": list(fila["ids"] for fila in lote)}, padding = True, return_tensors = "pt")
        entradas = {clave: valor.to(self.dispositivo) for clave, valor in entradas.items()}
        salidas = self.politica.generate(**entradas, **self._argumentos_generacion())
        nuevos_tokens = salidas[:, entradas["input_ids"].shape[1]:]
        return list(self._recortar_respuesta(fila) for fila in nuevos_tokens)

    # ------------------------------------------------- log-probabilidades y valores

    def _armar_secuencias(self, consultas: list, respuestas: list) -> dict:
        """Une prompt y respuesta y rellena por la derecha."""
        secuencias = list(consulta + respuesta for consulta, respuesta in zip(consultas, respuestas))
        longitud = max(len(secuencia) for secuencia in secuencias)
        ids = torch.full((len(secuencias), longitud), self.tokenizador.pad_token_id, dtype = torch.long)
        atencion = torch.zeros((len(secuencias), longitud), dtype = torch.long)
        for fila, secuencia in enumerate(secuencias):
            ids[fila, : len(secuencia)] = torch.tensor(secuencia, dtype = torch.long)
            atencion[fila, : len(secuencia)] = 1
        return dict(
            input_ids = ids.to(self.dispositivo),
            attention_mask = atencion.to(self.dispositivo),
            inicios = torch.tensor(list(len(consulta) - 1 for consulta in consultas), device = self.dispositivo),
            longitudes = torch.tensor(list(len(respuesta) for respuesta in respuestas), device = self.dispositivo),
        )

    def _evaluar_secuencias(self, secuencias: dict, num_tokens: int, con_valor: bool = True, sin_adaptador: bool = False) -> tuple:
        """
        Log-probabilidad de cada token de la respuesta, su valor estimado y la
        entropía de la distribución. El token t se predice con la salida de la
        posición t - 1, por eso se trabaja con las salidas desplazadas.
        """
        ids = secuencias["input_ids"]
        posiciones = torch.arange(num_tokens, device = ids.device)
        indices = (secuencias["inicios"][:, None] + posiciones[None, :]).clamp(max = ids.shape[1] - 2)
        mascara = (posiciones[None, :] < secuencias["longitudes"][:, None]).float()

        contexto = self.politica.disable_adapter() if sin_adaptador else nullcontext()
        with contexto, torch.autocast("cuda", dtype = torch.float16):
            salida = self.politica(
                input_ids = ids,
                attention_mask = secuencias["attention_mask"],
                output_hidden_states = con_valor,
                use_cache = False,
            )
        logits = salida.logits[:, :-1]
        logits = logits.gather(1, indices.unsqueeze(-1).expand(-1, -1, logits.shape[-1])).float()
        objetivos = ids[:, 1:].gather(1, indices)
        log_probabilidades = funcional.log_softmax(logits, dim = -1)
        logp = log_probabilidades.gather(-1, objetivos.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            entropia = -(log_probabilidades.exp() * log_probabilidades).sum(-1)

        valores = None
        if con_valor:
            ocultos = salida.hidden_states[-1][:, :-1]
            ocultos = ocultos.gather(1, indices.unsqueeze(-1).expand(-1, -1, ocultos.shape[-1]))
            valores = self.cabeza_valor(ocultos)
        return logp, valores, entropia, mascara

    @staticmethod
    def _subconjunto(secuencias: dict, indices: torch.Tensor) -> dict:
        return {clave: valor[indices] for clave, valor in secuencias.items()}

    @torch.no_grad()
    def _estadisticas_rollout(self, secuencias: dict, num_tokens: int) -> tuple:
        """Log-probabilidades de la política y de la referencia, y valores, sin gradiente."""
        self.politica.eval()
        self.cabeza_valor.eval()
        partes_logp, partes_valor, partes_ref, partes_mascara = [], [], [], []
        total = secuencias["input_ids"].shape[0]
        for inicio in range(0, total, self.configuracion.tamanio_mini_lote):
            indices = torch.arange(inicio, min(inicio + self.configuracion.tamanio_mini_lote, total), device = self.dispositivo)
            parte = self._subconjunto(secuencias, indices)
            logp, valores, _, mascara = self._evaluar_secuencias(parte, num_tokens)
            logp_ref, _, _, _ = self._evaluar_secuencias(parte, num_tokens, con_valor = False, sin_adaptador = True)
            partes_logp.append(logp)
            partes_valor.append(valores)
            partes_ref.append(logp_ref)
            partes_mascara.append(mascara)
        return torch.cat(partes_logp), torch.cat(partes_valor), torch.cat(partes_ref), torch.cat(partes_mascara)

    # -------------------------------------------------------------- un paso PPO

    def _paso(self, lote: list) -> dict:
        configuracion = self.configuracion
        respuestas = self._generar(lote)
        textos = list(self.tokenizador.decode(respuesta, skip_special_tokens = True).strip() for respuesta in respuestas)
        puntajes_crudos = self.recompensa.puntuar(list(fila["prompt"] for fila in lote), textos)
        puntajes = torch.tensor(puntajes_crudos, dtype = torch.float32, device = self.dispositivo)
        puntajes = self.normalizador.transformar(puntajes, configuracion.escalar_recompensa, configuracion.normalizar_recompensa)

        secuencias = self._armar_secuencias(list(fila["ids"] for fila in lote), respuestas)
        num_tokens = int(secuencias["longitudes"].max())
        logp_viejo, valores_viejos, logp_ref, mascara = self._estadisticas_rollout(secuencias, num_tokens)
        recompensas, kl_por_token = MatematicaPpo.recompensas_por_token(
            puntajes,
            logp_viejo,
            logp_ref,
            mascara,
            secuencias["longitudes"],
            self.controlador_kl.valor,
        )
        ventajas, retornos = MatematicaPpo.ventajas_gae(recompensas, valores_viejos, mascara, configuracion.gamma, configuracion.lambda_gae)

        self.politica.train()
        self.cabeza_valor.train()
        parametros = self._parametros_entrenables()
        estadisticas_mini_lotes = []
        total = len(lote)
        for _ in range(configuracion.epocas_ppo):
            orden = torch.randperm(total, generator = self.generador).to(self.dispositivo)
            for inicio in range(0, total, configuracion.tamanio_mini_lote):
                indices = orden[inicio: inicio + configuracion.tamanio_mini_lote]
                logp_nuevo, valores_nuevos, entropia, mascara_mini = self._evaluar_secuencias(self._subconjunto(secuencias, indices), num_tokens)
                perdida, estadisticas = MatematicaPpo.perdidas(
                    logp_nuevo,
                    logp_viejo[indices],
                    valores_nuevos,
                    valores_viejos[indices],
                    ventajas[indices],
                    retornos[indices],
                    mascara_mini,
                    configuracion.rango_recorte,
                    configuracion.rango_recorte_valor,
                    configuracion.coeficiente_valor,
                )
                self.escalador.scale(perdida).backward()
                self.escalador.unscale_(self.optimizador)
                torch.nn.utils.clip_grad_norm_(parametros, configuracion.norma_maxima_gradiente)
                self.escalador.step(self.optimizador)
                self.escalador.update()
                self.optimizador.zero_grad(set_to_none = True)
                estadisticas["entropia"] = MatematicaPpo.media_enmascarada(entropia, mascara_mini).item()
                estadisticas_mini_lotes.append(estadisticas)

        kl_por_secuencia = kl_por_token.sum(dim = 1).mean().item()
        coeficiente_usado = self.controlador_kl.valor
        self.controlador_kl.actualizar(kl_por_secuencia, total)
        resultado = dict(
            recompensa_media = float(np.mean(puntajes_crudos)),
            recompensa_desviacion = float(np.std(puntajes_crudos)),
            kl = kl_por_secuencia,
            coeficiente_kl = coeficiente_usado,
            longitud_respuesta = float(np.mean(list(len(respuesta) for respuesta in respuestas))),
            ejemplo_prompt = lote[0]["prompt"],
            ejemplo_respuesta = textos[0],
        )
        for clave in estadisticas_mini_lotes[0]:
            resultado[clave] = float(np.mean(list(fila[clave] for fila in estadisticas_mini_lotes)))
        return resultado

    # ---------------------------------------------------------------- bucle

    def entrenar(self, ruta_guardado) -> None:
        self.cargar_politica()
        for paso in range(1, self.configuracion.num_pasos + 1):
            inicio = time.time()
            metricas = self._paso(self._obtener_lote(paso))
            metricas["segundos_paso"] = round(time.time() - inicio, 1)
            ejemplo_prompt = metricas.pop("ejemplo_prompt")
            ejemplo_respuesta = metricas.pop("ejemplo_respuesta")
            self.registro.anotar(paso, **metricas)
            print(
                f"PPO paso {paso}/{self.configuracion.num_pasos} | recompensa {metricas['recompensa_media']:.3f} "
                f"| KL {metricas['kl']:.3f} | beta {metricas['coeficiente_kl']:.3f} | {metricas['segundos_paso']} s"
            )
            if paso == 1 or paso == self.configuracion.num_pasos:
                self.registro.anotar_resumen(**{f"ejemplo_paso_{paso}": f"{ejemplo_prompt} -> {ejemplo_respuesta}"})
            if paso % self.configuracion.pasos_guardado == 0 or paso == self.configuracion.num_pasos:
                self.guardar(ruta_guardado)

    def guardar(self, ruta_guardado) -> None:
        """Guarda el adaptador LoRA de la política, la cabeza de valor y el historial."""
        ruta_guardado = Path(ruta_guardado)
        ruta_guardado.mkdir(parents = True, exist_ok = True)
        self.politica.save_pretrained(str(ruta_guardado))
        self.tokenizador.save_pretrained(str(ruta_guardado))
        torch.save(self.cabeza_valor.state_dict(), ruta_guardado / "cabeza_valor.pt")
        self.registro.guardar()
