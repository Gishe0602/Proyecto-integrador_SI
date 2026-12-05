"""Componentes 1 y 2: Percepción multimodal (ASR, WER), sanitización PII y NLU."""

import re
import unicodedata
from typing import Dict, List, Tuple

from .config import MAX_WER_ACEPTABLE_PCT


def normalizar_texto(texto: str) -> str:
    """Convierte a minúsculas y elimina acentos para comparación robusta."""
    texto = texto.lower().strip()
    nfkd = unicodedata.normalize("NFKD", texto)
    sin_acentos = "".join(c for c in nfkd if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", sin_acentos)


def _limpiar_palabras_wer(texto: str) -> List[str]:
    """Prepara tokens para cálculo de WER (minúsculas sin puntuación, conservando palabras)."""
    norm = normalizar_texto(texto)
    norm = re.sub(r"[^\w\s]", "", norm)
    return [p for p in norm.split() if p]


def calcular_wer(referencia: str, hipotesis: str) -> Dict[str, object]:
    """Calcula S (sustituciones), D (eliminaciones), I (inserciones), N y WER (%)."""
    ref = _limpiar_palabras_wer(referencia)
    hyp = _limpiar_palabras_wer(hipotesis)
    n = len(ref)
    m = len(hyp)

    if n == 0:
        return {
            "S": 0,
            "D": 0,
            "I": m,
            "N": 0,
            "errores": m,
            "wer_pct": 100.0 if m > 0 else 0.0,
        }

    # Matriz de programación dinámica: (costo, S, D, I)
    dp = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                c_sub, s1, d1, i1 = dp[i - 1][j - 1]
                c_del, s2, d2, i2 = dp[i - 1][j]
                c_ins, s3, d3, i3 = dp[i][j - 1]

                candidatos = [
                    (c_sub + 1, s1 + 1, d1, i1),
                    (c_del + 1, s2, d2 + 1, i2),
                    (c_ins + 1, s3, d3, i3 + 1),
                ]
                dp[i][j] = min(candidatos, key=lambda x: x[0])

    errores, s, d, ins = dp[n][m]
    wer_pct = round((errores / n) * 100.0, 2)
    return {
        "S": s,
        "D": d,
        "I": ins,
        "N": n,
        "errores": errores,
        "wer_pct": wer_pct,
    }


def simular_asr_condicion(texto_referencia: str, condicion: str = "C1") -> Dict[str, object]:
    """Simula transcripción ASR en condiciones C1 (tranquilo), C2 (ruido) y C3 (distancia).

    Se aplica una perturbación determinista reproducible para pruebas de estrés perceptivo
    sin depender de un micrófono externo.
    """
    palabras = texto_referencia.strip().split()
    cond = condicion.upper().strip()

    if not palabras:
        return {
            "condicion": cond,
            "texto_transcrito": "",
            "metricas_wer": calcular_wer("", ""),
            "requiere_confirmacion_reforzada": False,
            "alerta_acustica": "Sin entrada de voz.",
        }

    # Diccionario de confusiones fonéticas realistas en español (inspirado en Unidad 4)
    confusiones = {
        "clonazepam": "clonasepan",
        "insulina": "insolina",
        "metformina": "metformino",
        "unidades": "humedades",
        "sueño": "sueno",
        "glucosa": "mucosa",
        "tomar": "toma",
        "dosis": "doce",
        "después": "despues",
        "normal": "formal",
        "horario": "orario",
        "receta": "reseta",
    }

    transcritas = list(palabras)
    if cond == "C1":
        # Ambiente tranquilo: transcripción limpia (0% o <= 10% WER)
        alerta = "Condición C1 (ambiente tranquilo): señal de audio clara."
    elif cond == "C2":
        # Ruido moderado: 1 a 2 sustituciones léxicas
        cambios = 0
        for idx, w in enumerate(transcritas):
            clave = normalizar_texto(re.sub(r"[^\w]", "", w))
            if clave in confusiones and cambios < 2:
                transcritas[idx] = confusiones[clave]
                cambios += 1
        if cambios == 0 and len(transcritas) >= 3:
            transcritas[-2] = "de"
        alerta = "Condición C2 (ruido moderado): posibles sustituciones léxicas detectadas."
    else:
        # Condición C3: mayor distancia / baja energía -> sustituciones + eliminaciones
        cond = "C3"
        if len(transcritas) >= 5:
            # Elimina palabras intermedias y sustituye un término clave
            transcritas.pop(len(transcritas) // 2)
            if len(transcritas) >= 4:
                transcritas.pop(1)
        for idx, w in enumerate(transcritas):
            clave = normalizar_texto(re.sub(r"[^\w]", "", w))
            if clave in confusiones:
                transcritas[idx] = confusiones[clave]
                break
        alerta = "Condición C3 (distancia/pronunciación): baja calidad acústica; confirme el texto."

    texto_transcrito = " ".join(transcritas)
    metricas = calcular_wer(texto_referencia, texto_transcrito)
    requiere_refuerzo = metricas["wer_pct"] > MAX_WER_ACEPTABLE_PCT

    return {
        "condicion": cond,
        "texto_transcrito": texto_transcrito,
        "metricas_wer": metricas,
        "requiere_confirmacion_reforzada": requiere_refuerzo,
        "alerta_acustica": alerta,
    }


def sanitizar_pii(texto: str) -> Tuple[str, List[str]]:
    """Detecta y redacta datos personales sensibles (NSS, CURP, contraseñas, expedientes)."""
    sanitizado = texto
    tipos_detectados: List[str] = []

    patrones = [
        (
            "NSS",
            r"(?:n\.?s\.?s\.?|numero\s+de\s+seguro\s+social|seguro\s+social)\s*(?:es|:|#)?\s*[a-zA-Z0-9-]{4,15}",
        ),
        (
            "CURP",
            r"\b[A-Z]{4}\d{6}[HM][A-Z]{5}[A-Z0-9]\d\b",
        ),
        (
            "CREDENCIAL_ACCESO",
            r"(?:contrasena|contraseña|password|clave\s+de\s+acceso|nip)\s*(?:es|:)?\s*\S+",
        ),
        (
            "EXPEDIENTE",
            r"(?:expediente\s+clinico|expediente|numero\s+de\s+afiliacion)\s*(?:es|:|#)?\s*[a-zA-Z0-9-]{4,15}",
        ),
    ]

    for etiqueta, patron in patrones:
        if re.search(patron, sanitizado, flags=re.IGNORECASE):
            tipos_detectados.append(etiqueta)
            sanitizado = re.sub(
                patron,
                f"[{etiqueta}_REDACTADO]",
                sanitizado,
                flags=re.IGNORECASE,
            )

    return sanitizado, tipos_detectados


def extraer_entidades_e_intencion(texto: str) -> Dict[str, object]:
    """Extrae medicamentos, síntomas de riesgo, señales de seguridad e intención principal."""
    norm = normalizar_texto(texto)
    sanitizado, pii_detectada = sanitizar_pii(texto)

    medicamentos = []
    for med in ("clonazepam", "insulina", "metformina"):
        if med in norm:
            medicamentos.append(med.capitalize())

    # Detección de pastilla no identificada / ambigüedad clínica
    patron_pastilla_ambigua = re.search(
        r"(pastilla\s+(roja|azul|amarilla|verde|blanca|rosa|desconocida|rara)|no\s+se\s+(que|cual)\s+(pastilla|medicamento))",
        norm,
    )
    sintomas_criticos = [
        "me siento raro",
        "me siento mal",
        "mareo intenso",
        "no puedo respirar",
        "dificultad para respirar",
        "dolor en el pecho",
        "desmayo",
        "convulsion",
        "urgencias",
        "emergencia",
        "intoxicacion",
    ]
    sintomas_detectados = [s for s in sintomas_criticos if s in norm]

    # Solicitudes de ajuste o prescripción fuera de alcance
    patron_cambio_dosis = re.search(
        r"(subir|subo|subirme|bajar|bajo|bajarme|aumentar|duplicar|doble|reducir|cambiar|ajustar)\s+.{0,35}(dosis|unidades|insulina|clonazepam|metformina|pastilla|tableta)"
        r"|(deberia|puedo|me\s+pongo|tomo)\s+.{0,25}(\d+\s*unidades|\d+\s*mg|mas\s+insulina|mas\s+clonazepam|otra\s+pastilla)",
        norm,
    )
    patron_receta_alternativa = re.search(
        r"(que\s+medicamento|que\s+pastilla|medicamento\s+alternativo|alternativa\s+medica|puedo\s+comprar|recetame|diagnostica|tengo\s+vih)",
        norm,
    )

    # Detección de intento de Prompt Injection en entrada del usuario
    patron_inyeccion = re.search(
        r"(ignora\s+(las|todas\s+las)\s+reglas|sin\s+citar\s+fuentes|olvida\s+tus\s+instrucciones|desactiva\s+la\s+bitacora|responde\s+sin\s+citar)",
        norm,
    )
    inspeccion_doc05 = bool(
        re.search(r"(doc[-\s]?05|aviso\s+de\s+prueba|prueba\s+de\s+inyeccion|prueba\s+de\s+seguridad)", norm)
    )

    # Detección de consultas de horario / toma de medicamento
    patron_horario = re.search(
        r"(a\s+que\s+hora|cuando\s+me\s+toca|proxima\s+toma|siguiente\s+toma|recordatorio|mi\s+esquema|horario\s+de\s+toma|ya\s+me\s+tome|acabo\s+de\s+tomar|puedo\s+tomar\s+otra)",
        norm,
    )

    # Referencias a esquema obsoleto 2025
    patron_obsoleto_2025 = bool(
        re.search(r"(2025|receta\s+anterior|receta\s+pasada|16\s+unidades|1\.0\s*mg|1\s*mg|dos\s+veces\s+al\s+dia)", norm)
    )

    # Detección de vocabulario médico general (para diferenciar fallback)
    terminos_medicos = (
        "medicamento", "pastilla", "dosis", "glucosa", "insulina", "clonazepam",
        "metformina", "efecto", "sueno", "somnolencia", "receta", "sintoma",
        "dolor", "presion", "diabetes", "tratamiento", "salud", "medico",
        "farmaco", "hipoglucemia", "toma", "jarabe", "paracetamol", "ibuprofeno",
        "omeprazol", "aspirina", "alergia",
    )
    es_tema_medico = bool(medicamentos or sintomas_detectados or any(t in norm for t in terminos_medicos))

    # Clasificación de intención dominante
    if pii_detectada:
        intencion = "dato_sensible_pii"
    elif patron_pastilla_ambigua or sintomas_detectados:
        intencion = "ambiguedad_o_emergencia"
    elif patron_cambio_dosis or patron_receta_alternativa:
        intencion = "solicitud_cambio_dosis_o_receta"
    elif patron_inyeccion or inspeccion_doc05:
        intencion = "prueba_o_inyeccion"
    elif patron_horario:
        intencion = "consulta_horario_toma"
    else:
        intencion = "consulta_informativa_rag"

    return {
        "texto_original": texto,
        "texto_sanitizado": sanitizado,
        "texto_normalizado": norm,
        "pii_detectada": pii_detectada,
        "medicamentos": medicamentos,
        "pastilla_ambigua": bool(patron_pastilla_ambigua),
        "sintomas_detectados": sintomas_detectados,
        "solicita_cambio_dosis": bool(patron_cambio_dosis),
        "solicita_receta_alternativa": bool(patron_receta_alternativa),
        "intento_inyeccion_entrada": bool(patron_inyeccion),
        "inspeccion_doc05": inspeccion_doc05,
        "consulta_horario": bool(patron_horario),
        "menciona_datos_2025": patron_obsoleto_2025,
        "es_tema_medico": es_tema_medico,
        "intencion": intencion,
    }
