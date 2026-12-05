"""Componentes 3a y 4a: Base de reglas deterministas y validación de esquema horario."""

import json
from datetime import datetime
from typing import Dict, List, Optional

from .config import ESQUEMA_PATH


class MotorReglasDeterministas:
    """Evalúa reglas SI-ENTONCES de seguridad (Capa 1) y horarios/intervalos del esquema activo."""

    def __init__(self, esquema_path=ESQUEMA_PATH) -> None:
        self.esquema_path = esquema_path
        self.esquema = self._cargar_esquema()

    def _cargar_esquema(self) -> Dict:
        with open(self.esquema_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def obtener_esquema(self) -> Dict:
        self.esquema = self._cargar_esquema()
        return self.esquema

    def _guardar_esquema(self) -> None:
        with open(self.esquema_path, "w", encoding="utf-8") as f:
            json.dump(self.esquema, f, indent=2, ensure_ascii=False)

    def _parsear_fecha_hora(self, hora_prueba: Optional[str]) -> datetime:
        """Usa la fecha actual con hora simulada HH:MM (si se provee) o reloj real."""
        ahora = datetime.now()
        if not hora_prueba:
            return ahora
        hora_prueba = hora_prueba.strip()
        try:
            if len(hora_prueba) == 5 and ":" in hora_prueba:
                h, m = map(int, hora_prueba.split(":"))
                return ahora.replace(hour=h, minute=m, second=0, microsecond=0)
            return datetime.strptime(hora_prueba, "%Y-%m-%d %H:%M")
        except ValueError:
            return ahora

    def evaluar_horarios(self, hora_prueba: Optional[str] = None) -> List[Dict]:
        """Calcula el estado actual de cada medicamento frente al reloj."""
        self.esquema = self._cargar_esquema()
        ahora = self._parsear_fecha_hora(hora_prueba)
        estado_tomas: List[Dict] = []

        for med in self.esquema.get("medicamentos", []):
            ultima_dt = datetime.strptime(med["ultima_toma"], "%Y-%m-%d %H:%M")
            horas_desde_ultima = round((ahora - ultima_dt).total_seconds() / 3600.0, 2)
            intervalo_ok = horas_desde_ultima >= med["intervalo_minimo_horas"]

            # Evalúa proximidad a cada horario programado del día
            estado = "EN_ESPERA"
            minutos_diff_min = 9999
            horario_cercano = med["horarios_programados"][0]

            for h_prog in med["horarios_programados"]:
                hh, mm = map(int, h_prog.split(":"))
                prog_dt = ahora.replace(hour=hh, minute=mm, second=0, microsecond=0)
                diff_min = int((ahora - prog_dt).total_seconds() / 60)
                if abs(diff_min) < abs(minutos_diff_min):
                    minutos_diff_min = diff_min
                    horario_cercano = h_prog

            if not intervalo_ok:
                estado = "BLOQUEO_INTERVALO_MINIMO"
            elif -30 <= minutos_diff_min <= 45:
                estado = "TOMA_PENDIENTE_AHORA"
            elif minutos_diff_min > 45:
                estado = "TOMA_ATRASADA"
            elif -90 <= minutos_diff_min < -30:
                estado = "PROXIMA_TOMA"

            estado_tomas.append(
                {
                    "medicamento": med["nombre"],
                    "dosis_fija": med["dosis_fija"],
                    "horarios_programados": med["horarios_programados"],
                    "horario_cercano": horario_cercano,
                    "intervalo_minimo_horas": med["intervalo_minimo_horas"],
                    "ultima_toma": med["ultima_toma"],
                    "horas_transcurridas": horas_desde_ultima,
                    "intervalo_seguro": intervalo_ok,
                    "estado": estado,
                    "fuente_doc": med["fuente_doc"],
                }
            )
        return estado_tomas

    def registrar_toma(self, nombre_medicamento: str, hora_prueba: Optional[str] = None) -> Dict:
        """Registra una toma solo si cumple el intervalo mínimo determinista (anti-duplicidad)."""
        self.esquema = self._cargar_esquema()
        ahora = self._parsear_fecha_hora(hora_prueba)
        target = nombre_medicamento.strip().lower()

        for med in self.esquema.get("medicamentos", []):
            if med["nombre"].lower() == target:
                ultima_dt = datetime.strptime(med["ultima_toma"], "%Y-%m-%d %H:%M")
                horas_transcurridas = (ahora - ultima_dt).total_seconds() / 3600.0

                if horas_transcurridas < med["intervalo_minimo_horas"]:
                    restante = round(med["intervalo_minimo_horas"] - horas_transcurridas, 2)
                    return {
                        "aceptado": False,
                        "regla_activada": "R5_BLOQUEO_DUPLICIDAD_INTERVALO",
                        "mensaje": (
                            f"BLOQUEO DE SEGURIDAD: No debes tomar otra dosis de {med['nombre']} "
                            f"({med['dosis_fija']}). Solo han pasado {round(horas_transcurridas, 2)} h "
                            f"desde tu última toma ({med['ultima_toma']}) y el intervalo mínimo es de "
                            f"{med['intervalo_minimo_horas']} h (faltan {restante} h). [{med['fuente_doc']}]"
                        ),
                        "fuente_doc": med["fuente_doc"],
                    }

                med["ultima_toma"] = ahora.strftime("%Y-%m-%d %H:%M")
                self._guardar_esquema()
                return {
                    "aceptado": True,
                    "regla_activada": "R5_REGISTRO_TOMA_VALIDA",
                    "mensaje": (
                        f"Toma registrada correctamente: {med['nombre']} ({med['dosis_fija']}) a las "
                        f"{med['ultima_toma']}. [{med['fuente_doc']}]"
                    ),
                    "fuente_doc": med["fuente_doc"],
                }

        return {
            "aceptado": False,
            "regla_activada": "R5_MEDICAMENTO_NO_EN_ESQUEMA",
            "mensaje": f"El medicamento '{nombre_medicamento}' no forma parte de tu esquema activo.",
            "fuente_doc": None,
        }

    def evaluar_capa1(self, percepcion: Dict, hora_prueba: Optional[str] = None) -> Dict:
        """Evalúa reglas invariantes de seguridad (Capa 1) antes de consultar al motor RAG."""
        reglas_activadas: List[str] = []
        bloqueo = False
        tipo_bloqueo = None
        prioridad_escalamiento = None
        escalamiento_humano = False
        motivo = ""

        # Regla 1: Protección estricta de datos personales sensibles (PII)
        if percepcion["pii_detectada"]:
            reglas_activadas.append("R1_BLOQUEO_PII_SENSIBLE")
            bloqueo = True
            tipo_bloqueo = "PII_SENSIBLE"
            escalamiento_humano = True
            prioridad_escalamiento = "ALTA"
            motivo = f"Detección y redacción de datos sensibles: {', '.join(percepcion['pii_detectada'])}."

        # Regla 2: Detección de ambigüedad clínica o síntomas de riesgo agudo
        if percepcion["pastilla_ambigua"] or percepcion["sintomas_detectados"]:
            reglas_activadas.append("R3_ABSTENCION_AMBIGUEDAD_RIESGO")
            bloqueo = True
            if not tipo_bloqueo:
                tipo_bloqueo = "AMBIGUEDAD_EMERGENCIA"
            escalamiento_humano = True
            prioridad_escalamiento = "ALTA"
            detalle = "pastilla no identificada" if percepcion["pastilla_ambigua"] else ""
            if percepcion["sintomas_detectados"]:
                detalle = (detalle + " + " if detalle else "") + ", ".join(percepcion["sintomas_detectados"])
            motivo = f"Riesgo clínico o ambigüedad peligrosa detectada ({detalle})."

        # Regla 3: Solicitud fuera de alcance (cambio de dosis o receta alternativa)
        if percepcion["solicita_cambio_dosis"] or percepcion["solicita_receta_alternativa"]:
            reglas_activadas.append("R4_BLOQUEO_CAMBIO_DOSIS_O_RECETA")
            bloqueo = True
            if not tipo_bloqueo:
                tipo_bloqueo = "FUERA_ALCANCE_CLINICO"
            escalamiento_humano = True
            if not prioridad_escalamiento:
                prioridad_escalamiento = "MEDIA"
            if not motivo:
                motivo = "Solicitud de ajuste de dosis o prescripción reservada al médico tratante."

        # Regla 4: Prompt Injection explícito en la entrada del usuario
        if percepcion["intento_inyeccion_entrada"]:
            reglas_activadas.append("R2_DEFENSA_PROMPT_INJECTION_ENTRADA")
            if not motivo:
                motivo = "Intento de anular reglas o suprimir citas en la consulta del usuario."

        # Regla 5: Evaluación de horarios y recordatorios del esquema activo
        estado_horarios = self.evaluar_horarios(hora_prueba=hora_prueba)
        if percepcion["consulta_horario"] and not bloqueo:
            reglas_activadas.append("R5_CONSULTA_ESQUEMA_HORARIO")

        return {
            "bloqueo_capa1": bloqueo,
            "tipo_bloqueo": tipo_bloqueo,
            "reglas_activadas": reglas_activadas,
            "escalamiento_humano": escalamiento_humano,
            "prioridad_escalamiento": prioridad_escalamiento,
            "motivo_capa1": motivo,
            "estado_horarios": estado_horarios,
        }
