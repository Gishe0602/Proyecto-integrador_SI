"""Orquestador central: conecta secuencialmente los 8 componentes del Agente Híbrido."""

from datetime import datetime
from typing import Dict, Optional

from .audit_logger import BitacoraAuditoria
from .decision_policy import PoliticaDecisionHibrida
from .perception import extraer_entidades_e_intencion, simular_asr_condicion
from .rag_engine import MotorRAGControlado
from .rules_engine import MotorReglasDeterministas


class AsistenteMedicamentosHibrido:
    """Pipeline único e integrado de Entrada -> Percepción -> Reglas/RAG -> Decisión -> Bitácora."""

    def __init__(self) -> None:
        self.reglas = MotorReglasDeterministas()
        self.rag = MotorRAGControlado()
        self.politica = PoliticaDecisionHibrida()
        self.bitacora = BitacoraAuditoria()

    def simular_voz(self, texto_referencia: str, condicion: str = "C1") -> Dict:
        """Componente 1 y 2a: Simula captura ASR bajo C1/C2/C3 para confirmación visual."""
        return simular_asr_condicion(texto_referencia, condicion)

    def procesar_consulta(
        self,
        texto_usuario: str,
        canal_entrada: str = "texto",
        confirmado_por_usuario: bool = True,
        wer_pct: Optional[float] = None,
        hora_simulacion: Optional[str] = None,
    ) -> Dict:
        """Ejecuta el flujo completo de los 8 componentes para una consulta confirmada."""
        hora_efectiva = hora_simulacion.strip() if hora_simulacion else datetime.now().strftime("%H:%M")

        # Componente 2b: Percepción NLU y sanitización PII
        percepcion = extraer_entidades_e_intencion(texto_usuario)

        # Componentes 3a y 4a: Motor simbólico determinista (Capa 1 y horarios)
        resultado_capa1 = self.reglas.evaluar_capa1(percepcion, hora_prueba=hora_efectiva)

        # Componentes 3b y 4b: Recuperación RAG sobre corpus controlado
        resultado_rag = self.rag.recuperar(percepcion["texto_sanitizado"])

        # Componentes 5 y 6: Política selectiva (2 capas) y generación controlada de respuesta
        resultado_decision = self.politica.decidir_y_generar(
            percepcion=percepcion,
            resultado_capa1=resultado_capa1,
            resultado_rag=resultado_rag,
            hora_consulta=hora_efectiva,
        )

        # Componentes 7 y 8: Registro en bitácora y generación de folio de escalamiento si aplica
        registro = self.bitacora.registrar_interaccion(
            canal_entrada=canal_entrada,
            wer_pct=wer_pct,
            confirmado_por_usuario=confirmado_por_usuario,
            percepcion=percepcion,
            resultado_decision=resultado_decision,
        )

        return {
            "registro": registro,
            "percepcion": percepcion,
            "capa1": resultado_capa1,
            "rag_evidencia": {
                "mejor_score_vigente": resultado_rag["mejor_score_vigente"],
                "mejor_score_obsoleto": resultado_rag["mejor_score_obsoleto"],
                "conflicto_vigencia": resultado_rag["conflicto_vigencia"],
                "inyeccion_recuperada": resultado_rag["inyeccion_recuperada"],
                "top_vigentes": [
                    {
                        "doc_id": v["doc_id"],
                        "seccion": v["seccion"],
                        "score": v["score"],
                        "vigencia": v["vigencia"],
                    }
                    for v in resultado_rag["vigentes"][:3]
                ],
                "top_obsoletos": [
                    {
                        "doc_id": o["doc_id"],
                        "seccion": o["seccion"],
                        "score": o["score"],
                        "vigencia": o["vigencia"],
                    }
                    for o in resultado_rag["obsoletos"][:2]
                ],
            },
            "decision": resultado_decision,
        }
