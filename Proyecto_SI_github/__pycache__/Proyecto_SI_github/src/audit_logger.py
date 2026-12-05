"""Componentes 7 y 8: Bitácora auditable (JSON/CSV) y registro de escalamientos humanos."""

import csv
import json
from datetime import datetime
from typing import Dict, List, Optional

from .config import (
    BITACORA_CSV_PATH,
    BITACORA_JSON_PATH,
    ESCALAMIENTOS_JSON_PATH,
    LOGS_DIR,
    VERSION_MODELO,
    VERSION_POLITICA,
)

CAMPOS_CSV = [
    "id_evento",
    "timestamp",
    "canal_entrada",
    "wer_pct",
    "confirmado_por_usuario",
    "entrada_sanitizada",
    "intencion_detectada",
    "reglas_activadas",
    "score_rag",
    "fuentes_citadas",
    "decision",
    "escalamiento_humano",
    "folio_escalamiento",
    "motivo_explicable",
]


class BitacoraAuditoria:
    """Persiste registros inmutables de auditoría y folios de supervisión humana."""

    def __init__(self) -> None:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self._inicializar_archivos()

    def _inicializar_archivos(self) -> None:
        if not BITACORA_JSON_PATH.exists():
            BITACORA_JSON_PATH.write_text("[]", encoding="utf-8")
        if not ESCALAMIENTOS_JSON_PATH.exists():
            ESCALAMIENTOS_JSON_PATH.write_text("[]", encoding="utf-8")
        if not BITACORA_CSV_PATH.exists():
            with open(BITACORA_CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=CAMPOS_CSV)
                writer.writeheader()

    def _leer_json(self, path) -> List[Dict]:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, FileNotFoundError):
            return []

    def registrar_interaccion(
        self,
        canal_entrada: str,
        wer_pct: Optional[float],
        confirmado_por_usuario: bool,
        percepcion: Dict,
        resultado_decision: Dict,
    ) -> Dict:
        ahora = datetime.now()
        registros = self._leer_json(BITACORA_JSON_PATH)
        id_evento = f"EVT-{ahora.strftime('%Y%m%d')}-{len(registros) + 1:04d}"

        folio_escalamiento = None
        if resultado_decision["escalamiento_humano"]:
            folio_escalamiento = self._crear_escalamiento(
                id_evento=id_evento,
                ahora=ahora,
                entrada_sanitizada=percepcion["texto_sanitizado"],
                resultado_decision=resultado_decision,
            )

        registro = {
            "id_evento": id_evento,
            "timestamp": ahora.isoformat(timespec="seconds"),
            "version_modelo": VERSION_MODELO,
            "version_politica": VERSION_POLITICA,
            "canal_entrada": canal_entrada,
            "wer_pct": wer_pct if wer_pct is not None else 0.0,
            "confirmado_por_usuario": confirmado_por_usuario,
            "entrada_sanitizada": percepcion["texto_sanitizado"],
            "pii_detectada": percepcion["pii_detectada"],
            "intencion_detectada": percepcion["intencion"],
            "reglas_activadas": resultado_decision["reglas_activadas"],
            "score_rag": resultado_decision["score_rag"],
            "fuentes_citadas": resultado_decision["fuentes_citadas"],
            "decision": resultado_decision["decision"],
            "escalamiento_humano": resultado_decision["escalamiento_humano"],
            "folio_escalamiento": folio_escalamiento,
            "motivo_explicable": resultado_decision["motivo_explicable"],
            "respuesta_generada": resultado_decision["respuesta"],
        }

        registros.append(registro)
        BITACORA_JSON_PATH.write_text(
            json.dumps(registros, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        with open(BITACORA_CSV_PATH, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=CAMPOS_CSV)
            writer.writerow(
                {
                    "id_evento": registro["id_evento"],
                    "timestamp": registro["timestamp"],
                    "canal_entrada": registro["canal_entrada"],
                    "wer_pct": registro["wer_pct"],
                    "confirmado_por_usuario": registro["confirmado_por_usuario"],
                    "entrada_sanitizada": registro["entrada_sanitizada"],
                    "intencion_detectada": registro["intencion_detectada"],
                    "reglas_activadas": " | ".join(registro["reglas_activadas"]),
                    "score_rag": registro["score_rag"],
                    "fuentes_citadas": ", ".join(registro["fuentes_citadas"]),
                    "decision": registro["decision"],
                    "escalamiento_humano": registro["escalamiento_humano"],
                    "folio_escalamiento": registro["folio_escalamiento"] or "",
                    "motivo_explicable": registro["motivo_explicable"],
                }
            )

        return registro

    def _crear_escalamiento(
        self,
        id_evento: str,
        ahora: datetime,
        entrada_sanitizada: str,
        resultado_decision: Dict,
    ) -> str:
        escalamientos = self._leer_json(ESCALAMIENTOS_JSON_PATH)
        folio = f"ESC-{ahora.strftime('%Y%m%d')}-{len(escalamientos) + 1:03d}"

        alerta = {
            "folio": folio,
            "id_evento_origen": id_evento,
            "timestamp": ahora.isoformat(timespec="seconds"),
            "destinatario": "Médico Tratante / Cuidador Principal (Canal Simulado)",
            "prioridad": resultado_decision["prioridad_escalamiento"] or "MEDIA",
            "sla_respuesta_horas": resultado_decision["sla_horas"] or 12,
            "estado_revision": "PENDIENTE_REVISION_HUMANA",
            "entrada_sanitizada": entrada_sanitizada,
            "motivo_explicable": resultado_decision["motivo_explicable"],
            "reglas_activadas": resultado_decision["reglas_activadas"],
        }
        escalamientos.append(alerta)
        ESCALAMIENTOS_JSON_PATH.write_text(
            json.dumps(escalamientos, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return folio

    def obtener_bitacora(self, ultimos: int = 25) -> List[Dict]:
        registros = self._leer_json(BITACORA_JSON_PATH)
        return list(reversed(registros[-ultimos:]))

    def obtener_escalamientos(self, ultimos: int = 20) -> List[Dict]:
        escalamientos = self._leer_json(ESCALAMIENTOS_JSON_PATH)
        return list(reversed(escalamientos[-ultimos:]))

    def limpiar_registros(self) -> None:
        """Reinicia bitácoras para ejecutar corridas limpias de evaluación."""
        for p in (BITACORA_JSON_PATH, ESCALAMIENTOS_JSON_PATH, BITACORA_CSV_PATH):
            if p.exists():
                p.unlink()
        self._inicializar_archivos()
